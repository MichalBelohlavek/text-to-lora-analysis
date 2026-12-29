"""Level 1: what does one adapter do?

Localization, spectrum, rescale-or-re-route, and -- when a matched oracle bank exists --
agreement against the only ground truth available. One adapter per task (Level 0 already
established that descriptions of the same task land in the same place), so this level is
about the object rather than about its variability.

Passes:
1. generate one adapter per task (reuses the Level 0 cache when the descriptions match)
2. base-weight SVD, once per slot and reused across tasks -- the expensive part
3. per (task, slot): norms, both normalisations, spectrum, projection sweep over W_0's top-k
4. profile shape across tasks, with the within-task shuffle null
5. Sigma factors from real activations, for the functional metric
6. oracle agreement if assets/oracles/ is populated, otherwise a recorded absence

Outputs under results/level1_single_adapter/:
    slots.parquet      per (task, slot): norms, normalisations, effective ranks
    projection.parquet per (task, slot, k): energy share against the isotropic baseline
    sigma.parquet      per slot: rows behind the Sigma estimate, and whether it is a semi-norm
    agreement.parquet  per (task, slot): the three strictness levels, when oracles exist
    summary.json       profile-shape statistic and its null, pooled effective ranks
    figures/*.png      depth profiles, spectrum, projection sweep
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from t2l_analysis import level0, level1, registry, sigma as sigma_mod
from t2l_analysis.config import load_config
from t2l_analysis.deltaw import DeltaW

OUT_NAME = "level1_single_adapter"
PROJECTION_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def select_tasks(cfg, n_tasks: int | None) -> list:
    """Oracle-bearing tasks first, then the grid, then the rest of the held-out ids.

    The oracles are all held-out ids, and the grid alone supplies 58 tasks -- so a plain
    grid-then-held-out order with --tasks 30 excludes every task an oracle exists for, and
    the agreement arm silently compares nothing. Putting them first also costs nothing:
    raising --tasks by the number of oracles keeps the previous task set as a subset.
    """
    cells = registry.load_grid(cfg)
    grid = [t for cell in sorted(cells) for t in cells[cell]]
    held_out = registry.held_out_tasks(cfg)
    # Scan the WHOLE candidate pool for oracles, not just the held-out ids. Oracles now exist
    # for seen tasks too -- that comparison is the point of having them -- and looking only at
    # held_out silently left seen oracle tasks to fall wherever the grid order put them, which
    # dropped two of them outside --tasks and shrank the agreement arm with no warning.
    pool = grid + [t for t in held_out if t.name not in {g.name for g in grid}]
    with_oracles = [t for t in pool if registry.resolve_oracle_dir(cfg, t.name) is not None]

    tasks, seen = [], set()
    for group in (with_oracles, grid, held_out):
        for task in group:
            if task.name not in seen:
                tasks.append(task)
                seen.add(task.name)
    return tasks[:n_tasks] if n_tasks else tasks


def base_weights(model, slots) -> dict:
    from t2l_analysis.inject import lora_layers

    layers = lora_layers(model)
    return {slot: layers[slot].base_layer.weight for slot in slots if slot in layers}


def eval_prompts(cfg, tokenizer, tasks, n_prompts: int) -> list[str]:
    """Real evaluation prompts, built the way the eval builds them, so Sigma is the
    distribution the layers actually see rather than one from hand-written probes.

    Spread across tasks rather than drawn from one: Sigma is used as a POOLED estimate, and
    filling it from a single task's inputs would make it that task's geometry wearing a
    pooled label.
    """
    from t2l_analysis.evaluate import build_prompt, eval_spec, load_samples

    prompts = []
    per_task = max(1, n_prompts // max(1, len(tasks)))
    for task in tasks:
        try:
            spec = eval_spec(cfg, task)
            rows = load_samples(cfg, task, spec)[:per_task]
        except Exception as e:
            print(f"  skipping {task.name} for Sigma: {type(e).__name__}: {e}")
            continue
        prompts += [build_prompt(tokenizer, spec, row) for row in rows]
        if len(prompts) >= n_prompts:
            break
    if not prompts:
        raise RuntimeError("no eval prompts could be built -- Sigma would be undefined")
    return prompts[:n_prompts]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--tasks", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--descriptions", type=int, default=8,
                        help="must match the Level 0 run for its cache to be reused")
    parser.add_argument("--sigma-prompts", type=int, default=64)
    parser.add_argument("--sigma-rows", type=int, default=512)
    parser.add_argument("--sigma-max-length", type=int, default=512,
                        help="tokens per prompt in the activation pass; the dominant cost")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--skip-sigma", action="store_true",
                        help="skip the activation pass (no functional metric)")
    args = parser.parse_args()

    cfg = load_config(profile=args.profile)
    out_dir = cfg.results / OUT_NAME
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    from t2l_analysis.generator import T2LGenerator
    from t2l_analysis.inject import lora_scaling

    tasks = select_tasks(cfg, args.tasks)
    gen = T2LGenerator(cfg, device=cfg.device)
    scaling = lora_scaling(gen.adapter_config())
    slots = [(layer, module) for layer in range(gen.n_layers) for module in gen.target_modules]
    print(f"Level 1: {len(tasks)} tasks, {len(slots)} slots, scaling={scaling:.4f}")

    print("pass 1: one adapter per task")
    adapters = {}
    for task in tasks:
        desc = level0.sample_descriptions(task.descriptions, args.descriptions, args.seed,
                                          task.name)[0]
        adapters[task.name] = gen.adapters(desc)

    model = gen.bundle.model
    W0 = base_weights(model, slots)

    print("pass 2: base-weight SVDs (once per slot)")
    k_max = max(PROJECTION_KS)
    bases = {}
    for n, slot in enumerate(slots, 1):
        bases[slot] = level1.base_left_basis(W0[slot], k_max)
        if n % 10 == 0 or n == len(slots):
            print(f"  svd {n}/{len(slots)}", flush=True)

    sigma_factors = {}
    if not args.skip_sigma:
        print(f"pass 3: activations for Sigma ({args.sigma_prompts} prompts)")
        prompts = eval_prompts(cfg, gen.bundle.tokenizer, tasks, args.sigma_prompts)
        sigma_factors = sigma_mod.collect_inputs(model, gen.bundle.tokenizer, prompts, slots,
                                                 n_rows=args.sigma_rows, seed=args.seed,
                                                 max_length=args.sigma_max_length,
                                                 device=cfg.device)
        pd.DataFrame(sigma_mod.sigma_rank_report(sigma_factors)).to_parquet(
            out_dir / "sigma.parquet")

    print("pass 4: per-task localization, spectrum and projection sweep")
    slot_rows, projection_rows = [], []
    for task_name, adapter in adapters.items():
        loc = {(r["layer"], r["module"]): r for r in level1.localization(adapter, W0, scaling)}
        spec = {(r["layer"], r["module"]): r for r in level1.spectrum(adapter, scaling)}
        for slot in slots:
            delta = DeltaW.from_slot(adapter[slot], scaling)
            row = {"task": task_name, **loc[slot], **{k: v for k, v in spec[slot].items()
                                                      if k not in ("layer", "module")}}
            if slot in sigma_factors:
                row["sigma_norm"] = delta.sigma_norm(sigma_factors[slot])
            slot_rows.append(row)
            ks = [k for k in PROJECTION_KS if k <= delta.shape[0]]
            for entry in level1.projection_sweep(delta, bases[slot], ks):
                projection_rows.append({"task": task_name, "layer": slot[0],
                                        "module": slot[1], **entry})

    slots_df = pd.DataFrame(slot_rows)
    projection_df = pd.DataFrame(projection_rows)
    slots_df.to_parquet(out_dir / "slots.parquet")
    projection_df.to_parquet(out_dir / "projection.parquet")

    print(f"pass 5: profile shape across tasks ({args.permutations} shuffles)")
    profiles = slots_df.pivot(index="task", columns=["layer", "module"], values="budget_share")
    shape = level1.profile_shape(profiles.to_numpy(), args.permutations, args.seed)

    agreement_df = None
    oracles = {t.name: registry.resolve_oracle_dir(cfg, t.name) for t in tasks}
    have = {k: v for k, v in oracles.items() if v is not None}
    if have:
        print(f"pass 6: oracle agreement ({len(have)} tasks)")
        from peft import load_peft_weights

        from t2l_analysis.generator import state_dict_to_adapters

        rows = []
        for task_name, path in have.items():
            oracle = state_dict_to_adapters(load_peft_weights(str(path)), gen.target_modules,
                                            gen.layer_indices)
            # The oracle's OWN scaling, not the base model's. Upstream trains these at r=8 /
            # alpha=16 / rslora so they match, but nothing enforces that for an adapter from
            # anywhere else, and an alpha difference is silent rather than a shape error.
            from t2l_analysis.inject import lora_scaling as _lora_scaling

            oracle_scaling = _lora_scaling(registry.oracle_peft_config(path))
            for entry in level1.oracle_agreement(adapters[task_name], oracle, scaling,
                                                 oracle_scaling, sigma_factors or None,
                                                 seed=args.seed):
                rows.append({"task": task_name, **entry})
        agreement_df = pd.DataFrame(rows)
        agreement_df.to_parquet(out_dir / "agreement.parquet")

    summary = {
        "profile": cfg.profile.name, "meta": gen.meta, "n_tasks": len(tasks),
        "n_slots": len(slots), "scaling": scaling, "seed": args.seed,
        "profile_shape": shape,
        "effective_rank": {
            m: slots_df[slots_df.module == m][["stable_rank", "entropy_rank",
                                               "participation_ratio"]].median().to_dict()
            for m in slots_df["module"].unique()},
        "sigma": {"n_rows": args.sigma_rows, "n_prompts": args.sigma_prompts,
                  "semi_norm": bool(sigma_factors and
                                    any(X.shape[0] < X.shape[1] for X in sigma_factors.values()))}
        if sigma_factors else None,
        "oracles_found": sorted(have),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_figures(slots_df, projection_df, out_dir)

    print(f"\nprofile shape sigma_1^2 share  {shape['observed']:.4f}   "
          f"null {shape['null_mean']:.4f} +/- {shape['null_sd']:.4f}, p={shape['p']:.4g}")
    for module, ranks in summary["effective_rank"].items():
        print(f"effective rank ({module:>6})     stable {ranks['stable_rank']:.2f}, "
              f"entropy {ranks['entropy_rank']:.2f}, participation "
              f"{ranks['participation_ratio']:.2f}  (nominal 8)")
    top = projection_df[projection_df.k == 64].groupby("module")["excess"].median()
    for module, excess in top.items():
        print(f"top-64 projection excess ({module:>6})  {excess:+.4f} over isotropic")
    if agreement_df is None:
        print("oracle agreement               NOT RUN -- assets/oracles/ is empty, and the "
              "public Lots-of-LoRAs adapters are not matched oracles (see README)")
    print(f"written to {out_dir}")


def write_figures(slots_df: pd.DataFrame, projection_df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for module, part in slots_df.groupby("module"):
        by_layer = part.groupby("layer")
        axes[0].plot(by_layer["relative_change"].median(), marker="o", ms=3, label=module)
        axes[1].plot(by_layer["budget_share"].median(), marker="o", ms=3, label=module)
        axes[2].plot(by_layer["entropy_rank"].median(), marker="o", ms=3, label=module)
    axes[0].set(xlabel="layer", ylabel=r"$\|\Delta W\|_F / \|W_0\|_F$", title="relative change",
                yscale="log")
    axes[1].set(xlabel="layer", ylabel="share of total $\\|\\Delta W\\|_F$", title="budget share")
    axes[2].set(xlabel="layer", ylabel="entropy rank", title="effective rank (nominal 8)")
    axes[2].axhline(8, color="k", lw=0.5, ls=":")
    for ax in axes:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "depth_profiles.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for module, part in projection_df.groupby("module"):
        agg = part.groupby("k")[["energy_share", "isotropic_baseline"]].median()
        ax.plot(agg.index, agg["energy_share"], marker="o", ms=3, label=f"{module} observed")
        ax.plot(agg.index, agg["isotropic_baseline"], ls="--", lw=1,
                label=f"{module} isotropic")
    ax.set(xscale="log", xlabel="k (top singular directions of $W_0$)",
           ylabel=r"$\|P_k \Delta W\|_F^2 / \|\Delta W\|_F^2$",
           title="does the update amplify $W_0$ or re-route around it?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "projection_sweep.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
