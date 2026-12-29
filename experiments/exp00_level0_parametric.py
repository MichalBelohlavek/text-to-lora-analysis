"""Level 0, parametric half: does swapping the description change ΔW itself?

Pure linear algebra on generated matrices -- no base-model forward pass, no GPU. Sample K
descriptions for each of T tasks, generate all K*T adapters, and decompose the variance of
ΔW in weight space:

    ICC = between-task variance / total variance

ICC ~ 0 says task identity contributes nothing and descriptions are noise; ICC ~ 1 says ΔW
is essentially determined by which task was asked for. Alongside it, the decisive control:
the mean adapter. If ||ΔW(z) - mean ΔW|| / ||mean ΔW|| is small, T2L is one adapter plus a
small perturbation, and the conditioning story is over regardless of what ICC says.

Everything is computed from per-slot Gram matrices, so no d_out x d_in matrix is ever
formed and no statistic ever touches A or B separately (they are gauge-dependent -- see
deltaw.py). The run is slot-major over a description-major cache: pass 1 generates and
caches each description's intermediates once, pass 2 reads one (layer, module) slot at a
time, which is what keeps a few hundred adapters inside a laptop's memory.

Outputs under results/exp00_level0_parametric/:
    slots.parquet        per (layer, module): ICC, variance share, mean-adapter deviation
    adapters.parquet     per adapter: task, description, deviation from the mean adapter
    summary.json         pooled ICC, pooled deviation, the run's configuration
    mean_adapter.safetensors   the rank-8 truncation of the mean, for the behavioural arm
    figures/*.png        ICC by depth, deviation distribution

The positive control this cannot supply: a reconstruction-trained T2L, whose loss regresses
onto per-task target adapters and so directly penalises ignoring z. Only SFT checkpoints are
released. Without it, a low ICC here has two readings -- the mechanism is absent, or the
pipeline is broken -- so a null from this driver is not yet interpretable on its own.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from t2l_analysis import level0, registry
from t2l_analysis.config import load_config
from t2l_analysis.deltaw import DeltaW, gram, pooled_gram, stack_slot

OUT_NAME = "exp00_level0_parametric"


def select_tasks(cfg, n_tasks: int | None, task_ids: list[str] | None = None) -> list:
    """Grid tasks first (they carry the task-type x domain factors), then the held-out ids.

    An explicit `task_ids` overrides both the order and the truncation. The order matters:
    the grid has 58 ids, so any --tasks below that never reaches a held-out id, and the
    held-out population is unreachable through the count alone.
    """
    cells = registry.load_grid(cfg)
    tasks = [t for cell in sorted(cells) for t in cells[cell]]
    seen = {t.name for t in tasks}
    tasks += [t for t in registry.held_out_tasks(cfg) if t.name not in seen]
    if task_ids:
        by_name = {t.name: t for t in tasks}
        chosen = []
        for name in task_ids:
            # Resolve through the grid when it knows the id, so the task-type and domain
            # factors survive; fall back to upstream metadata for anything outside it.
            chosen.append(by_name[name] if name in by_name
                          else registry.load_upstream_task(cfg, name))
        return chosen
    return tasks[:n_tasks] if n_tasks else tasks


def build_description_table(tasks, k: int, seed: int) -> pd.DataFrame:
    rows = []
    for task in tasks:
        for i, desc in enumerate(level0.sample_descriptions(task.descriptions, k, seed, task.name)):
            # "" rather than None: an all-None column lands in parquet as type Null, where
            # the seen run's is String, and the two tables stop being concatenable.
            rows.append({"task": task.name, "task_type": task.task_type or "",
                         "domain": task.domain or "",
                         "slot_index": i, "description": desc})
    return pd.DataFrame(rows)


def generate_all(gen, descriptions: list[str]) -> None:
    """Pass 1: one hypernetwork call per description, cached by content key."""
    started = time.time()
    for i, desc in enumerate(descriptions, 1):
        gen.intermediates(desc)
        if i % 20 == 0 or i == len(descriptions):
            rate = (time.time() - started) / i
            print(f"  generated {i}/{len(descriptions)}  ({rate:.2f}s each, "
                  f"{rate * (len(descriptions) - i) / 60:.1f} min left)", flush=True)


def slot_grams(gen, descriptions: list[str], scaling: float, slots) -> dict:
    """Pass 2: one Gram per slot, reading only that slot from each cached description."""
    out = {}
    for n, slot in enumerate(slots, 1):
        pairs = [gen.adapter_slot(desc, slot) for desc in descriptions]
        deltas = stack_slot([A for A, _ in pairs], [B for _, B in pairs], scaling)
        out[slot] = gram(deltas)
        if n % 10 == 0 or n == len(slots):
            print(f"  gram {n}/{len(slots)} slots", flush=True)
    return out


def mean_adapter(gen, descriptions: list[str], scaling: float, slots) -> tuple[dict, dict]:
    """The constant adapter the collapse hypothesis says is sufficient, truncated to r=8.

    The exact mean has rank 8N and is not loadable through peft; the truncation is, and its
    retained energy says how much the injectable version leaves behind.
    """
    tensors, energies = {}, {}
    for slot in slots:
        pairs = [gen.adapter_slot(desc, slot) for desc in descriptions]
        deltas = stack_slot([A for A, _ in pairs], [B for _, B in pairs], scaling)
        approx, energy = DeltaW.mean(deltas).truncate(deltas[0].rank)
        A, B = approx.to_factors()
        layer, module = slot
        tensors[f"{layer}/{module}/A"] = A
        # Divide the scaling back OUT. truncate() folds it into B, but these factors are
        # loaded into peft's lora_A/lora_B, and peft multiplies by the config's scaling
        # (alpha/r*sqrt(r) = 5.66) on every forward. Storing the folded factors would apply
        # the mean adapter at ~5.66x its own magnitude -- which does not crash, just scores
        # like noise, and would have been read as "the constant adapter does not work".
        tensors[f"{layer}/{module}/B"] = B / scaling
        energies[f"{layer}/{module}"] = energy
    return tensors, energies


def write_figures(slot_rows: pd.DataFrame, adapter_rows: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for module, part in slot_rows.groupby("module"):
        axes[0].plot(part["layer"], part["icc"], marker="o", ms=3, label=module)
        axes[1].plot(part["layer"], part["median_deviation_ratio"], marker="o", ms=3, label=module)
    axes[0].set(xlabel="layer", ylabel="ICC", title="task share of ΔW variance by depth")
    axes[0].axhline(0.0, color="k", lw=0.5)
    axes[1].set(xlabel="layer", ylabel=r"median $\|\Delta W - \bar{\Delta W}\|/\|\bar{\Delta W}\|$",
                title="deviation from the mean adapter")
    for ax in axes:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "icc_by_depth.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(adapter_rows["deviation_ratio"], bins=40, color="0.3")
    ax.set(xlabel=r"$\|\Delta W(z) - \bar{\Delta W}\|_F / \|\bar{\Delta W}\|_F$ (all slots pooled)",
           ylabel="adapters", title="is T2L one adapter plus a perturbation?")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "mean_adapter_deviation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--tasks", type=int, default=30, help="T (default matches the protocol)")
    parser.add_argument("--task-ids", default=None,
                        help="explicit task ids, colon- or comma-separated; overrides --tasks. "
                             "Prefer colons from a PBS job -- qsub -v splits on commas.")
    parser.add_argument("--out-name", default=OUT_NAME,
                        help="results subdirectory; give a NEW one for a new population")
    parser.add_argument("--save-gram", action="store_true",
                        help="also write the pooled Gram and its labels, so a matched-n "
                             "subsample control can be computed without regenerating")
    parser.add_argument("--descriptions", type=int, default=8, help="K descriptions per task")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--permutations", type=int, default=1000,
                        help="task-label shuffles for the ICC null")
    parser.add_argument("--skip-mean-adapter", action="store_true",
                        help="skip the r=8 truncation of the mean (the slow SVD pass)")
    args = parser.parse_args()

    cfg = load_config(profile=args.profile)
    out_dir = cfg.results / args.out_name
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # PBS splits `qsub -v` on commas, so every id list in this repo accepts colons too.
    task_ids = args.task_ids.replace(":", " ").replace(",", " ").split() if args.task_ids else None
    tasks = select_tasks(cfg, args.tasks, task_ids)
    if task_ids and [t.name for t in tasks] != task_ids:
        raise ValueError(f"asked for {task_ids}, resolved {[t.name for t in tasks]}")
    table = build_description_table(tasks, args.descriptions, args.seed)
    print(f"Level 0 parametric: T={len(tasks)} tasks x K={args.descriptions} descriptions "
          f"= {len(table)} adapters, device={cfg.device}")

    from t2l_analysis.generator import T2LGenerator
    from t2l_analysis.inject import lora_scaling

    gen = T2LGenerator(cfg, device=cfg.device)
    scaling = lora_scaling(gen.adapter_config())
    slots = [(layer, module) for layer in range(gen.n_layers) for module in gen.target_modules]
    print(f"checkpoint: {cfg.profile.t2l_checkpoint.name}, {len(slots)} slots, "
          f"scaling={scaling:.4f}, code_dim={gen.code_dim}")

    descriptions = table["description"].tolist()
    print("pass 1: generating adapters")
    generate_all(gen, descriptions)
    print("pass 2: per-slot Gram matrices")
    grams = slot_grams(gen, descriptions, scaling, slots)

    labels = table["task"].tolist()
    pooled = pooled_gram(grams.values())
    pooled_icc = level0.icc(pooled, labels)
    pooled_dev = level0.mean_adapter_deviation(pooled)
    print(f"permutation null ({args.permutations} shuffles of the task labels)")
    null = level0.icc_permutation_null(pooled, labels, args.permutations, args.seed)

    slot_rows = pd.DataFrame(level0.per_slot_report(grams, labels))
    adapter_rows = table.assign(deviation_ratio=pooled_dev["ratio"],
                                deviation_norm=pooled_dev["deviation_norm"],
                                self_norm=np.sqrt(np.diag(pooled)))

    energies = {}
    if not args.skip_mean_adapter:
        print("pass 3: mean adapter, truncated to r=8")
        from safetensors.numpy import save_file

        tensors, energies = mean_adapter(gen, descriptions, scaling, slots)
        save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()},
                  str(out_dir / "mean_adapter.safetensors"),
                  metadata={"note": "rank-8 truncation of the mean over all generated adapters",
                            "scaling": f"divided out ({scaling}); inject through peft, which "
                                       "re-applies it, exactly like a generated adapter"})

    summary = {
        "profile": cfg.profile.name, "checkpoint": str(cfg.profile.t2l_checkpoint),
        "meta": gen.meta, "task_ids": [t.name for t in tasks],
        "n_tasks": len(tasks), "n_descriptions_per_task": args.descriptions,
        "n_adapters": len(table), "n_slots": len(slots), "scaling": scaling, "seed": args.seed,
        "pooled": {k: v for k, v in pooled_icc.items() if k != "group_sizes"},
        "permutation_null": null,
        "mean_adapter_deviation": {"median": pooled_dev["median_ratio"],
                                   "mean": pooled_dev["mean_ratio"],
                                   "mean_adapter_norm": pooled_dev["mean_norm"]},
        "mean_adapter_rank8_retained_energy": (
            {"median": float(np.median(list(energies.values()))),
             "min": float(min(energies.values())), "max": float(max(energies.values()))}
            if energies else None),
    }
    if args.save_gram:
        np.savez(out_dir / "pooled_gram.npz", gram=pooled, labels=np.array(labels))
    slot_rows.to_parquet(out_dir / "slots.parquet")
    adapter_rows.to_parquet(out_dir / "adapters.parquet")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_figures(slot_rows, adapter_rows, out_dir)

    print(f"\nICC (pooled over all slots)      {pooled_icc['icc']:.4f}   "
          f"[raw variance share {pooled_icc['variance_share']:.4f}]")
    print(f"  shuffled-label null            {null['null_mean']:+.4f} +/- {null['null_sd']:.4f}, "
          f"max {null['null_max']:+.4f} over {null['n_perm']} shuffles, p={null['p']:.4g}")
    print(f"ICC by slot                      median {slot_rows['icc'].median():.4f}, "
          f"range {slot_rows['icc'].min():.4f}..{slot_rows['icc'].max():.4f}")
    print(f"deviation from the mean adapter  median {pooled_dev['median_ratio']:.4f} "
          f"(1.0 = as far from the mean as the mean is from zero)")
    if energies:
        print(f"rank-8 mean adapter retains      {np.median(list(energies.values())):.4f} "
              "of the exact mean's spectral energy")
    print(f"written to {out_dir}")
    print("\nNOT interpretable alone: a low ICC needs the reconstruction-trained positive "
          "control to separate 'no mechanism' from 'broken pipeline'.")


if __name__ == "__main__":
    main()
