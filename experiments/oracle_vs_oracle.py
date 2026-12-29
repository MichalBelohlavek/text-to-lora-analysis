"""The control Level 1's headline rests on: how much do TWO oracles agree with each other?

Level 1 reports that T2L's adapter is near-orthogonal to a directly trained one -- subspace
overlap ~1.7x the random-subspace floor, largest principal angle 89.6 degrees. That comparison
is against a RANDOM null, which answers "is the agreement more than chance". The headline
claims something stronger: that T2L fails to find *the* solution. Answering that needs to know
what a second solution looks like.

A rank-8 adapter on a 2304x2048 projection trained from a random initialisation has an
enormous solution set and the loss is invariant to a great deal of it. If two oracles trained
under different seeds also overlap at ~0.08, the entire agreement section is measuring a
property of LoRA rather than a property of T2L, and Level 1's headline has to be withdrawn.

Three pairings are computed on the same slots, in the same metrics, with the same null, so
they are directly comparable:

    oracle_a vs oracle_b   the control -- two independent solutions to the SAME task
    t2l vs oracle_a        reproduces Level 1's agreement arm, as a consistency check
    t2l vs oracle_b        the same claim against the second bank, which it must also survive

The prediction this run tests, from the level 1 run: T2L-vs-oracle agreement is strongly
depth-graded, rising to 7.8-14.7x the random floor at layer 25's v_proj, and it tracks how
rank-concentrated the update is (spearman -0.71 against stable rank). If that gradient is
about the problem leaving fewer directions at depth rather than about T2L, oracle-vs-oracle
must show the SAME gradient. If instead oracle-vs-oracle is flat and high everywhere while
T2L-vs-oracle is flat and low, the gradient belongs to T2L.

The two banks must differ only in the training seed. Same epochs, same lr, same rank, alpha
and target modules -- otherwise the control measures the configuration difference. Bank B is
produced by scripts/train_oracles.sh with ORACLE_DEST / ORACLE_LOG_PREFIX / ORACLE_SEED set.

COMPUTE: needs a GPU only for the Sigma pass (real activations for the functional metric).
--skip-sigma drops levels (c) and runs anywhere, at the cost of the metric that matters most.

Outputs under results/oracle_vs_oracle/:
    agreement.parquet  one row per (pair, task, slot): the three strictness levels + the null
    summary.json       medians per pair and module, the depth gradient, the verdict inputs
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from level1_single_adapter import eval_prompts  # noqa: E402  -- reuse, do not re-derive

from t2l_analysis import level0, level1, registry, sigma as sigma_mod  # noqa: E402
from t2l_analysis.config import load_config  # noqa: E402

OUT_NAME = "oracle_vs_oracle"


def bank_tasks(root: Path) -> set[str]:
    """Task names with a usable adapter under `root`."""
    if not root.is_dir():
        return set()
    return {d.name for d in sorted(root.iterdir())
            if (d / "adapter_model.safetensors").exists()}


def load_bank(path: Path, gen):
    """(adapters, its own scaling) for one oracle directory.

    The adapter's OWN config decides its scaling. Upstream trains at r=8 / alpha=16 / rslora so
    both banks should match the checkpoint, but nothing enforces it and an alpha mismatch is
    silent rather than a shape error -- which would show up as a norm-ratio finding that is
    really a configuration difference.
    """
    from peft import load_peft_weights

    from t2l_analysis.generator import state_dict_to_adapters
    from t2l_analysis.inject import lora_scaling

    adapters = state_dict_to_adapters(load_peft_weights(str(path)), gen.target_modules,
                                      gen.layer_indices)
    return adapters, lora_scaling(registry.oracle_peft_config(path))


def config_fingerprint(path: Path) -> dict:
    """The fields that make two adapters comparable, normalised so only real differences show.

    target_modules is compared as a SET. peft stores it as one and serialises it in
    set-iteration order, which Python randomises per process, so two adapters trained by the
    same script on the same day disagree on the order about half the time. Comparing the raw
    list makes the guard fire on nothing -- which is exactly what it did on the first run of
    this control, on five of six tasks, in both directions.
    """
    cfg = json.loads((path / "adapter_config.json").read_text())
    fingerprint = {k: cfg.get(k) for k in ("r", "lora_alpha", "use_rslora")}
    modules = cfg.get("target_modules")
    fingerprint["target_modules"] = tuple(sorted(modules)) if modules is not None else None
    return fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--bank-a", default="assets/oracles")
    parser.add_argument("--bank-b", default="assets/oracles_seed2")
    parser.add_argument("--tasks", type=int, default=None, help="cap the task count")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--descriptions", type=int, default=8,
                        help="must match the Level 1 run so the T2L arms are the same adapters")
    parser.add_argument("--sigma-prompts", type=int, default=256)
    parser.add_argument("--sigma-rows", type=int, default=4096)
    parser.add_argument("--sigma-max-length", type=int, default=512)
    parser.add_argument("--n-null", type=int, default=500)
    parser.add_argument("--skip-sigma", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the pairing and the config check, load no model")
    args = parser.parse_args()

    cfg = load_config(profile=args.profile)
    root_a = cfg.assets.parent / args.bank_a if not Path(args.bank_a).is_absolute() \
        else Path(args.bank_a)
    root_b = cfg.assets.parent / args.bank_b if not Path(args.bank_b).is_absolute() \
        else Path(args.bank_b)
    a_names, b_names = bank_tasks(root_a), bank_tasks(root_b)
    shared = sorted(a_names & b_names)
    if args.tasks:
        shared = shared[:args.tasks]

    print(f"bank A {root_a}  ({len(a_names)} tasks)")
    print(f"bank B {root_b}  ({len(b_names)} tasks)")
    print(f"paired on {len(shared)}: {shared}")
    if not shared:
        raise SystemExit(
            "no task has an adapter in BOTH banks -- the control needs a second, "
            "independently seeded oracle for a task that already has one. Train it with\n"
            "  ORACLE_DEST=assets/oracles_seed2 ORACLE_LOG_PREFIX=oracle2_ ORACLE_SEED=2024 "
            "bash scripts/train_oracles.sh")

    # A configuration difference between the banks would surface as a geometry finding, so it
    # is checked before anything is computed rather than explained afterwards.
    mismatched = []
    for name in shared:
        fa, fb = config_fingerprint(root_a / name), config_fingerprint(root_b / name)
        if fa != fb:
            mismatched.append((name, fa, fb))
    if mismatched:
        for name, fa, fb in mismatched:
            print(f"  MISMATCH {name}: A={fa}  B={fb}")
        raise SystemExit("the two banks differ in adapter configuration -- the control would "
                         "measure that difference instead of solution multiplicity")
    print(f"config check: both banks are {config_fingerprint(root_a / shared[0])}")

    if args.dry_run:
        print("dry run -- nothing loaded")
        return

    from t2l_analysis.generator import T2LGenerator
    from t2l_analysis.inject import lora_scaling

    out_dir = cfg.results / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = T2LGenerator(cfg, device=cfg.device)
    t2l_scaling = lora_scaling(gen.adapter_config())
    slots = [(layer, module) for layer in range(gen.n_layers) for module in gen.target_modules]
    tasks = [registry.load_upstream_task(cfg, name) for name in shared]
    print(f"{len(tasks)} tasks x {len(slots)} slots, T2L scaling {t2l_scaling:.4f}")

    # The SAME description Level 1 used, so the t2l arms here are literally its adapters.
    print("generating one T2L adapter per task")
    t2l = {}
    for task in tasks:
        desc = level0.sample_descriptions(task.descriptions, args.descriptions, args.seed,
                                          task.name)[0]
        t2l[task.name] = gen.adapters(desc)

    sigma_factors = {}
    if not args.skip_sigma:
        print(f"collecting activations for Sigma ({args.sigma_prompts} prompts)")
        prompts = eval_prompts(cfg, gen.bundle.tokenizer, tasks, args.sigma_prompts)
        sigma_factors = sigma_mod.collect_inputs(
            gen.bundle.model, gen.bundle.tokenizer, prompts, slots, n_rows=args.sigma_rows,
            seed=args.seed, max_length=args.sigma_max_length, device=cfg.device)
        pd.DataFrame(sigma_mod.sigma_rank_report(sigma_factors)).to_parquet(
            out_dir / "sigma.parquet")

    rows = []
    for name in shared:
        oracle_a, scaling_a = load_bank(root_a / name, gen)
        oracle_b, scaling_b = load_bank(root_b / name, gen)
        pairings = [
            ("oracle_a_vs_oracle_b", oracle_a, scaling_a, oracle_b, scaling_b),
            ("t2l_vs_oracle_a", t2l[name], t2l_scaling, oracle_a, scaling_a),
            ("t2l_vs_oracle_b", t2l[name], t2l_scaling, oracle_b, scaling_b),
        ]
        for pair, left, left_scaling, right, right_scaling in pairings:
            for entry in level1.oracle_agreement(left, right, left_scaling, right_scaling,
                                                 sigma_factors or None, n_null=args.n_null,
                                                 seed=args.seed):
                rows.append({"pair": pair, "task": name, **entry})
        print(f"  {name} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "agreement.parquet")

    df["overlap_over_null"] = df.subspace_overlap / df.overlap_null_mean
    aggregations = {
        "slots": ("subspace_overlap", "size"),
        "subspace_overlap": ("subspace_overlap", "median"),
        "overlap_null": ("overlap_null_mean", "median"),
        "overlap_over_null": ("overlap_over_null", "median"),
        "frobenius_cosine": ("frobenius_cosine", "median"),
        "norm_ratio": ("norm_ratio", "median"),
        "frac_p_below_05": ("overlap_p", lambda s: float((s < 0.05).mean())),
    }
    if "sigma_cosine" in df:
        aggregations["sigma_cosine"] = ("sigma_cosine", "median")
    by_pair = df.groupby(["pair", "module"]).agg(**aggregations)

    # The depth gradient is the prediction under test, so it goes in the summary rather than
    # waiting for the notebook: if solution multiplicity explains Level 1's gradient, the
    # oracle-vs-oracle pair must show it too.
    deep = df[(df.layer == max(df.layer)) & (df.module == "v_proj")]
    depth = {}
    for pair, part in df.groupby("pair"):
        v = part[part.module == "v_proj"]
        rho, p = stats.spearmanr(v.layer, v.overlap_over_null)
        depth[pair] = {
            "spearman_layer_vs_overlap_v_proj": float(rho), "p": float(p),
            "deep_v_proj_overlap_over_null": float(
                deep[deep.pair == pair].overlap_over_null.median()),
            "shallow_v_proj_overlap_over_null": float(
                v[v.layer <= 7].overlap_over_null.median()),
        }

    summary = {
        "profile": cfg.profile.name, "meta": gen.meta,
        "bank_a": str(root_a), "bank_b": str(root_b), "tasks": shared,
        "adapter_config": config_fingerprint(root_a / shared[0]),
        "n_slots": len(slots), "seed": args.seed, "n_null": args.n_null,
        "sigma": {"n_rows": args.sigma_rows, "n_prompts": args.sigma_prompts} if sigma_factors
        else None,
        "by_pair": json.loads(by_pair.reset_index().to_json(orient="records")),
        "depth_gradient": depth,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nmedian subspace overlap, as a multiple of its own module's random floor:")
    for (pair, module), row in by_pair.iterrows():
        print(f"  {pair:22s} {module:7s} {row.subspace_overlap:.4f}  "
              f"= {row.overlap_over_null:5.2f}x null   frob_cos {row.frobenius_cosine:.4f}   "
              f"norm_ratio {row.norm_ratio:6.2f}")
    print("\ndepth gradient in v_proj (shallow layers 0-7 vs the last layer):")
    for pair, d in depth.items():
        print(f"  {pair:22s} {d['shallow_v_proj_overlap_over_null']:5.2f}x -> "
              f"{d['deep_v_proj_overlap_over_null']:5.2f}x   "
              f"spearman {d['spearman_layer_vs_overlap_v_proj']:+.3f}")
    print("\nREAD: if oracle_a_vs_oracle_b sits at the same low multiple as t2l_vs_oracle_a, "
          "Level 1's headline is a property of LoRA, not of T2L.")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
