"""Level 0, behavioural half: does swapping the description change downstream accuracy?

Five conditions per task -- aligned, paraphrase, swapped, random string, null -- plus the
two anchors that make the numbers mean anything: the base model with no adapter (floor) and
a directly-trained oracle LoRA (ceiling). Swapped is the strongest test, because it is a
valid, well-formed, in-distribution description that is simply the wrong one. Random strings
are weaker: gibberish may leave the encoder's training distribution, so a drop there can be
out-of-distribution encoder behaviour rather than genuine conditioning.

    rho = (acc_aligned - acc_swapped) / (acc_oracle - acc_base)

Of the total adaptation available on this task, what fraction is attributable to the
description. The denominator is task-dependent and can be near zero, where the ratio becomes
heavy-tailed -- hence the headroom filter, the ratio-of-means pooled estimator, and
bootstrapping the whole ratio over TASKS rather than propagating errors analytically.
Pairing is by task: between-task variance in accuracy dwarfs the effect being chased.

The sixth arm is the mean adapter from exp00_level0_parametric (its r=8 truncation): the
constant adapter the collapse hypothesis says is sufficient, scored on the same rows. If it
matches the generated adapters within noise, conditioning is vestigial and no correlational
statistic can argue otherwise.

Two further fixed adapters ask where the constant part comes from: `factor_mean`
(s Bbar Abar, the mean of the emitted FACTORS -- the decoder's zeroth-order output) and
`bias_only` (s B_bias A_bias, the head bias alone). `mean_adapter` averages the emitted
ADAPTERS and is their comparator, so the three are deliberately distinct objects.
The script that builds the two new ones is not part of this copy. All three enter as
their own arm names, never by reinterpreting a scored row.

COMPUTE: this half needs a GPU. Generation is ~7 conditions x T tasks x N examples of
autoregressive decoding, which on the local CPU is days per task, not per sweep -- run it on
the cluster (device: cuda, and consider the vllm backend). --dry-run prints the plan and the call
count without loading anything.

Outputs under results/exp00_level0_behavioural/:
    scores.parquet   one row per (task, condition): score, n, metric, description
    summary.json     pooled rho with bootstrap CI, paired tests, the pre-committed reading
    figures/*.png    per-task condition profile
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from t2l_analysis import level0, registry
from t2l_analysis.config import load_config
from t2l_analysis.level0 import TaskScores

OUT_NAME = "exp00_level0_behavioural"
# The fixed rank-8 LoRAs: one cell per task, no description, scored exactly like each other.
# Order is append-only on purpose -- an arm name is what a stored row means, so a rename or a
# reuse would silently re-label hours of scoring in a resumed ledger.
FIXED_ADAPTERS = {
    "mean_adapter": Path("exp00_level0_parametric") / "mean_adapter.safetensors",
    "factor_mean": Path("constant_adapters") / "factor_mean_adapter.safetensors",
    "bias_only": Path("constant_adapters") / "bias_adapter.safetensors",
}
ARMS = (*level0.CONDITIONS, "base", "oracle", *FIXED_ADAPTERS)
# Both readings were fixed before the run.
C1_CONTRASTS = (("factor_mean", "mean_adapter"), ("factor_mean", "bias_only"))


def oracle_adapters(cfg, gen, task):
    """(adapters, its own peft config) for the task's directly-trained LoRA, or None.

    Resolution is registry.resolve_oracle_dir's business (canonical drop point, then
    upstream's own discovery) -- drivers must not invent their own search.
    """
    path = registry.resolve_oracle_dir(cfg, task.name)
    if path is None:
        return None
    from peft import load_peft_weights

    from t2l_analysis.generator import state_dict_to_adapters

    return (state_dict_to_adapters(load_peft_weights(str(path)), gen.target_modules,
                                   gen.layer_indices),
            registry.oracle_peft_config(path))


def slot_adapter_dict(path, gen):
    """{(layer, module): (A, B)} from a flat '<layer>/<module>/<side>' safetensors file.

    Addressed by key, never by position: the file's own dict order cannot mis-assign a factor
    to a slot.
    """
    path = Path(path)
    if not path.exists():
        return None
    import torch
    from safetensors.numpy import load_file

    flat = load_file(str(path))
    out = {}
    for layer in range(gen.n_layers):
        for module in gen.target_modules:
            out[(layer, module)] = (torch.from_numpy(flat[f"{layer}/{module}/A"]),
                                    torch.from_numpy(flat[f"{layer}/{module}/B"]))
    return out


def mean_adapter_dict(cfg, gen):
    """The rank-8 mean adapter written by the parametric run, if it has been produced."""
    return slot_adapter_dict(cfg.results / FIXED_ADAPTERS["mean_adapter"], gen)


def fixed_adapter_dicts(cfg, gen):
    """Every fixed-adapter arm's tensors, with None for the ones not built yet."""
    return {arm: slot_adapter_dict(cfg.results / rel, gen) for arm, rel in FIXED_ADAPTERS.items()}


def read_closer_c1(pairs: dict) -> dict:
    """The two readings of the fixed adapters, applied to the measured differences.

    Stated before the run and applied verbatim, including when the measured value falls
    between the two branches -- a threshold that is missed is a result, not a near miss.
    """
    out = {}
    a = pairs.get("factor_mean_vs_mean_adapter", {}).get("mean_diff", float("nan"))
    b = pairs.get("factor_mean_vs_bias_only", {}).get("mean_diff", float("nan"))
    if not np.isfinite(a):
        out["R-C1a"] = "UNREADABLE: factor_mean or mean_adapter has no paired rows"
    elif abs(a) <= 2.0:
        out["R-C1a"] = (f"FIRES at |{a:+.2f}| <= 2.0 points pooled -- the decoder's zeroth-order "
                        "output IS behaviourally the mean adapter, the mechanism story closes "
                        "causally")
    else:
        out["R-C1a"] = (f"DOES NOT FIRE: |{a:+.2f}| > 2.0 points pooled -- the factor-mean "
                        "adapter and the mean of the emitted adapters are behaviourally "
                        "different objects despite the parametric near-identity")
    if not np.isfinite(b):
        out["R-C1b"] = "UNREADABLE: factor_mean or bias_only has no paired rows"
    elif b >= 5.0:
        out["R-C1b"] = (f"FIRES at {b:+.2f} >= +5 points -- the parametric localisation of the "
                        "constant away from the bias is behaviourally real")
    else:
        out["R-C1b"] = (f"DOES NOT FIRE: {b:+.2f} < +5 points -- the bias lost 0 of 52 slots "
                        "parametrically and does not lose behaviourally, so the parametric "
                        "localisation was behaviourally empty and is reported as such")
    return out


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    """tmp + rename. An in-place rewrite of a growing ledger that is SIGKILLed at walltime
    leaves a truncated parquet, and the next resume cannot read it -- losing the whole sweep
    rather than the last task."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def scorable(cfg, task) -> bool:
    from t2l_analysis.evaluate import eval_spec

    try:
        eval_spec(cfg, task)
        return True
    except NotImplementedError:
        return False


def select_tasks(cfg, n_tasks: int | None) -> list:
    """Held-out ids first -- they are unseen by the released checkpoint -- then grid cells.
    Tasks upstream scores by code execution or math extraction are skipped: the hf backend
    does not reproduce those metrics."""
    tasks = [t for t in registry.held_out_tasks(cfg) if scorable(cfg, t)]
    seen = {t.name for t in tasks}
    cells = registry.load_grid(cfg)
    for cell in sorted(cells):
        for task in cells[cell]:
            if task.name not in seen and scorable(cfg, task):
                tasks.append(task)
                seen.add(task.name)
    return tasks[:n_tasks] if n_tasks else tasks


def run_identity(cfg, tasks, seed: int, k: int, gen_meta: dict) -> dict:
    """What a stored row means, and nothing else.

    The swapped-donor derangement is a function of the WHOLE task list, so changing --tasks or
    the grid silently re-points every donor, and two configs can differ in max_new_tokens or
    attention kernel. Averaging cells from two such runs would dilute the headline contrast
    with nothing to show for it, so the ledger carries this stamp and refuses a resume that
    does not match it.

    The arm list is deliberately NOT here. An arm name is a label on its own rows and adding
    one cannot change what any earlier row means, so a new arm has to be able to resume an
    existing ledger -- that is the only sanctioned way to extend a scored sweep, and editing
    or reinterpreting an existing row is not one.
    """
    return {"tasks": ",".join(t.name for t in tasks), "seed": seed, "k": k,
            "subsample": cfg.eval.get("subsample"),
            "max_new_tokens": cfg.eval.get("max_new_tokens"),
            "attn": cfg.attn_implementation, "profile": cfg.profile.name,
            "module_order": ",".join(gen_meta.get("module_order", "").split(","))}


def resume_ledger(per_run_path, identity_path, identity: dict) -> tuple[list, set]:
    """Prior rows and the cells they cover, or a refusal if they were scored under other rules.

    Every (task, arm, description) is written as its own row and flushed after each task, so a
    job that dies at hour six keeps everything it scored and the next one skips it. An
    long sweep that has to restart from zero is worse than one that never started.
    """
    per_run_path, identity_path = Path(per_run_path), Path(identity_path)
    if not per_run_path.exists():
        return [], set()
    prior_identity = json.loads(identity_path.read_text()) if identity_path.exists() else None
    if prior_identity is None:
        # A ledger written before the stamp existed. Adopt it rather than discarding hours of
        # scoring, but say so, because nothing can verify what it was produced under.
        print("WARNING: runs.parquet carries no identity stamp -- adopting it unchecked. "
              "Its rows are assumed to come from this configuration.")
    elif prior_identity != identity:
        raise SystemExit(
            "runs.parquet was written under a different configuration and its rows would "
            f"be averaged with these:\n  existing: {prior_identity}\n  now:      {identity}\n"
            "Delete results/exp00_level0_behavioural/ to start fresh, or restore the old "
            "settings to resume."
        )
    runs = pd.read_parquet(per_run_path).to_dict("records")
    done = {(r["task"], r["arm"], r["description"] or "") for r in runs}
    print(f"resuming: {len(done)} (task, arm, description) cells already scored")
    return runs, done


def parse_arms(spec: str | None) -> tuple:
    """The arm subset to score this run, in ARMS order. Selection never changes the ledger's
    identity, so a run that scores only the new arms resumes the same ledger the full sweep
    wrote and appends to it."""
    if not spec:
        return ARMS
    wanted = [name for name in spec.replace(":", ",").split(",") if name.strip()]
    unknown = [name for name in wanted if name not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown} -- known arms are {list(ARMS)}")
    return tuple(arm for arm in ARMS if arm in set(wanted))


def write_summary(cfg, out_dir, runs, arms, identity, n_examples, seed, min_headroom):
    """scores.parquet and summary.json from the ledger, and the pre-committed readings.

    Separate from the scoring loop so it can be exercised without a base model: it runs
    once, at the end of an eight-hour job, and a crash here after every cell is scored is
    the most expensive place in the driver to find a bug.
    """
    runs_df = pd.DataFrame(runs)
    # Average the descriptions within a condition BEFORE pairing across tasks: the unit of
    # analysis is the task, and a condition's several descriptions are repeated measures of
    # the same cell rather than independent observations.
    scores = (runs_df.groupby(["task", "arm"], as_index=False)
              .agg(score=("score", "mean"), metric=("metric", "first"), n=("n", "first"),
                   n_descriptions=("score", "size")))
    scores.to_parquet(out_dir / "scores.parquet")

    wide = scores.pivot(index="task", columns="arm", values="score")
    task_rows = [
        TaskScores(task=name, aligned=r["aligned"], swapped=r["swapped"], base=r["base"],
                   oracle=r.get("oracle") if np.isfinite(r.get("oracle", np.nan)) else None,
                   paraphrase=r.get("paraphrase"), random=r.get("random"), null=r.get("null"),
                   extra={arm: r.get(arm) for arm in FIXED_ADAPTERS})
        for name, r in wide.to_dict(orient="index").items()
    ]
    keep, drop = level0.headroom_filter(task_rows, min_headroom)
    # Bootstrap the UNFILTERED rows through a statistic that re-selects inside each draw:
    # resampling an already-filtered list would reproduce the selection bias in every draw
    # instead of measuring it, and that bias runs toward "conditioning is vestigial".
    boot = (level0.bootstrap_over_tasks(
        task_rows, level0.pooled_rho_with_headroom(min_headroom), seed=seed)
        if keep else None)
    # The 2x2 needs BOTH axes. Passing nan for the ICC would silently read the verdict off the
    # bottom row, when Level 0's parametric half already measured it.
    measured_icc = float("nan")
    parametric = cfg.results / "exp00_level0_parametric" / "summary.json"
    if parametric.exists():
        measured_icc = json.loads(parametric.read_text())["pooled"]["icc"]
    pairs = {f"{a}_vs_{b}": level0.paired_difference(task_rows, a, b, seed=seed)
             for a, b in [("aligned", "swapped"), ("aligned", "paraphrase"),
                          ("aligned", "null"), ("aligned", "random"), *C1_CONTRASTS]}

    summary = {
        "profile": cfg.profile.name, "n_tasks": len(task_rows), "arms": list(ARMS),
        "arms_scored_this_run": list(arms),
        "closer_c1": read_closer_c1(pairs),
        "n_examples": n_examples, "seed": seed, "identity": identity,
        "tasks_with_usable_headroom": [r.task for r in keep],
        "tasks_excluded_from_rho": [r.task for r in drop],
        "pooled_rho": boot,
        "paired": pairs,
        "measured_icc": measured_icc,
        "reading": level0.read_result(measured_icc, pairs["aligned_vs_swapped"]["wilcoxon_p"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\naligned - swapped   {pairs['aligned_vs_swapped']['mean_diff']:+.2f} pts "
          f"[{pairs['aligned_vs_swapped']['lo']:+.2f}, {pairs['aligned_vs_swapped']['hi']:+.2f}] "
          f"wilcoxon p={pairs['aligned_vs_swapped']['wilcoxon_p']:.4g}")
    print(f"aligned - paraphrase {pairs['aligned_vs_paraphrase']['mean_diff']:+.2f} pts "
          "(a robustness check, not an effect)")
    if boot:
        print(f"pooled rho          {boot['point']:.3f} [{boot['lo']:.3f}, {boot['hi']:.3f}] "
              f"over {boot['n_tasks']} tasks with headroom >= {min_headroom}")
    else:
        print("pooled rho          NOT COMPUTABLE -- no task has an oracle anchor, so the "
              "denominator (acc_oracle - acc_base) does not exist")
    if drop:
        print(f"excluded from rho   {[r.task for r in drop]}")
    for a, b in C1_CONTRASTS:
        got = pairs[f"{a}_vs_{b}"]
        print(f"{a} - {b}  {got['mean_diff']:+.2f} pts "
              f"[{got['lo']:+.2f}, {got['hi']:+.2f}] over {got['n_tasks']} tasks "
              f"(wilcoxon p={got['wilcoxon_p']:.4g})")
    for name, verdict in summary["closer_c1"].items():
        print(f"{name}: {verdict}")
    print(f"written to {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--tasks", type=int, default=None, help="cap the task count")
    parser.add_argument("--subsample", type=int, default=None,
                        help="examples per task (default: config eval.subsample)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-headroom", type=float, default=5.0,
                        help="oracle-minus-base points a task needs to carry a rho")
    parser.add_argument("--descriptions-per-condition", type=int, default=3,
                        help="scores are averaged over this many descriptions per condition")
    parser.add_argument("--arms", default=None,
                        help="score only these arms (',' or ':' separated -- PBS -v splits on "
                             "commas). Every other arm's rows are left exactly as the ledger "
                             "already holds them. Default: all of them")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the generation cost, load nothing")
    args = parser.parse_args()

    arms = parse_arms(args.arms)

    cfg = load_config(profile=args.profile)
    if args.subsample:
        # Rebuild cfg, do not just remember the number: load_samples reads cfg.eval, so a
        # parsed-but-unapplied flag scores the config's 300 while summary.json claims 50.
        import dataclasses

        cfg = dataclasses.replace(cfg, eval={**cfg.eval, "subsample": args.subsample})
    out_dir = cfg.results / OUT_NAME
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    n_examples = args.subsample or cfg.eval.get("subsample")

    tasks = select_tasks(cfg, args.tasks)
    if len(tasks) < 2:
        raise SystemExit(f"need at least two scorable tasks for a swap, found {len(tasks)}")

    if args.dry_run:
        print(f"tasks: {len(tasks)} -- {[t.name for t in tasks]}")
        print(f"arms: {list(arms)}")
        # null is a singleton (deterministic), and the anchors and fixed adapters are one cell
        # each -- charging k to every condition overstated the plan by ~6x.
        k = args.descriptions_per_condition
        per_arm = {arm: (1 if arm in ("null", "base", "oracle", *FIXED_ADAPTERS) else k)
                   for arm in arms}
        cells = sum(per_arm.values())
        print(f"cells per task: {per_arm} = {cells}")
        print(f"generation calls: {len(tasks)} tasks x {cells} cells x {n_examples} = "
              f"{len(tasks) * cells * (n_examples or 0)} prompts")
        for arm in arms:
            if arm not in FIXED_ADAPTERS:
                continue
            path = cfg.results / FIXED_ADAPTERS[arm]
            state = "present" if path.exists() else "MISSING -- the arm will be skipped"
            print(f"fixed adapter {arm}: {state} ({path})")
        print(f"device={cfg.device}, backend={cfg.eval.get('backend')} -- CPU decoding at this "
              "scale is days; this arm belongs on the cluster")
        return

    per_run_path = out_dir / "runs.parquet"
    if not per_run_path.exists() and set(arms) != set(ARMS):
        # Caught here rather than in write_summary, which runs after every cell is scored: an
        # arm subset with no ledger to join produces hours of rows and then no summary.
        raise SystemExit(
            f"--arms selects {list(arms)} but there is no ledger at {per_run_path} for them to "
            "join -- the summary is computed against aligned/base/swapped. Run the full sweep "
            "first, or drop --arms."
        )

    from t2l_analysis.evaluate import score_task
    from t2l_analysis.generator import T2LGenerator

    gen = T2LGenerator(cfg, device=cfg.device)
    gibberish = level0.random_descriptions(gen.bundle.args)
    sets = level0.condition_descriptions({t.name: t.descriptions for t in tasks}, gibberish,
                                         args.descriptions_per_condition, args.seed)
    fixed = fixed_adapter_dicts(cfg, gen)
    for arm in arms:
        if arm in FIXED_ADAPTERS and fixed[arm] is None:
            print(f"WARNING: {arm} has no artifact at {cfg.results / FIXED_ADAPTERS[arm]} -- "
                  "the arm is skipped, not scored as zero")
    model, tokenizer = gen.bundle.model, gen.bundle.tokenizer

    identity = run_identity(cfg, tasks, args.seed, args.descriptions_per_condition, gen.meta)
    identity_path = out_dir / "run_identity.json"
    runs, done = resume_ledger(per_run_path, identity_path, identity)
    identity_path.write_text(json.dumps(identity, indent=2, default=str))

    for task in tasks:
        cond = sets[task.name]
        found = oracle_adapters(cfg, gen, task)
        oracle, oracle_config = found if found else (None, None)
        for arm in arms:
            arm_config = oracle_config if arm == "oracle" else None
            if arm == "base":
                jobs = [(None, None)]
            elif arm == "oracle":
                jobs = [] if oracle is None else [(oracle, None)]
            elif arm in FIXED_ADAPTERS:
                jobs = [] if fixed[arm] is None else [(fixed[arm], None)]
            else:
                jobs = [(None, d) for d in cond[arm]]
            for adapters, description in jobs:
                if (task.name, arm, description or "") in done:
                    continue
                if description is not None:
                    adapters = gen.adapters(description)
                result = score_task(cfg, model, tokenizer, task, adapters=adapters,
                                    adapter_config=arm_config)
                runs.append({"task": task.name, "arm": arm, "score": result["score"],
                             "metric": result["metric"], "n": result["n"],
                             "description": description})
                print(f"  {task.name:>12} {arm:>13}  {result['score']:6.2f} "
                      f"({result['metric']}, n={result['n']})", flush=True)
        _atomic_parquet(pd.DataFrame(runs), per_run_path)

    write_summary(cfg, out_dir, runs, arms, identity, n_examples, args.seed,
                  args.min_headroom)


if __name__ == "__main__":
    main()
