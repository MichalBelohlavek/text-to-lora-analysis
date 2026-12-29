"""Settle which q/v -> layer-type-embedding assignment the checkpoint was TRAINED with.

peft stores `target_modules` as a set, and upstream builds `module_to_int` from its iteration
order, then indexes the trained `layer_type_encoder` embedding with it. Python randomises set
iteration per process, so the assignment is not recorded anywhere and cannot be read off the
weights: the two embedding rows are anonymous and the heads are name-keyed, so nothing gives
it away. loading.pin_module_order makes the choice explicit and reproducible; this driver
decides WHICH choice is right.

The test is behavioural and self-contained -- it needs no published reference number, which
matters because vLLM on the cluster is off-pin (0.5.1 against upstream's 0.5.4) and so gate 1's
comparison against upstream's table is weakened there. Under the wrong order the hypernetwork
receives the "v" embedding while generating q's adapter and vice versa, so it is being asked
to fill a slot with a coordinate that means something else. Both orders produce well-formed
adapters of the right shape, so only accuracy can separate them.

Reading it: the correct order should beat the swapped one, and both should beat the base
model (otherwise the adapter is not helping at all and the comparison is meaningless). If the
two orders score within noise of each other, that is itself a finding -- it would mean the
layer-type embedding carries almost no information, and the module_order question stops
mattering for anything downstream.
"""

import argparse
import dataclasses
import json

import numpy as np
import pandas as pd

from t2l_analysis import level0, registry
from t2l_analysis.config import load_config

OUT_NAME = "module_order_probe"


def scorable(cfg, task) -> bool:
    from t2l_analysis.evaluate import eval_spec

    try:
        eval_spec(cfg, task)
        return True
    except NotImplementedError:
        return False


def pick_tasks(cfg, n_tasks: int) -> list:
    tasks = [t for t in registry.held_out_tasks(cfg) if scorable(cfg, t)]
    seen = {t.name for t in tasks}
    cells = registry.load_grid(cfg)
    for cell in sorted(cells):
        for task in cells[cell]:
            if task.name not in seen and scorable(cfg, task):
                tasks.append(task)
                seen.add(task.name)
    return tasks[:n_tasks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--subsample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = load_config(profile=args.profile)
    if args.subsample:
        cfg = dataclasses.replace(cfg, eval={**cfg.eval, "subsample": args.subsample})
    out_dir = cfg.results / OUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = pick_tasks(cfg, args.tasks)
    print(f"module-order probe on {len(tasks)} tasks: {[t.name for t in tasks]}")

    from t2l_analysis.evaluate import score_task
    from t2l_analysis.generator import T2LGenerator

    rows = []
    for order in (["q_proj", "v_proj"], ["v_proj", "q_proj"]):
        run_cfg = dataclasses.replace(cfg, module_order=order)
        gen = T2LGenerator(run_cfg, device=run_cfg.device)
        model, tokenizer = gen.bundle.model, gen.bundle.tokenizer
        label = ",".join(order)
        for task in tasks:
            desc = level0.sample_descriptions(task.descriptions, 8, args.seed, task.name)[0]
            adapters = gen.adapters(desc)
            scored = score_task(run_cfg, model, tokenizer, task, adapters=adapters)
            rows.append({"order": label, "task": task.name, "score": scored["score"],
                         "metric": scored["metric"], "n": scored["n"]})
            print(f"  {label:>17} {task.name:>10} {scored['score']:6.2f}", flush=True)
        if order[0] == "q_proj":   # the base anchor does not depend on the order
            for task in tasks:
                scored = score_task(run_cfg, model, tokenizer, task, adapters=None)
                rows.append({"order": "base", "task": task.name, "score": scored["score"],
                             "metric": scored["metric"], "n": scored["n"]})
                print(f"  {'base':>17} {task.name:>10} {scored['score']:6.2f}", flush=True)
        del gen, model
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()

    from scipy import stats

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "scores.parquet")
    wide = df.pivot(index="task", columns="order", values="score")
    means = wide.mean()

    # Comparing two unpaired means and writing down whichever is larger would record a coin
    # flip as a decision -- and this choice enters every cache key and every Level 0/1 number.
    # The tasks are paired, so test them paired, and refuse a verdict inside noise.
    qv, vq = wide["q_proj,v_proj"], wide["v_proj,q_proj"]
    diff = (qv - vq).dropna()
    t_p = float(stats.ttest_1samp(diff, 0).pvalue) if len(diff) > 1 else float("nan")
    try:
        w_p = float(stats.wilcoxon(diff).pvalue)
    except ValueError:
        w_p = float("nan")
    decisive = np.isfinite(t_p) and t_p < 0.05
    verdict = (("q_proj,v_proj" if diff.mean() > 0 else "v_proj,q_proj") if decisive
               else "INDISTINGUISHABLE")
    beats_base = {name: float((wide[name] - wide["base"]).mean())
                  for name in ("q_proj,v_proj", "v_proj,q_proj")}
    summary = {"means": means.to_dict(), "per_task": wide.to_dict(),
               "verdict": verdict, "mean_diff": float(diff.mean()),
               "wins_for_qv": int((diff > 0).sum()), "n_paired": int(len(diff)),
               "t_p": t_p, "wilcoxon_p": w_p,
               "adapter_minus_base": beats_base,
               "n_tasks": len(tasks), "subsample": cfg.eval.get("subsample")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nmean score by order:")
    for name, value in means.items():
        print(f"  {name:>17} {value:6.2f}")
    print(f"\npaired q,v minus v,q: {diff.mean():+.2f} pts, {summary['wins_for_qv']}/"
          f"{summary['n_paired']} wins, t_p={t_p:.3f}, wilcoxon_p={w_p:.3f}")
    print(f"verdict: {verdict}")
    if verdict == "INDISTINGUISHABLE":
        print("The layer-type embedding carries little information about which module it is "
              "filling, so module_order is not load-bearing. Keep the checkpoint's own order.")
    for name, delta in beats_base.items():
        print(f"  {name:>17} minus base: {delta:+.2f} pts")


if __name__ == "__main__":
    main()
