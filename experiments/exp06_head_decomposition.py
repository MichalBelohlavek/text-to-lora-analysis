"""Where the constant lives: the emitted adapter, split into the head's bias and its weights.

Levels 0-2 all describe T2L the same way -- one large learned constant plus a smaller
code-dependent perturbation -- and none of them says where the constant sits in theta. This
driver answers that without fitting anything, by using an exact algebraic identity about the
released SFT checkpoint (headmap.py carries the derivation and the upstream line numbers):

    A(z, l, m) = A_bias(m) + W_A(m) h        B(z, l, m) = B_bias(m) + W_B(m) h

with h the head input. The bias is one nn.Linear bias per module, so `s B_bias A_bias` is the
same rank-8 edit at every layer for every description -- and, because upstream zero-initialises
the head weight for SFT and copies the peft LoRA init into that bias, it is exactly what the
network emitted before training. Everything else in ΔW is driven by h.

Three objects are compared against the family mean the collapse hypothesis is about:

    bias      s B_b A_b            constant across BOTH layers and codes
    C_fact    s Bbar Abar          the FACTOR-mean adapter, code-independent, layer-specific
    C_mean    mean_z ΔW(z)         the family mean Level 0 built and scored behaviourally

C_fact and C_mean are not the same object: they differ by exactly the mean of the quadratic
term, so their gap is measured per slot rather than assumed away.

Three lessons from the adversarial review are built into what gets reported:

  * The decisive null for "the bias IS the constant" is not a random subspace -- every emitted
    adapter beats that -- but the other EMITTED adapters. Each headline is scored against the
    distribution over the family's own codes at the same slot.
  * Subspace statements are only made between objects of the same rank. The exact family mean
    has numerical rank ~2040 of d_out 2048, where a random rank-8 subspace already scores 7.97
    of a possible 8, so overlap against it is arithmetically vacuous. All subspace work is
    against the rank-8 truncation, whose retained energy is reported beside it.
  * Depth is reported through scale-free statistics only. The bias term's norm is frozen across
    layers by construction while the constant's grows, so an energy share by depth is a
    denominator effect and restates Level 1's budget profile rather than adding to it.

Reads (nothing is regenerated):
    results/<source-run>/adapters.parquet, summary.json, mean_adapter.safetensors
    results/cache/gen/*.safetensors                  the cached generations for those descriptions
    results/level2_pairs/sigma_factors.safetensors   optional, --sigma

Outputs under results/exp06_head_decomposition/:
    slots.parquet, terms.parquet, summary.json, figures/*.png

The reconstruction certificate is not decoration. Everything here decomposes an identity, so
the run refuses to compute a statistic until it has rebuilt cached adapters from the head
weights to float32 tolerance -- a wrong reshape would otherwise give a perfectly
self-consistent decomposition of the wrong object.
"""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from t2l_analysis import nulls
from t2l_analysis.cache import load_tensors
from t2l_analysis.config import load_config
from t2l_analysis.deltaw import DeltaW, gram, stack_slot
from t2l_analysis.generator import generation_key
from t2l_analysis.headmap import (alignment, deviation_terms, explained_by, head_terms,
                                  module_heads, projection_shares)

OUT_NAME = "exp06_head_decomposition"
RECONSTRUCTION_TOLERANCE = 1e-5


def read_source_run(cfg, name: str) -> dict:
    """The description list, meta and scaling of the run whose adapters are being decomposed.

    Taking meta from the run rather than rebuilding it from the config is deliberate: the cache
    key contains the attention implementation and the checkpoint path, so the same description
    generated locally and on the cluster are different entries. Reading the run's own record
    means this driver either finds exactly that run's adapters or reports them missing -- it can
    never quietly decompose a different population, which also fixes the estimand: the
    per-description mean over that run's descriptions, the same population that produced
    mean_adapter.safetensors.
    """
    run_dir = Path(cfg.results) / name
    record = json.loads((run_dir / "summary.json").read_text())
    table = pd.read_parquet(run_dir / "adapters.parquet")
    return {"dir": run_dir, "meta": record["meta"], "scaling": float(record["scaling"]),
            "table": table, "descriptions": table["description"].tolist(), "record": record}


def load_mean_adapter(path: Path, scaling: float) -> dict:
    """The stored rank-8 family mean, back in the geometry a generated adapter lives in.

    exp00 divides the LoRA scaling out of B before saving, because peft re-applies it on every
    forward. A consumer comparing against generated adapters has to put it back or every
    magnitude is wrong by a factor of 5.66 while every cosine stays right -- exactly the kind
    of error that survives review.
    """
    from safetensors.numpy import load_file

    slots: dict = {}
    for key, value in load_file(str(path)).items():
        layer, module, side = key.split("/")
        slots.setdefault((int(layer), module), {})[side] = np.asarray(value, dtype=np.float64)
    return {slot: DeltaW(sides["A"], sides["B"], scaling) for slot, sides in slots.items()}


def read_slot(cfg, meta: dict, descriptions: list[str], slot) -> tuple[list, list]:
    """The N emitted factor pairs for one (layer, module), straight from the cache.

    h is deliberately NOT read: the head-driven part of each factor is obtained by subtracting
    the bias, which is exact, rather than by recomputing W h, which agrees with the cache only
    to ~1e-7 relative and costs a [34816, 2048] product per adapter.
    """
    layer, module = slot
    names = [f"adapters/{layer}/{module}/A", f"adapters/{layer}/{module}/B"]
    A_stack, B_stack = [], []
    for description in descriptions:
        got = load_tensors(cfg, "gen", generation_key(meta, description=description,
                                                      kind="intermediates"), names)
        if got is None:
            raise FileNotFoundError(
                f"no cached generation for {description[:60]!r} under meta {meta} -- run the "
                "source experiment on this machine, or point --source-run at a run whose cache "
                "is present here"
            )
        A_stack.append(got[names[0]].numpy().astype(np.float64))
        B_stack.append(got[names[1]].numpy().astype(np.float64))
    return A_stack, B_stack


def certify_split(heads: dict, cfg, meta: dict, descriptions: list[str], slots, n: int) -> dict:
    """Reproduce cached adapters from the head weights before trusting any decomposition."""
    rng = np.random.default_rng(0)
    picks = [(descriptions[i], slots[j]) for i, j in
             zip(rng.integers(0, len(descriptions), n), rng.integers(0, len(slots), n))]
    worst, rows = 0.0, []
    for description, (layer, module) in picks:
        got = load_tensors(cfg, "gen", generation_key(meta, description=description,
                                                      kind="intermediates"),
                           [f"adapters/{layer}/{module}/A", f"adapters/{layer}/{module}/B",
                            f"hidden/mlp3/{module}"])
        error = heads[module].verify_against(got[f"adapters/{layer}/{module}/A"],
                                             got[f"adapters/{layer}/{module}/B"],
                                             got[f"hidden/mlp3/{module}"][layer])
        worst = max(worst, error["max_rel"])
        rows.append({"layer": layer, "module": module, **error})
    return {"n_checked": len(picks), "max_relative_error": worst,
            "tolerance": RECONSTRUCTION_TOLERANCE, "passed": bool(worst < RECONSTRUCTION_TOLERANCE),
            "worst_row": max(rows, key=lambda r: r["max_rel"]) if rows else None}


def _p_value(observed: float, draws: np.ndarray, greater: bool = True) -> float:
    hits = (draws >= observed).sum() if greater else (draws <= observed).sum()
    return float((1 + hits) / (1 + draws.size))


def norm_matched_null(reference: DeltaW, target: DeltaW, n_draws: int, seed: int) -> dict:
    """What a structureless edit of the SAME SIZE would have scored on the same target.

    The weaker of the two nulls this driver runs, and the one that answers "is any rank-8 edge
    of that magnitude worth this much". The stronger null is the family's own adapters, which
    is what separates "the bias is the constant" from "everything is the constant".
    """
    rng = np.random.default_rng(seed)
    d_out, d_in = reference.shape
    scale = reference.frobenius_norm()
    draws = np.empty(n_draws)
    for i in range(n_draws):
        candidate = DeltaW(rng.normal(size=(reference.rank, d_in)),
                           rng.normal(size=(d_out, reference.rank)), 1.0)
        candidate = candidate * (scale / candidate.frobenius_norm())
        draws[i] = alignment(candidate, target)["projection_share"]
    return {"null_mean": float(draws.mean()), "null_sd": float(draws.std()),
            "null_q95": float(np.quantile(draws, 0.95)), "n_draws": int(n_draws)}


def slot_metrics(A_stack, B_stack, A_bias, B_bias, mean8: DeltaW, scaling: float,
                 haar: dict | None, null_draws: int, seed: int,
                 subspace: bool) -> tuple[dict, pd.DataFrame]:
    """Every constant-versus-mean number for one slot, in whichever metric the A-side carries.

    Passing an A-side already contracted against the activation factor makes every Frobenius
    quantity below a Sigma quantity, which is the identity DeltaW.in_metric documents -- one
    implementation, two inputs, so the two columns of a result table cannot drift apart.

    `subspace` is False for the Sigma pass on purpose: in_metric moves only the A factor, so
    every column space, principal angle and subspace overlap is bit-identical between the two
    metrics. Recomputing them would produce a second copy of the same numbers and invite the
    reader to treat them as independent evidence.
    """
    n = len(A_stack)
    deltas = stack_slot(A_stack, B_stack, scaling)
    bias = DeltaW(A_bias, B_bias, scaling)
    A_bar, B_bar = np.mean(A_stack, axis=0), np.mean(B_stack, axis=0)
    constant = DeltaW(A_bar, B_bar, scaling)

    # One Gram carries every inner product the slot needs. The exact family mean is the average
    # of the adapter block, so <x, mean> is a row mean and ||mean||^2 is the block mean -- no
    # rank-8N object is materialised and no SVD is spent on one.
    G = gram([bias, constant, mean8] + list(deltas))
    block = slice(3, 3 + n)
    mean_energy = float(G[block, block].mean())
    row = {
        "n_adapters": n,
        "bias_norm": float(np.sqrt(G[0, 0])),
        "constant_factmean_norm": float(np.sqrt(G[1, 1])),
        "mean_rank8_norm": float(np.sqrt(G[2, 2])),
        "mean_exact_norm": float(np.sqrt(mean_energy)),
        "median_adapter_norm": float(np.median(np.sqrt(np.diag(G)[block]))),
        "rank8_energy_share_of_exact_mean": float(G[2, 2] / mean_energy),
        "cos_bias_constant": float(G[0, 1] / np.sqrt(G[0, 0] * G[1, 1])),
    }
    # The gap between the factor-mean adapter and the true family mean is exactly the mean of
    # the quadratic term. Reporting it is what stops that constant being charged to the
    # perturbation and read as a depth finding.
    inner_cf = float(G[1, block].mean())
    row["constant_vs_mean_gap"] = float(
        np.sqrt(max(mean_energy + G[1, 1] - 2 * inner_cf, 0.0)) / np.sqrt(mean_energy))

    for index, name in ((0, "bias"), (1, "constant")):
        inner = float(G[index, block].mean())
        row[f"{name}_vs_mean_projection_share"] = inner / mean_energy
        row[f"{name}_vs_mean_cosine"] = inner / np.sqrt(G[index, index] * mean_energy)
        row[f"{name}_vs_mean_norm_ratio"] = float(np.sqrt(G[index, index] / mean_energy))

    # The single-adapter null: what the family's OWN codes score on the same statistic at the
    # same slot. Every emitted adapter contains the constant too, so this is the comparison
    # that can distinguish "the bias is the constant" from "everything is the constant".
    self_norms = np.sqrt(np.diag(G)[block])
    cos_draws = np.asarray(G[block, block].mean(axis=1)) / (self_norms * np.sqrt(mean_energy))
    share_draws = np.asarray(G[block, block].mean(axis=1)) / mean_energy
    for index, name in ((0, "bias"), (1, "constant")):
        row[f"{name}_vs_mean_cosine_p_single"] = _p_value(row[f"{name}_vs_mean_cosine"], cos_draws)
        row[f"{name}_vs_mean_share_p_single"] = _p_value(row[f"{name}_vs_mean_projection_share"],
                                                         share_draws)
    row["single_adapter_cosine_median"] = float(np.median(cos_draws))
    row["single_adapter_cosine_q05"] = float(np.quantile(cos_draws, 0.05))
    row["single_adapter_share_median"] = float(np.median(share_draws))

    if subspace:
        for index, (name, term) in enumerate((("bias", bias), ("constant", constant))):
            got = explained_by(term, mean8)
            for key in ("projection_share", "cosine", "subspace_energy", "rejected_energy",
                        "subspace_overlap", "norm_ratio"):
                row[f"{name}_vs_mean8_{key}"] = got[key]
            row[f"{name}_vs_mean8_overlap_over_haar"] = got["subspace_overlap"] / haar["mean"]
            row[f"{name}_vs_mean8_overlap_p_haar"] = nulls.overlap_p_value(
                got["subspace_overlap"], haar)
            for key, value in norm_matched_null(term, mean8, null_draws, seed).items():
                row[f"{name}_vs_mean8_{key}"] = value
        # ...and the same two statistics for every emitted adapter, which is the null that
        # matters. col(ΔW) does not move under in_metric, so this pass is metric-free.
        basis8 = mean8.column_basis()
        overlaps = np.empty(n)
        projected = np.empty(n)
        target_energy = mean8.frobenius_inner(mean8)
        for i, delta in enumerate(deltas):
            Q = delta.column_basis()
            overlaps[i] = float(np.sum((Q.T @ basis8) ** 2))
            projected[i] = mean8.project(Q).frobenius_inner(mean8.project(Q)) / target_energy
        row["single_adapter_overlap_median"] = float(np.median(overlaps))
        row["single_adapter_overlap_q05"] = float(np.quantile(overlaps, 0.05))
        row["single_adapter_projected_median"] = float(np.median(projected))
        for name in ("bias", "constant"):
            row[f"{name}_vs_mean8_overlap_p_single"] = _p_value(
                row[f"{name}_vs_mean8_subspace_overlap"], overlaps)
            row[f"{name}_vs_mean8_projected_p_single"] = _p_value(
                row[f"{name}_vs_mean8_subspace_energy"], projected)

    per_adapter = []
    for i in range(n):
        terms = projection_shares(head_terms(A_stack[i], B_stack[i], A_bias, B_bias, scaling),
                                  deltas[i])
        deviation = deltas[i] - constant
        pert = projection_shares(deviation_terms(A_stack[i], B_stack[i], A_bar, B_bar, scaling),
                                 deviation)
        deviation_norm = deviation.frobenius_norm()
        per_adapter.append({
            "adapter": i,
            "delta_norm": float(self_norms[i]),
            "deviation_norm": deviation_norm,
            "deviation_over_constant": deviation_norm / row["constant_factmean_norm"],
            "cos_delta_mean": float(cos_draws[i]),
            **{f"share_{k}": v for k, v in terms["projection"].items()},
            **{f"energy_{k}": v for k, v in terms["energy"].items()},
            **{f"pert_{k}": v for k, v in pert["projection"].items()},
            **{f"pert_energy_{k}": v for k, v in pert["energy"].items()},
            "term_cross_budget": terms["cross_budget"], "pert_cross_budget": pert["cross_budget"],
            "term_closure": terms["closure"], "pert_closure": pert["closure"],
        })
    frame = pd.DataFrame(per_adapter)
    for column in [c for c in frame.columns if c.startswith(("share_", "pert_", "energy_"))]:
        row[f"median_{column}"] = float(frame[column].median())
    row["median_deviation_over_constant"] = float(frame["deviation_over_constant"].median())
    row["median_term_cross_budget"] = float(frame["term_cross_budget"].median())
    row["median_pert_cross_budget"] = float(frame["pert_cross_budget"].median())
    row["max_closure_error"] = float(np.abs(
        pd.concat([frame["term_closure"], frame["pert_closure"]]) - 1.0).max())
    return row, frame


def in_sigma(stack, sigma) -> list:
    """The A-side of a factor stack, re-expressed so Frobenius geometry is Sigma geometry.

    Exactly DeltaW.in_metric's transform, applied once per adapter to the A factor alone --
    which is all in_metric moves. Doing it here rather than per constructed term means the
    [d_in, n] contraction happens once per adapter instead of once per term, and the bias and
    factor-mean sides come along for free because they are linear in A.
    """
    Y = np.asarray(sigma, dtype=np.float64)
    scale = 1.0 / np.sqrt(Y.shape[0])
    return [A @ Y.T * scale for A in stack]


def write_figures(slots: pd.DataFrame, terms: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for module, part in slots.groupby("module"):
        part = part.sort_values("layer")
        line, = axes[0].plot(part["layer"], part["bias_vs_mean_cosine"], marker="o", ms=3,
                             label=f"{module}: bias")
        axes[0].plot(part["layer"], part["single_adapter_cosine_median"], ls=":", lw=1,
                     color=line.get_color(), label=f"{module}: a single adapter")
        axes[1].plot(part["layer"], part["bias_vs_mean8_subspace_overlap"], marker="o", ms=3,
                     label=f"{module}: bias")
        axes[1].plot(part["layer"], part["single_adapter_overlap_median"], ls=":", lw=1,
                     label=f"{module}: a single adapter")
        axes[2].plot(part["layer"], part["median_pert_quadratic"], marker="o", ms=3, label=module)
    axes[0].set(xlabel="layer", ylabel="cosine with the family mean",
                title="is the bias the constant?")
    axes[1].set(xlabel="layer", ylabel="subspace overlap with the rank-8 mean (max 8)",
                title="does it act in the same directions?")
    axes[2].set(xlabel="layer", ylabel="share of the perturbation",
                title="the quadratic term")
    axes[2].axhline(0.0, color="k", lw=0.5)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "constant_by_depth.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("share_bias_bias", "share_bias_head", "share_head_bias", "share_head_head"):
        axes[0].hist(terms[name], bins=60, histtype="step", label=name.replace("share_", ""))
    axes[0].set(xlabel="projection share of the emitted edit", ylabel="(adapter, slot) cells",
                title="the four exact terms")
    for name in ("pert_linear_in_A", "pert_linear_in_B", "pert_quadratic"):
        axes[1].hist(terms[name], bins=60, histtype="step", label=name.replace("pert_", ""))
    axes[1].set(xlabel="projection share of the perturbation", ylabel="(adapter, slot) cells",
                title="is the perturbation linear in the code?")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "term_shares.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--source-run", default="exp00_level0_parametric",
                        help="the run whose descriptions, meta and mean adapter are decomposed")
    parser.add_argument("--slots", type=int, default=None, help="first N slots only (debug)")
    parser.add_argument("--null-draws", type=int, default=200)
    parser.add_argument("--haar-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--sigma", action="store_true",
                        help="repeat every inner-product number in the Sigma metric, read from "
                             "a saved run's activation factors")
    args = parser.parse_args()

    cfg = load_config(profile=args.profile)
    out_dir = Path(cfg.results) / OUT_NAME
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    source = read_source_run(cfg, args.source_run)
    scaling = source["scaling"]
    mean8 = load_mean_adapter(source["dir"] / "mean_adapter.safetensors", scaling)
    slots = sorted(mean8, key=lambda s: (s[0], s[1]))
    if args.slots:
        slots = slots[: args.slots]
    modules = sorted({m for _, m in slots})
    rank, d_in = mean8[slots[0]].rank, mean8[slots[0]].shape[1]
    d_out = {m: mean8[(0, m)].shape[0] for m in modules}
    heads = module_heads(cfg.profile.t2l_checkpoint, modules, rank, d_in, d_out, scaling)
    bias_factors = {m: heads[m].factors(None) for m in modules}
    print(f"exp06: {len(source['descriptions'])} adapters x {len(slots)} slots from "
          f"{args.source_run}, scaling={scaling:.4f}, modules={modules}")

    certificate = certify_split(heads, cfg, source["meta"], source["descriptions"], slots, 24)
    print(f"split certificate: max relative reconstruction error "
          f"{certificate['max_relative_error']:.2e} over {certificate['n_checked']} checks")
    if not certificate["passed"]:
        raise SystemExit(
            f"the head split does not reproduce cached adapters (worst {certificate['worst_row']})"
            " -- every number below would decompose the wrong object, so nothing is written")

    haar = {m: nulls.subspace_overlap_null(d_out[m], rank, args.haar_samples, args.seed)
            for m in modules}
    print("Haar subspace nulls: " + ", ".join(
        f"{m} {haar[m]['mean']:.4f} (analytic {haar[m]['analytic_mean']:.4f})" for m in modules))

    sigma_path = Path(cfg.results) / "level2_pairs" / "sigma_factors.safetensors"
    if args.sigma and not sigma_path.exists():
        raise SystemExit(f"--sigma needs {sigma_path}, which is not on this machine")

    slot_rows, term_rows = [], []
    with contextlib.ExitStack() as stack:
        sigma_handle = None
        if args.sigma:
            from safetensors import safe_open

            sigma_handle = stack.enter_context(
                safe_open(str(sigma_path), framework="pt", device="cpu"))
        for n, slot in enumerate(slots, 1):
            layer, module = slot
            A_stack, B_stack = read_slot(cfg, source["meta"], source["descriptions"], slot)
            A_bias, B_bias = bias_factors[module]
            row, frame = slot_metrics(A_stack, B_stack, A_bias, B_bias, mean8[slot], scaling,
                                      haar[module], args.null_draws, args.seed + layer,
                                      subspace=True)
            if sigma_handle is not None:
                sigma = sigma_handle.get_tensor(f"{layer}/{module}").numpy().astype(np.float64)
                A_sig = in_sigma(A_stack, sigma)
                A_bias_sig = in_sigma([A_bias], sigma)[0]
                mean8_sig = mean8[slot].in_metric(sigma)
                sigma_row, _ = slot_metrics(A_sig, B_stack, A_bias_sig, B_bias, mean8_sig,
                                            scaling, None, args.null_draws, args.seed + layer,
                                            subspace=False)
                row.update({f"sigma_{k}": v for k, v in sigma_row.items()})
            slot_rows.append({"layer": layer, "module": module, **row})
            for record in frame.to_dict("records"):
                term_rows.append({"layer": layer, "module": module, **record})
            print(f"  slot {n}/{len(slots)} L{layer} {module}: "
                  f"cos(bias, mean) {row['bias_vs_mean_cosine']:+.4f} "
                  f"(a single adapter scores {row['single_adapter_cosine_median']:+.4f}, "
                  f"p={row['bias_vs_mean_cosine_p_single']:.3f}), "
                  f"C_fact gap {row['constant_vs_mean_gap']:.4f}, "
                  f"quadratic {row['median_pert_quadratic']:+.4f}", flush=True)

    slots_frame = pd.DataFrame(slot_rows)
    terms_frame = pd.DataFrame(term_rows)
    table = source["table"][["task", "slot_index", "description"]].reset_index(drop=True)
    terms_frame = terms_frame.merge(table.assign(adapter=table.index), on="adapter", how="left")

    from scipy.stats import spearmanr

    def depth_trend(column: str) -> float:
        return float(spearmanr(slots_frame["layer"], slots_frame[column]).statistic)

    beats_single = int((slots_frame["bias_vs_mean_cosine"]
                        > slots_frame["single_adapter_cosine_median"]).sum())
    pooled = {
        "median_bias_cosine": float(slots_frame["bias_vs_mean_cosine"].median()),
        "median_single_adapter_cosine": float(
            slots_frame["single_adapter_cosine_median"].median()),
        "slots_where_bias_beats_the_median_adapter": beats_single,
        "n_slots": int(len(slots_frame)),
        "median_bias_overlap": float(slots_frame["bias_vs_mean8_subspace_overlap"].median()),
        "median_single_adapter_overlap": float(
            slots_frame["single_adapter_overlap_median"].median()),
        "median_constant_cosine": float(slots_frame["constant_vs_mean_cosine"].median()),
        "median_constant_gap": float(slots_frame["constant_vs_mean_gap"].median()),
        "slots_with_constant_gap_over_10pct": int(
            (slots_frame["constant_vs_mean_gap"] > 0.10).sum()),
        "median_quadratic_share": float(terms_frame["pert_quadratic"].median()),
        "median_quadratic_energy": float(terms_frame["pert_energy_quadratic"].median()),
        "slots_with_quadratic_over_15pct": int(
            (slots_frame["median_pert_quadratic"] > 0.15).sum()),
        "median_term_cross_budget": float(terms_frame["term_cross_budget"].median()),
        "median_pert_cross_budget": float(terms_frame["pert_cross_budget"].median()),
        "median_deviation_over_constant": float(terms_frame["deviation_over_constant"].median()),
        "depth_trend_bias_cosine": depth_trend("bias_vs_mean_cosine"),
        "depth_trend_single_adapter_cosine": depth_trend("single_adapter_cosine_median"),
        "depth_trend_quadratic": depth_trend("median_pert_quadratic"),
        "max_closure_error": float(slots_frame["max_closure_error"].max()),
    }
    summary = {
        "profile": cfg.profile.name, "checkpoint": str(cfg.profile.t2l_checkpoint),
        "source_run": args.source_run, "source_meta": source["meta"],
        "estimand": "per-description mean over the source run's descriptions, the same "
                    "population that produced mean_adapter.safetensors",
        "n_adapters": len(source["descriptions"]), "n_slots": len(slots), "scaling": scaling,
        "seed": args.seed, "reconstruction": certificate,
        "haar_null": {m: {k: v for k, v in haar[m].items() if k != "draws"} for m in modules},
        "sigma": {"enabled": bool(args.sigma), "source": str(sigma_path) if args.sigma else None,
                  "identity": json.loads((sigma_path.parent / "sigma_identity.json").read_text())
                  if args.sigma and (sigma_path.parent / "sigma_identity.json").exists() else None,
                  "note": "subspace quantities are metric-free (in_metric moves only A) and are "
                          "reported once, in the Frobenius pass"},
        "pooled": pooled,
    }
    slots_frame.to_parquet(out_dir / "slots.parquet")
    terms_frame.to_parquet(out_dir / "terms.parquet")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_figures(slots_frame, terms_frame, out_dir)

    print(f"\ncos(bias, family mean), median over slots      {pooled['median_bias_cosine']:+.4f}")
    print(f"  what a single emitted adapter scores          "
          f"{pooled['median_single_adapter_cosine']:+.4f}")
    print(f"  slots where the bias beats the median adapter "
          f"{beats_single}/{pooled['n_slots']}")
    print(f"cos(factor-mean adapter, family mean)           "
          f"{pooled['median_constant_cosine']:+.4f}   "
          f"(gap {pooled['median_constant_gap']:.4f} of the mean's norm)")
    print(f"quadratic share of the perturbation             "
          f"{pooled['median_quadratic_share']:+.4f}")
    print(f"Spearman(layer, cos(bias, mean))                "
          f"{pooled['depth_trend_bias_cosine']:+.4f}   "
          f"(single adapter: {pooled['depth_trend_single_adapter_cosine']:+.4f})")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
