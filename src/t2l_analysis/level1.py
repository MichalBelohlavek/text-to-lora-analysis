"""Level 1 -- what does one adapter do?

Level 0 established that the map responds to z. This level asks what a single output IS,
for two reasons. The
oracle LoRA is the only ground truth available -- it is what adaptation to this task looks
like when done directly -- and T2L's output either resembles it or does not, both
informative. And whichever layers carry the signal are where to look further.

Three sub-questions.

LOCALIZATION -- where in the network does the update live? Raw Frobenius norms are not
comparable across modules whose shapes differ (gemma-2-2b is GQA: q_proj is 2304->2048,
v_proj 2304->1024), so normalise two ways. `relative_change` = ||ΔW|| / ||W_0|| is about
IMPACT: the same update perturbs a small-weight layer's function more. `budget_share` =
||ΔW|| / sum of all ||ΔW|| is about ALLOCATION: what the hypernetwork chose to do with a
fixed total, independent of the base model's scale. They can point in opposite directions,
and where they disagree relative change is closer to what the base model experiences.

Then the question that decides how much of the schema/index story is already settled: is the
profile the SAME SHAPE across tasks? A fixed profile with task-dependent magnitude is a very
different object from a task-dependent profile. Stack the budget-share profiles into a
[T, n_slots] matrix, row-normalise, and take the SVD: a dominant first singular value means
one shared allocation policy with per-task scale. profile_shape() reports
sigma_1^2 / sum sigma_i^2, whose null comes from shuffling entries within tasks
(nulls.profile_shuffle_null) -- that preserves each task's total and its multiset of slot
magnitudes, destroying only WHERE it spends.

SPECTRUM -- is the nominal rank 8 actually used, or is the effective rank ~2? This is easy
to skip and should not be. Effective rank upper-bounds how many directions exist for tasks
to avoid each other in, so if every task's update is effectively rank-1 per layer they are
all competing for one direction. Counting
argument: T tasks at effective rank rbar need T*rbar <= d to be mutually orthogonal, which
at d=2048 permits 256 tasks at rbar=8 but 1024 at rbar=2 -- and that is the optimistic bound
assuming the hypernetwork actively spreads tasks out, which nothing rewards it for. Three
measures, because they disagree informatively: stable rank is dominated by the top singular
value, entropy rank is most sensitive to a long thin tail, participation ratio sits between.
Agreement means a clean spectrum; disagreement means one dominant direction plus a diffuse
correction, which composes very differently.

AGREEMENT WITH THE ORACLE -- three strictness levels, and their disagreement is the finding.
(a) subspace overlap, which ignores magnitude;
(b) Frobenius cosine, which asks whether they push the same way;
(c) functional agreement in the Sigma metric, which is the one that matters, because two
adapters can be far apart in weight space and act identically on the activations that
actually occur. Report all three; when (c) disagrees with (a) and (b), that gap is a result.

RESCALE OR RE-ROUTE -- project ΔW onto the top-k left singular subspace of W_0 and sweep k.
High means the update amplifies what the base weight already does; low means it writes into
directions the base model barely uses. This is the first real predictor of whether two
adapters will collide, because updates concentrated in W_0's top-k are competing for the
same k directions regardless of what their descriptions say -- a bottleneck imposed by the
base model rather than by the hypernetwork. Compare against the isotropic baseline k/d_out;
the gap is the signal, not the raw ratio.

Traps this module is built around: rsLoRA scaling enters once, in DeltaW (alpha/r * sqrt(r)
~ 5.66, not alpha/r = 2 -- a silent factor of 2.83 in every norm that looks like a plausible
result). Oracles must match rank, target modules and scaling or the comparison is confounded
-- the public Lots-of-LoRAs adapters do not (see README), so oracle_agreement() refuses
mismatched shapes rather than comparing anyway. And no null, no claim: subspace overlap
without nulls.subspace_overlap_null is not a statement.
"""

from __future__ import annotations

import numpy as np

from .deltaw import DeltaW


def _dense(x) -> np.ndarray:
    """Base weights are bf16, which numpy cannot read; the upcast through float32 is exact."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().float()
    return np.asarray(x, dtype=np.float64)


# -- localization ----------------------------------------------------------


def localization(adapters: dict, base_weights: dict, scaling: float) -> list[dict]:
    """Per slot: Frobenius norm, relative change against W_0, and share of the budget.

    `base_weights` maps slot -> W_0 [d_out, d_in]; a slot missing from it gets a nan
    relative_change rather than being dropped, so the budget shares still sum to 1.
    """
    rows = []
    norms = {}
    for slot, pair in adapters.items():
        delta = DeltaW.from_slot(pair, scaling)
        norms[slot] = delta.frobenius_norm()
    total = sum(norms.values())
    for slot in sorted(adapters, key=str):
        layer, module = slot
        W = base_weights.get(slot)
        base_norm = float(np.linalg.norm(_dense(W))) if W is not None else float("nan")
        rows.append({
            "layer": layer, "module": module, "frobenius_norm": norms[slot],
            "base_norm": base_norm,
            "relative_change": norms[slot] / base_norm if base_norm else float("nan"),
            "budget_share": norms[slot] / total if total > 0 else float("nan"),
        })
    return rows


def first_singular_share(profiles) -> float:
    """sigma_1^2 / sum_i sigma_i^2 of a [T, n_slots] profile matrix -- one shared shape?"""
    X = np.asarray(profiles, dtype=np.float64)
    s = np.linalg.svd(X, compute_uv=False)
    energy = float((s**2).sum())
    return float(s[0] ** 2 / energy) if energy > 0 else float("nan")


def profile_shape(profiles, n_perm: int = 1000, seed: int = 1234) -> dict:
    """Is the allocation profile one shape with per-task scale, or task-dependent?

    Rows are normalised to sum to 1 first, so the question is about shape rather than about
    how much total adaptation each task received.
    """
    from . import nulls

    X = np.asarray(profiles, dtype=np.float64)
    totals = X.sum(axis=1, keepdims=True)
    normalised = np.divide(X, totals, out=np.zeros_like(X), where=totals != 0)
    out = nulls.profile_shuffle_null(normalised, first_singular_share, n_perm, seed)
    out["n_tasks"], out["n_slots"] = normalised.shape
    return out


# -- spectrum --------------------------------------------------------------


def spectrum(adapters: dict, scaling: float) -> list[dict]:
    """Per slot: the exact singular values of ΔW and the three effective-rank measures."""
    rows = []
    for slot in sorted(adapters, key=str):
        layer, module = slot
        delta = DeltaW.from_slot(adapters[slot], scaling)
        s = delta.singular_values()
        rows.append({"layer": layer, "module": module, "nominal_rank": delta.rank,
                     "sigma_max": float(s[0]), "sigma_min": float(s[-1]),
                     **delta.effective_ranks()})
    return rows


# -- agreement with a reference adapter ------------------------------------


def agreement(delta: DeltaW, reference: DeltaW, sigma_factor=None) -> dict:
    """The three strictness levels at once, for one slot.

    Reported together because they can disagree: identical subspaces with opposing singular
    value patterns give overlap r and cosine near zero, and two adapters far apart in weight
    space can act identically on real activations.
    """
    out = {
        "subspace_overlap": delta.subspace_overlap(reference),
        "max_principal_angle": float(delta.principal_angles(reference)[-1]),
        "frobenius_cosine": delta.cosine(reference),
        "norm_ratio": (delta.frobenius_norm() / reference.frobenius_norm()
                       if reference.frobenius_norm() > 0 else float("nan")),
    }
    if sigma_factor is not None:
        na, nb = delta.sigma_norm(sigma_factor), reference.sigma_norm(sigma_factor)
        out["sigma_cosine"] = (delta.sigma_inner(reference, sigma_factor) / (na * nb)
                               if na > 0 and nb > 0 else float("nan"))
        out["sigma_norm_ratio"] = na / nb if nb > 0 else float("nan")
    return out


def oracle_agreement(adapters: dict, oracle: dict, scaling: float, oracle_scaling: float,
                     sigma_factors: dict | None = None, n_null: int = 500,
                     seed: int = 1234) -> list[dict]:
    """Agreement per slot against a matched oracle, with the random-subspace null attached.

    Refuses a shape mismatch instead of comparing anyway: an oracle at a different rank or
    over a different module set is not a ceiling for this adapter, it is a different object,
    and the comparison would report the mismatch as a finding.
    """
    from . import nulls

    shared = sorted(set(adapters) & set(oracle), key=str)
    if not shared:
        raise ValueError("adapter and oracle share no slots -- mismatched target modules")
    null_cache: dict = {}
    rows = []
    for slot in shared:
        layer, module = slot
        delta = DeltaW.from_slot(adapters[slot], scaling)
        ref = DeltaW.from_slot(oracle[slot], oracle_scaling)
        if delta.shape != ref.shape or delta.rank != ref.rank:
            raise ValueError(
                f"oracle at {slot} is shape {ref.shape} rank {ref.rank} against the adapter's "
                f"{delta.shape} rank {delta.rank} -- an unmatched oracle confounds the comparison"
            )
        stats = agreement(delta, ref, (sigma_factors or {}).get(slot))
        key = (delta.shape[0], delta.rank)
        if key not in null_cache:
            null_cache[key] = nulls.subspace_overlap_null(*key, n_samples=n_null, seed=seed)
        null = null_cache[key]
        rows.append({"layer": layer, "module": module, **stats,
                     "overlap_null_mean": null["mean"], "overlap_null_q95": null["q95"],
                     "overlap_p": nulls.overlap_p_value(stats["subspace_overlap"], null)})
    return rows


# -- rescale or re-route ---------------------------------------------------


def base_left_basis(base_weight, k_max: int) -> np.ndarray:
    """Top-k_max left singular vectors of W_0 [d_out, d_in] -- computed once per slot."""
    U = np.linalg.svd(_dense(base_weight), full_matrices=False)[0]
    # A slice of U is a VIEW, so returning it would pin the whole [d_out, d_out] array. Over
    # 52 slots that retains ~1.7 GB instead of ~250 MB, on a box with 8 GB free.
    return np.ascontiguousarray(U[:, :k_max])


def projection_sweep(delta: DeltaW, basis: np.ndarray, ks) -> list[dict]:
    """||P_k ΔW||_F / ||ΔW||_F against the isotropic baseline k / d_out, for each k.

    An isotropic ΔW spreads its squared mass evenly over d_out directions, so a k-dimensional
    projection retains k/d_out of it. The gap between observed and that baseline is the
    signal; the raw ratio on its own says almost nothing, since it rises to 1 by construction.
    """
    total = delta.frobenius_norm()
    d_out = delta.shape[0]
    rows = []
    for k in ks:
        if k > basis.shape[1]:
            raise ValueError(f"asked for k={k} but the basis has {basis.shape[1]} columns")
        share = (delta.projected_norm(basis[:, :k]) / total) ** 2 if total > 0 else float("nan")
        rows.append({"k": int(k), "energy_share": float(share), "isotropic_baseline": k / d_out,
                     "excess": float(share - k / d_out)})
    return rows
