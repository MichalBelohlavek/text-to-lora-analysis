"""Null distributions. Every similarity claim in the levels protocol needs one.

The recurring failure is treating a similarity number as if zero were its null. It is not.
Two independent uniformly-random r-dimensional subspaces of R^d already overlap: each of the
r directions of one has expected squared projection r/d onto the other (isotropy spreads a
random unit vector's squared norm evenly over d directions, and the other subspace occupies
r of them), so

    E sum_i cos^2(theta_i) ~ r^2 / d

which is about 0.03 for r=8, d=2048 -- small, but it GROWS with r and SHRINKS with d, so the
same measured overlap means different things in q_proj (d_out 2048) and v_proj (d_out 1024).
Build the null separately per module rather than reusing one number.

Random subspaces come from QR of a Gaussian matrix, which is the correct Haar measure on the
Grassmannian -- orthonormalising anything else (rows of data, a random 0/1 matrix) samples
some other distribution and quietly biases the baseline.
"""

from __future__ import annotations

import numpy as np


def random_subspace(d: int, r: int, rng) -> np.ndarray:
    """One Haar-uniform r-dimensional subspace of R^d, as an orthonormal [d, r] basis."""
    if r > d:
        raise ValueError(f"cannot draw a {r}-dimensional subspace of R^{d}")
    return np.linalg.qr(rng.normal(size=(d, r)))[0]


def subspace_overlap_null(d: int, r: int, n_samples: int = 500, seed: int = 1234) -> dict:
    """Empirical distribution of sum_i cos^2(theta_i) between two independent subspaces.

    Returns the analytic expectation alongside the empirical one so a mismatch (wrong
    sampling, wrong dimension) is visible rather than silently shifting every claim.
    """
    rng = np.random.default_rng(seed)
    draws = np.empty(n_samples)
    for i in range(n_samples):
        a, b = random_subspace(d, r, rng), random_subspace(d, r, rng)
        draws[i] = float(np.sum((a.T @ b) ** 2))
    return {"mean": float(draws.mean()), "sd": float(draws.std()),
            "q95": float(np.quantile(draws, 0.95)), "max": float(draws.max()),
            "analytic_mean": r * r / d, "d": d, "r": r, "n_samples": n_samples,
            "draws": draws}


def overlap_p_value(observed: float, null: dict) -> float:
    """Fraction of null draws reaching `observed`, with the +1 correction."""
    draws = null["draws"]
    return float((1 + (draws >= observed).sum()) / (1 + draws.size))


def profile_shuffle_null(profiles, statistic, n_perm: int = 1000, seed: int = 1234) -> dict:
    """Null for "the allocation profile has the same shape across tasks".

    Shuffles entries WITHIN each row, which preserves every task's total budget and the
    multiset of values it spends, and destroys only where in the network it spends them.
    A statistic that survives that is about shape, not about scale or about the marginal
    distribution of slot magnitudes.
    """
    X = np.asarray(profiles, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"profiles must be [n_tasks, n_slots], got shape {X.shape}")
    observed = statistic(X)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = np.array([rng.permutation(row) for row in X])
        draws[i] = statistic(shuffled)
    return {"observed": float(observed), "null_mean": float(draws.mean()),
            "null_sd": float(draws.std()), "null_q95": float(np.quantile(draws, 0.95)),
            "null_max": float(draws.max()),
            "p": float((1 + (draws >= observed).sum()) / (1 + n_perm)), "n_perm": n_perm}
