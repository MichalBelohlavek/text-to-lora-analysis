"""Level 1: localization, spectrum, oracle agreement, and the rescale-or-re-route sweep.

Checked against constructions whose answer is known in advance -- an adapter placed entirely
in one layer, a spectrum built from chosen singular values, a subspace deliberately aligned
or deliberately random -- so a passing test means the statistic reports what it claims to.
"""

import numpy as np
import pytest

from t2l_analysis import level1, nulls
from t2l_analysis.deltaw import DeltaW


def slot_pair(rng, d_out=8, d_in=6, r=3, scale=1.0):
    return (rng.normal(size=(r, d_in)) * scale, rng.normal(size=(d_out, r)))


# -- localization ----------------------------------------------------------


def test_budget_share_finds_the_layer_that_holds_the_update():
    rng = np.random.default_rng(0)
    adapters = {(l, "q_proj"): slot_pair(rng, scale=10.0 if l == 2 else 0.01) for l in range(4)}
    rows = level1.localization(adapters, base_weights={}, scaling=5.66)
    shares = {r["layer"]: r["budget_share"] for r in rows}
    assert shares[2] > 0.9
    assert sum(shares.values()) == pytest.approx(1.0)


def test_relative_change_and_budget_share_can_point_in_opposite_directions():
    """A layer can take a small share of the budget and still be the most perturbed, which is
    why both are reported and why relative change is the one closer to what the model feels."""
    rng = np.random.default_rng(1)
    adapters = {(0, "q_proj"): slot_pair(rng, scale=1.0), (1, "q_proj"): slot_pair(rng, scale=4.0)}
    base = {(0, "q_proj"): np.eye(8, 6) * 0.01, (1, "q_proj"): np.eye(8, 6) * 100.0}
    rows = {r["layer"]: r for r in level1.localization(adapters, base, scaling=1.0)}
    assert rows[1]["budget_share"] > rows[0]["budget_share"]
    assert rows[1]["relative_change"] < rows[0]["relative_change"]


def test_a_slot_with_no_base_weight_keeps_its_budget_share():
    rng = np.random.default_rng(2)
    adapters = {(0, "q_proj"): slot_pair(rng), (1, "q_proj"): slot_pair(rng)}
    rows = level1.localization(adapters, {(0, "q_proj"): np.eye(8, 6)}, scaling=1.0)
    missing = next(r for r in rows if r["layer"] == 1)
    assert np.isnan(missing["relative_change"])
    assert sum(r["budget_share"] for r in rows) == pytest.approx(1.0)


# -- profile shape ---------------------------------------------------------


def test_one_shared_profile_with_per_task_scale_is_detected_and_beats_its_null():
    shape = np.array([0.5, 0.3, 0.15, 0.05])
    profiles = np.outer([1.0, 3.0, 7.0, 0.5, 2.0], shape)     # identical shape, varying scale
    out = level1.profile_shape(profiles, n_perm=200, seed=3)
    assert out["observed"] == pytest.approx(1.0)               # rank-1 after row normalisation
    assert out["p"] == pytest.approx(1 / 201)
    assert out["null_mean"] < out["observed"]


def test_a_task_dependent_profile_does_not_clear_its_own_shuffle_null():
    """The null preserves each task's total and its multiset of slot magnitudes, so a profile
    that is just a permutation per task has to look ordinary against it."""
    rng = np.random.default_rng(4)
    base = np.array([0.4, 0.3, 0.2, 0.1])
    profiles = np.array([rng.permutation(base) for _ in range(12)])
    out = level1.profile_shape(profiles, n_perm=300, seed=5)
    assert out["p"] > 0.05


def test_row_normalisation_makes_the_statistic_about_shape_not_magnitude():
    shape = np.array([0.6, 0.25, 0.1, 0.05])
    small = level1.profile_shape(np.outer([1.0, 1.0, 1.0], shape), n_perm=20)
    large = level1.profile_shape(np.outer([1.0, 100.0, 0.01], shape), n_perm=20)
    assert small["observed"] == pytest.approx(large["observed"])


# -- spectrum --------------------------------------------------------------


def test_spectrum_recovers_singular_values_that_were_put_in_by_construction():
    U = np.linalg.qr(np.random.default_rng(6).normal(size=(9, 3)))[0]
    V = np.linalg.qr(np.random.default_rng(7).normal(size=(6, 3)))[0]
    wanted = np.array([5.0, 2.0, 1.0])
    adapters = {(0, "q_proj"): (np.diag(wanted) @ V.T, U)}
    row = level1.spectrum(adapters, scaling=1.0)[0]
    assert row["sigma_max"] == pytest.approx(5.0)
    assert row["sigma_min"] == pytest.approx(1.0)
    assert row["nominal_rank"] == 3


def test_an_effectively_rank_one_adapter_is_reported_as_such_despite_nominal_rank_eight():
    """The counting argument runs on effective rank: nominal rank 8 with effective rank 1
    means every task is competing for one direction per layer."""
    rng = np.random.default_rng(8)
    U = np.linalg.qr(rng.normal(size=(9, 8)))[0]
    V = np.linalg.qr(rng.normal(size=(10, 8)))[0]
    spectrum = np.array([10.0] + [1e-6] * 7)
    adapters = {(0, "q_proj"): (np.diag(spectrum) @ V.T, U)}
    row = level1.spectrum(adapters, scaling=1.0)[0]
    assert row["nominal_rank"] == 8
    assert row["stable_rank"] == pytest.approx(1.0, abs=1e-6)
    assert row["entropy_rank"] < 1.01


# -- agreement -------------------------------------------------------------


def test_an_adapter_agrees_perfectly_with_itself_at_every_strictness_level():
    rng = np.random.default_rng(9)
    d = DeltaW(*slot_pair(rng), 5.66)
    X = rng.normal(size=(20, 6))
    out = level1.agreement(d, d, sigma_factor=X)
    assert out["subspace_overlap"] == pytest.approx(d.rank)
    assert out["frobenius_cosine"] == pytest.approx(1.0)
    assert out["sigma_cosine"] == pytest.approx(1.0)
    assert out["max_principal_angle"] == pytest.approx(0.0, abs=1e-6)


def test_identical_subspaces_can_still_have_near_zero_cosine():
    """Why all three levels are reported: overlap ignores magnitude, cosine
    measures whether they push the same way, and they come apart."""
    U = np.linalg.qr(np.random.default_rng(10).normal(size=(9, 2)))[0]
    V = np.linalg.qr(np.random.default_rng(11).normal(size=(6, 2)))[0]
    a = DeltaW(np.diag([3.0, 0.0]) @ V.T, U)
    b = DeltaW(np.diag([0.0, 3.0]) @ V.T, U)
    out = level1.agreement(a, b)
    assert out["subspace_overlap"] > 1.9        # same column space
    assert abs(out["frobenius_cosine"]) < 1e-9  # orthogonal as matrices


def test_a_mismatched_oracle_is_refused_rather_than_compared():
    """Rank, target modules and scaling must match or the comparison reports the mismatch --
    which is exactly why the public Lots-of-LoRAs adapters cannot serve as oracles."""
    rng = np.random.default_rng(12)
    adapters = {(0, "q_proj"): slot_pair(rng, r=3)}
    with pytest.raises(ValueError, match="unmatched oracle"):
        level1.oracle_agreement(adapters, {(0, "q_proj"): slot_pair(rng, r=5)}, 5.66, 2.0)
    with pytest.raises(ValueError, match="share no slots"):
        level1.oracle_agreement(adapters, {(0, "k_proj"): slot_pair(rng, r=3)}, 5.66, 2.0)


def test_oracle_agreement_attaches_the_random_subspace_null_to_every_row():
    rng = np.random.default_rng(13)
    adapters = {(l, "q_proj"): slot_pair(rng, d_out=64, r=4) for l in range(2)}
    oracle = {(l, "q_proj"): slot_pair(rng, d_out=64, r=4) for l in range(2)}
    rows = level1.oracle_agreement(adapters, oracle, 5.66, 5.66, n_null=100, seed=1)
    assert len(rows) == 2
    for row in rows:
        assert row["overlap_null_mean"] == pytest.approx(4 * 4 / 64, rel=0.5)
        assert 0.0 < row["overlap_p"] <= 1.0


# -- nulls -----------------------------------------------------------------


def test_the_random_subspace_null_matches_its_analytic_expectation():
    """Two independent 8-dimensional subspaces of R^2048 already overlap by ~r^2/d = 0.031.
    Calling anything above zero "overlap" without this baseline is not a claim."""
    out = nulls.subspace_overlap_null(d=256, r=8, n_samples=300, seed=2)
    assert out["analytic_mean"] == pytest.approx(64 / 256)
    assert out["mean"] == pytest.approx(out["analytic_mean"], rel=0.15)


def test_the_null_must_be_built_per_module_because_it_moves_with_d():
    wide = nulls.subspace_overlap_null(d=512, r=8, n_samples=200, seed=3)
    narrow = nulls.subspace_overlap_null(d=128, r=8, n_samples=200, seed=3)
    assert narrow["mean"] > 3 * wide["mean"]     # q_proj and v_proj do NOT share a baseline


def test_random_subspaces_are_orthonormal_and_differ_between_draws():
    rng = np.random.default_rng(14)
    a, b = nulls.random_subspace(32, 4, rng), nulls.random_subspace(32, 4, rng)
    assert np.allclose(a.T @ a, np.eye(4), atol=1e-12)
    assert not np.allclose(a, b)
    with pytest.raises(ValueError, match="cannot draw"):
        nulls.random_subspace(3, 5, rng)


# -- rescale or re-route ---------------------------------------------------


def test_an_update_inside_the_base_weights_top_directions_shows_a_large_excess():
    rng = np.random.default_rng(15)
    d_out, d_in, r = 40, 12, 3
    U = np.linalg.qr(rng.normal(size=(d_out, d_out)))[0]
    Vt = np.linalg.qr(rng.normal(size=(d_in, d_in)))[0].T
    W = U[:, :d_in] @ np.diag(np.linspace(10, 0.1, d_in)) @ Vt
    basis = level1.base_left_basis(W, k_max=10)

    aligned = DeltaW(rng.normal(size=(r, d_in)), basis[:, :r])          # lives in the top 3
    rows = {row["k"]: row for row in level1.projection_sweep(aligned, basis, [3, 5, 10])}
    assert rows[3]["energy_share"] == pytest.approx(1.0)
    assert rows[3]["excess"] > 0.9


def test_an_isotropic_update_sits_on_the_baseline_rather_than_above_it():
    rng = np.random.default_rng(16)
    d_out, d_in, r = 200, 20, 4
    W = rng.normal(size=(d_out, d_in))
    basis = level1.base_left_basis(W, k_max=20)
    excesses = []
    for _ in range(12):
        delta = DeltaW(rng.normal(size=(r, d_in)), rng.normal(size=(d_out, r)))
        excesses.append(level1.projection_sweep(delta, basis, [20])[0]["excess"])
    assert abs(float(np.mean(excesses))) < 0.1


def test_the_returned_basis_owns_its_memory_rather_than_pinning_the_full_svd():
    """A slice of U is a view; keeping one per slot would retain every full [d_out, d_out]
    factor and multiply the pass's memory by d_out/k_max."""
    rng = np.random.default_rng(19)
    basis = level1.base_left_basis(rng.normal(size=(64, 20)), k_max=4)
    assert basis.shape == (64, 4)
    assert basis.base is None


def test_the_sweep_refuses_a_k_the_basis_cannot_supply():
    rng = np.random.default_rng(17)
    delta = DeltaW(*slot_pair(rng))
    with pytest.raises(ValueError, match="basis has 2 columns"):
        level1.projection_sweep(delta, np.linalg.qr(rng.normal(size=(8, 2)))[0], [4])


def test_projected_norm_recovers_the_full_norm_on_a_complete_basis():
    rng = np.random.default_rng(18)
    delta = DeltaW(*slot_pair(rng, d_out=8), 5.66)
    full = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    assert delta.projected_norm(full) == pytest.approx(delta.frobenius_norm())


# -- assertions that pin values rather than directions ---------------------


def _known_angle_pair(d_out=6, d_in=5, angle=np.pi / 3):
    """Two adapters whose column spaces meet at principal angles 0 and `angle` exactly."""
    Qa = np.eye(d_out)[:, :2]
    Qb = np.column_stack([np.eye(d_out)[:, 0],
                          np.cos(angle) * np.eye(d_out)[:, 1] + np.sin(angle) * np.eye(d_out)[:, 2]])
    rng = np.random.default_rng(0)
    return (DeltaW(rng.normal(size=(2, d_in)), Qa),
            DeltaW(rng.normal(size=(2, d_in)), Qb))


def test_agreement_measures_the_reference_and_not_the_adapter_against_itself():
    """A self-comparison passes for any symmetric normalised function, so it cannot tell
    whether the oracle argument is used at all -- the whole oracle comparison could be a
    no-op and every existing assertion would still hold."""
    a, b = _known_angle_pair()
    out = level1.agreement(a, b)
    assert out["subspace_overlap"] == pytest.approx(1.25)        # cos^2(0) + cos^2(60deg)
    assert out["max_principal_angle"] == pytest.approx(np.pi / 3)
    assert out["subspace_overlap"] != pytest.approx(a.subspace_overlap(a))


def test_subspace_overlap_is_the_sum_of_squared_cosines_not_of_absolute_ones():
    a, b = _known_angle_pair()
    assert a.subspace_overlap(b) == pytest.approx(
        float(np.sum(np.cos(a.principal_angles(b)) ** 2)))
    assert a.subspace_overlap(b) != pytest.approx(1.5)            # sum |cos| would give this


def test_localization_and_spectrum_carry_the_scaling_they_are_given():
    """The silent factor of 2.83 the module docstring warns about is only guarded inside
    DeltaW; these two pass it through and nothing pinned that it arrives."""
    rng = np.random.default_rng(31)
    adapters = {(0, "q_proj"): slot_pair(rng)}
    base = {(0, "q_proj"): np.eye(8, 6)}
    plain = level1.localization(adapters, base, scaling=1.0)[0]
    scaled = level1.localization(adapters, base, scaling=5.66)[0]
    assert scaled["relative_change"] == pytest.approx(5.66 * plain["relative_change"])
    assert scaled["frobenius_norm"] == pytest.approx(5.66 * plain["frobenius_norm"])

    U = np.linalg.qr(rng.normal(size=(9, 3)))[0]
    V = np.linalg.qr(rng.normal(size=(6, 3)))[0]
    spec = level1.spectrum({(0, "q_proj"): (np.diag([5.0, 2, 1]) @ V.T, U)}, scaling=5.66)[0]
    assert spec["sigma_max"] == pytest.approx(5.0 * 5.66)


def test_oracle_agreement_uses_each_side_s_own_scaling():
    rng = np.random.default_rng(32)
    pair = slot_pair(rng, d_out=32, r=4)
    same = {(0, "q_proj"): pair}
    rows = level1.oracle_agreement(same, same, scaling=5.66, oracle_scaling=2.0, n_null=50)
    assert rows[0]["norm_ratio"] == pytest.approx(5.66 / 2.0)


def test_base_left_basis_recovers_the_directions_of_the_weight_it_was_given():
    """Building the 'aligned' adapter out of base_left_basis' own return value made the
    projection test pass for any orthonormal basis, including one ignoring W_0 entirely."""
    rng = np.random.default_rng(33)
    d_out, d_in = 40, 12
    U = np.linalg.qr(rng.normal(size=(d_out, d_out)))[0]
    Vt = np.linalg.qr(rng.normal(size=(d_in, d_in)))[0].T
    W = U[:, :d_in] @ np.diag(np.linspace(10, 0.1, d_in)) @ Vt

    basis = level1.base_left_basis(W, k_max=3)
    assert np.allclose(np.abs(basis.T @ U[:, :3]), np.eye(3), atol=1e-8)

    aligned = DeltaW(rng.normal(size=(3, d_in)), U[:, :3])        # from the TEST's own U
    assert level1.projection_sweep(aligned, basis, [3])[0]["energy_share"] == pytest.approx(1.0)


def test_profile_shape_separates_a_task_dependent_profile_from_a_shared_one():
    """Every earlier fixture was exactly rank 1, where any monotone concentration statistic
    reports 1.0 and the row normalisation the test is named for can simply be deleted."""
    X = np.array([[50.0, 50, 1, 1], [1, 1, 50, 50], [1, 50, 1, 50]]) * np.array([[1], [100], [0.01]])
    out = level1.profile_shape(X, n_perm=50, seed=1)
    assert out["observed"] == pytest.approx(0.5852, rel=1e-3)
    assert out["observed"] != pytest.approx(level1.first_singular_share(X), rel=1e-3)


def test_the_random_subspace_null_actually_varies_between_draws():
    out = nulls.subspace_overlap_null(d=64, r=4, n_samples=200, seed=1)
    assert len(np.unique(out["draws"])) > 100
    assert out["sd"] > 0
    assert out["q95"] > out["mean"]
    assert (out["draws"] <= out["q95"]).mean() == pytest.approx(0.95, abs=0.03)


def test_the_overlap_p_value_points_the_right_way():
    null = nulls.subspace_overlap_null(d=64, r=4, n_samples=200, seed=2)
    assert nulls.overlap_p_value(3.9, null) < 0.01        # near-total overlap is extreme
    assert nulls.overlap_p_value(0.01, null) > 0.9        # near-zero overlap is ordinary
