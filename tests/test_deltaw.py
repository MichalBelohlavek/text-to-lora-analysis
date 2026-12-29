"""Gauge-safe ΔW primitives, checked against materialised ground truth on small matrices.

Every formula in deltaw.py is an O(d r^2) shortcut for something defined on the full
d_out x d_in matrix. These tests build that matrix explicitly at toy sizes and demand exact
agreement -- the shortcuts are only worth having if they are not approximations.
"""

import numpy as np
import pytest

from t2l_analysis.deltaw import DeltaW, gram, pooled_gram, stack_slot


def make(rng, d_out=7, d_in=5, r=3, scaling=1.0):
    return DeltaW(rng.normal(size=(r, d_in)), rng.normal(size=(d_out, r)), scaling)


def dense(delta: DeltaW) -> np.ndarray:
    A, B = delta.to_factors()
    return delta.scaling * (B @ A)


def test_frobenius_inner_matches_the_materialised_matrices():
    rng = np.random.default_rng(0)
    x, y = make(rng, scaling=5.66), make(rng, scaling=5.66)
    assert x.frobenius_inner(y) == pytest.approx(float((dense(x) * dense(y)).sum()))
    assert x.frobenius_norm() == pytest.approx(np.linalg.norm(dense(x)))


def test_statistics_are_invariant_under_the_gauge_the_factors_are_free_in():
    """B -> BM, A -> M^-1 A is the same linear map. Anything that moves is measuring the
    hypernetwork's arbitrary coordinate choice, not the adapter."""
    rng = np.random.default_rng(1)
    x, y = make(rng), make(rng)
    M = rng.normal(size=(x.rank, x.rank))
    A, B = x.to_factors()
    regauged = DeltaW(np.linalg.inv(M) @ A, B @ M, x.scaling)

    assert np.allclose(dense(regauged), dense(x))
    assert regauged.frobenius_norm() == pytest.approx(x.frobenius_norm())
    assert regauged.frobenius_inner(y) == pytest.approx(x.frobenius_inner(y))
    assert np.allclose(regauged.singular_values(), x.singular_values())
    assert np.allclose(regauged.principal_angles(y), x.principal_angles(y), atol=1e-10)


def test_singular_values_are_exact_not_approximate():
    rng = np.random.default_rng(2)
    x = make(rng, d_out=9, d_in=11, r=4, scaling=2.5)
    assert np.allclose(x.singular_values(), np.linalg.svd(dense(x), compute_uv=False)[:4])


def test_scaling_enters_every_norm_quadratically():
    """rsLoRA puts the scale at alpha/r * sqrt(r) ~ 5.66 rather than alpha/r = 2. A silent
    factor of 2.83 in every norm does not look wrong -- it looks like a plausible result."""
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(3, 5)), rng.normal(size=(7, 3))
    plain, scaled = DeltaW(A, B, 1.0), DeltaW(A, B, 5.66)
    assert scaled.frobenius_norm() == pytest.approx(5.66 * plain.frobenius_norm())
    assert scaled.cosine(plain) == pytest.approx(1.0)


def test_column_basis_spans_the_same_subspace_as_B():
    rng = np.random.default_rng(4)
    x = make(rng)
    Q = x.column_basis()
    _, B = x.to_factors()
    assert np.allclose(Q.T @ Q, np.eye(x.rank), atol=1e-12)
    assert np.allclose(Q @ (Q.T @ B), B)                     # B already lies in span(Q)


def test_principal_angles_are_zero_against_itself_and_ascending():
    rng = np.random.default_rng(5)
    x, y = make(rng, r=3), make(rng, r=3)
    assert np.allclose(x.principal_angles(x), 0.0, atol=1e-7)
    angles = x.principal_angles(y)
    assert np.all(np.diff(angles) >= -1e-12)


def test_sigma_inner_is_the_expected_squared_output_perturbation():
    """<ΔW1, ΔW2>_Sigma = tr(ΔW1 Sigma ΔW2^T) with Sigma = X^T X / n -- the geometry the
    loss actually sees, and the reason weight distance overstates disagreement."""
    rng = np.random.default_rng(6)
    x, y = make(rng, scaling=1.7), make(rng, scaling=1.7)
    X = rng.normal(size=(13, 5))
    sigma = X.T @ X / X.shape[0]
    assert x.sigma_inner(y, X) == pytest.approx(float(np.trace(dense(x) @ sigma @ dense(y).T)))
    assert x.sigma_norm(X) ** 2 == pytest.approx(float(np.trace(dense(x) @ sigma @ dense(x).T)))


def test_sigma_norm_equals_the_mean_squared_activation_delta():
    """The derivation that justifies the whole metric: E_x ||ΔW x||^2 = ||ΔW||_Sigma^2."""
    rng = np.random.default_rng(7)
    x = make(rng)
    X = rng.normal(size=(50, 5))
    per_example = np.linalg.norm(X @ dense(x).T, axis=1) ** 2
    assert x.sigma_norm(X) ** 2 == pytest.approx(float(per_example.mean()))


def test_addition_is_exact_and_grows_the_rank():
    """The mean of N rank-8 adapters is rank <= 8N, so it is not a legal LoRA -- it must be
    applied as a factored or dense delta rather than loaded through peft at r=8."""
    rng = np.random.default_rng(8)
    x, y = make(rng, scaling=2.0), make(rng, scaling=3.0)
    total = x + y
    assert total.rank == x.rank + y.rank
    assert np.allclose(dense(total), dense(x) + dense(y))
    assert np.allclose(dense(x - y), dense(x) - dense(y))


def test_mean_matches_the_materialised_average():
    rng = np.random.default_rng(9)
    parts = [make(rng, scaling=5.66) for _ in range(5)]
    m = DeltaW.mean(parts)
    assert np.allclose(dense(m), np.mean([dense(p) for p in parts], axis=0))
    assert m.rank == sum(p.rank for p in parts)


def test_effective_ranks_agree_on_a_clean_spectrum_and_split_on_a_spiked_one():
    d_out, d_in, r = 8, 8, 4
    U = np.linalg.qr(np.random.default_rng(10).normal(size=(d_out, r)))[0]
    V = np.linalg.qr(np.random.default_rng(11).normal(size=(d_in, r)))[0]

    flat = DeltaW(V.T, U)                                     # all singular values 1
    ranks = flat.effective_ranks()
    assert all(v == pytest.approx(r, rel=1e-6) for v in ranks.values())

    spiked = DeltaW(np.diag([10.0, 1, 1, 1]) @ V.T, U)
    s = spiked.effective_ranks()
    assert s["stable_rank"] < 1.1 < s["entropy_rank"]         # one direction plus a flat tail


def test_a_rank_one_adapter_has_effective_rank_one():
    x = DeltaW(np.ones((1, 4)), np.ones((6, 1)))
    assert x.stable_rank() == pytest.approx(1.0)
    assert x.entropy_rank() == pytest.approx(1.0)
    assert x.participation_ratio() == pytest.approx(1.0)


def test_a_zero_adapter_has_no_direction_rather_than_an_unrelated_one():
    rng = np.random.default_rng(12)
    zero = DeltaW(np.zeros((3, 5)), np.zeros((7, 3)))
    assert zero.frobenius_norm() == 0.0
    assert np.isnan(zero.cosine(make(rng)))


def test_mismatched_ranks_and_shapes_are_refused():
    with pytest.raises(ValueError, match="rank mismatch"):
        DeltaW(np.zeros((3, 5)), np.zeros((7, 4)))
    rng = np.random.default_rng(13)
    with pytest.raises(ValueError, match="shape mismatch"):
        make(rng, d_out=7).frobenius_inner(make(rng, d_out=8))


def test_truncation_is_the_best_rank_k_approximation_and_reports_what_it_drops():
    rng = np.random.default_rng(21)
    parts = [make(rng, d_out=9, d_in=11, r=3, scaling=5.66) for _ in range(4)]
    m = DeltaW.mean(parts)                                    # rank 12, not a legal LoRA
    approx, energy = m.truncate(3)

    assert approx.rank == 3
    full = np.linalg.svd(dense(m), compute_uv=False)
    assert energy == pytest.approx(float((full[:3] ** 2).sum() / (full**2).sum()))
    best = np.linalg.norm(full[3:])                           # Eckart-Young error
    assert np.linalg.norm(dense(m) - dense(approx)) == pytest.approx(best)


def test_truncating_at_or_above_the_true_rank_is_lossless():
    rng = np.random.default_rng(22)
    x = make(rng, r=3)
    approx, energy = x.truncate(9)
    assert energy == pytest.approx(1.0)
    assert np.allclose(dense(approx), dense(x))


# -- batched Gram ----------------------------------------------------------


def test_gram_reproduces_every_pairwise_inner_product():
    rng = np.random.default_rng(14)
    deltas = [make(rng, scaling=5.66) for _ in range(6)]
    G = gram(deltas)
    expected = np.array([[a.frobenius_inner(b) for b in deltas] for a in deltas])
    assert np.allclose(G, expected)
    assert np.allclose(G, G.T)


def test_gram_handles_blocks_of_different_rank():
    """Sums of adapters have larger rank, so the block reduction cannot assume a uniform r."""
    rng = np.random.default_rng(15)
    a, b = make(rng), make(rng)
    deltas = [a, a + b, b]
    G = gram(deltas)
    assert np.allclose(G, np.array([[x.frobenius_inner(y) for y in deltas] for x in deltas]))


def test_gram_takes_the_sigma_metric_too():
    rng = np.random.default_rng(16)
    deltas = [make(rng) for _ in range(4)]
    X = rng.normal(size=(20, 5))
    G = gram(deltas, sigma_factor=X)
    expected = np.array([[a.sigma_inner(b, X) for b in deltas] for a in deltas])
    assert np.allclose(G, expected)


def test_gram_refuses_to_mix_slots_of_different_shape():
    rng = np.random.default_rng(17)
    with pytest.raises(ValueError, match="one slot at a time"):
        gram([make(rng, d_out=7), make(rng, d_out=9)])


def test_stack_slot_builds_one_deltaw_per_adapter():
    rng = np.random.default_rng(18)
    A_stack, B_stack = rng.normal(size=(4, 3, 5)), rng.normal(size=(4, 7, 3))
    deltas = stack_slot(A_stack, B_stack, scaling=5.66)
    assert len(deltas) == 4
    assert deltas[0].shape == (7, 5) and deltas[0].scaling == 5.66


def test_pooled_gram_is_the_sum_over_slots_not_the_mean():
    """Slots stack block-diagonally in weight space, so Frobenius inner products add.
    Averaging would silently reweight every slot by how many slots exist."""
    rng = np.random.default_rng(19)
    q = [make(rng, d_out=8, d_in=6) for _ in range(3)]
    v = [make(rng, d_out=4, d_in=6) for _ in range(3)]
    pooled = pooled_gram([gram(q), gram(v)])
    expected = np.array([[qa.frobenius_inner(qb) + va.frobenius_inner(vb)
                          for qb, vb in zip(q, v)] for qa, va in zip(q, v)])
    assert np.allclose(pooled, expected)
    assert not np.allclose(pooled, expected / 2)


def test_pooled_gram_refuses_slots_that_disagree_on_how_many_adapters():
    rng = np.random.default_rng(20)
    with pytest.raises(ValueError, match="disagree on N"):
        pooled_gram([gram([make(rng) for _ in range(3)]), gram([make(rng) for _ in range(4)])])


def test_the_column_basis_is_gauge_invariant_even_when_B_loses_rank():
    """Reduced QR always returns r columns, and the surplus ones for a rank-deficient B are
    arbitrary Householder directions that MOVE under the gauge while ΔW stays identical --
    so subspace overlap swung by more than its own mean across gauges of one adapter."""
    rng = np.random.default_rng(4242)
    A = rng.normal(size=(4, 32))
    B = rng.normal(size=(64, 4))
    B[:, 3] = B[:, 0] + 2 * B[:, 1]                       # rank 3 of a nominal 4
    ref = DeltaW(rng.normal(size=(4, 32)), rng.normal(size=(64, 4)))
    base = DeltaW(A, B)
    assert base.numerical_rank() == 3
    assert base.column_basis().shape == (64, 3)

    overlaps = []
    for _ in range(10):
        M = rng.normal(size=(4, 4))
        regauged = DeltaW(np.linalg.inv(M) @ A, B @ M)
        assert np.allclose(dense(regauged), dense(base), atol=1e-8)
        overlaps.append(regauged.subspace_overlap(ref))
    assert max(overlaps) - min(overlaps) < 1e-6, f"gauge-dependent overlap: {overlaps}"


def test_truncate_returns_contiguous_factors_so_safetensors_cannot_transpose_them():
    """safetensors writes the raw buffer against the declared shape, so a transposed view is
    stored as its own transpose -- silently, with no error."""
    rng = np.random.default_rng(77)
    m = DeltaW.mean([make(rng, d_out=9, d_in=11, r=3) for _ in range(4)])
    A, B = m.truncate(3)[0].to_factors()
    assert A.flags.c_contiguous and B.flags.c_contiguous


def test_a_deltaw_does_not_alias_the_array_it_was_built_from():
    """Otherwise a later in-place edit rewrites an already-constructed adapter, and every
    DeltaW from stack_slot pins the whole [N, r, d] stack through its base."""
    X = np.ones((3, 5))
    d = DeltaW(X, np.ones((7, 3)))
    before = d.frobenius_norm()
    X *= 1000.0
    assert d.frobenius_norm() == pytest.approx(before)
    assert d.to_factors()[0].base is None


def test_a_float64_tensor_is_not_rounded_to_fp32_on_the_way_in():
    import torch

    x = torch.from_numpy(np.random.default_rng(5).standard_normal((6, 7)))
    assert np.array_equal(DeltaW(x, np.ones((4, 6))).to_factors()[0], x.numpy())


def test_gram_refuses_a_rank_zero_block_rather_than_misattributing_it():
    """reduceat with two equal offsets returns the row at that offset, not an empty sum, so a
    rank-0 block would silently inherit its neighbour's inner products."""
    rng = np.random.default_rng(6)
    zero = DeltaW(np.zeros((0, 5)), np.zeros((7, 0)))
    with pytest.raises(ValueError, match="rank-0 block"):
        gram([make(rng), zero, make(rng)])


def test_the_effective_rank_measures_are_pinned_to_their_definitions():
    """Flat and rank-1 spectra give the same answer under several wrong definitions, so the
    only fixtures that separate them are spiked ones with hand-computed values."""
    U = np.linalg.qr(np.random.default_rng(30).normal(size=(6, 4)))[0]
    V = np.linalg.qr(np.random.default_rng(31).normal(size=(5, 4)))[0]
    x = DeltaW(np.diag([10.0, 1, 1, 1]) @ V.T, U)
    s = np.array([10.0, 1, 1, 1])
    p = s / s.sum()
    assert x.entropy_rank() == pytest.approx(float(np.exp(-(p * np.log(p)).sum())), rel=1e-6)
    assert x.entropy_rank() == pytest.approx(2.211, rel=1e-3)
    assert x.participation_ratio() == pytest.approx(float((s**2).sum() ** 2 / (s**4).sum()),
                                                    rel=1e-6)
    assert x.participation_ratio() == pytest.approx(1.0606, rel=1e-3)


# ---- projection, components, subspace distance, metric view ----


def test_project_returns_the_projected_edit_as_a_deltaw():
    rng = np.random.default_rng(20)
    x = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 2.0)
    Q = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    dense = 2.0 * (x.to_factors()[1] @ x.to_factors()[0])
    assert x.project(Q).frobenius_norm() == pytest.approx(
        float(np.linalg.norm(Q @ Q.T @ dense)))
    assert x.project(Q).frobenius_norm() == pytest.approx(x.projected_norm(Q))


def test_projecting_onto_an_adapters_own_column_space_is_the_identity():
    rng = np.random.default_rng(21)
    x = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 1.4)
    assert x.project(x.column_basis()).frobenius_norm() == pytest.approx(x.frobenius_norm())


def test_project_refuses_a_basis_on_the_wrong_side():
    rng = np.random.default_rng(22)
    x = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 1.0)
    with pytest.raises(ValueError):
        x.project(np.eye(7))


def test_components_reconstruct_the_adapter_and_carry_its_singular_values():
    rng = np.random.default_rng(23)
    x = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 2.5)
    comps = x.components()
    assert len(comps) == 3
    total = comps[0]
    for c in comps[1:]:
        total = total + c
    assert total.frobenius_norm() == pytest.approx(x.frobenius_norm())
    assert (total - x).frobenius_norm() < 1e-9 * x.frobenius_norm()
    assert np.allclose(sorted(c.frobenius_norm() for c in comps),
                       sorted(x.singular_values()))


def test_components_are_mutually_orthogonal():
    rng = np.random.default_rng(24)
    comps = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 1.0).components()
    for i, a in enumerate(comps):
        for j, b in enumerate(comps):
            if i != j:
                assert abs(a.frobenius_inner(b)) < 1e-10 * a.frobenius_norm() * b.frobenius_norm()


def test_grassmann_distance_is_the_root_sum_of_squared_principal_angles():
    rng = np.random.default_rng(25)
    a = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(9, 3)), 1.0)
    b = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(9, 3)), 1.0)
    assert a.grassmann_distance(b) == pytest.approx(
        float(np.sqrt((a.principal_angles(b) ** 2).sum())))
    assert a.grassmann_distance(a) == pytest.approx(0.0, abs=1e-7)


def test_grassmann_distance_ignores_magnitude():
    """It is a statement about where an adapter acts, so scaling must not move it."""
    rng = np.random.default_rng(26)
    a = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(9, 3)), 1.0)
    b = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(9, 3)), 1.0)
    assert a.grassmann_distance(b) == pytest.approx((a * 1000.0).grassmann_distance(b * 0.001))


def test_in_metric_turns_sigma_inner_products_into_frobenius_ones():
    rng = np.random.default_rng(27)
    X = rng.normal(size=(40, 7))
    a = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 2.0)
    b = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 1.5)
    assert a.in_metric(X).frobenius_inner(b.in_metric(X)) == pytest.approx(a.sigma_inner(b, X))
    assert a.in_metric(X).frobenius_norm() == pytest.approx(a.sigma_norm(X))
    assert np.allclose(gram([a, b], X), gram([a.in_metric(X), b.in_metric(X)]))


def test_in_metric_leaves_the_column_space_alone():
    """Only A moves, so the view changes how far apart two edits are and never where they act."""
    rng = np.random.default_rng(28)
    X = rng.normal(size=(40, 7))
    a = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 2.0)
    assert np.allclose(a.column_basis(), a.in_metric(X).column_basis())


def test_in_metric_refuses_a_factor_of_the_wrong_width():
    rng = np.random.default_rng(29)
    a = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(5, 3)), 1.0)
    with pytest.raises(ValueError):
        a.in_metric(rng.normal(size=(40, 6)))


def test_spectrum_helpers_agree_with_the_deltaw_methods():
    from t2l_analysis.deltaw import effective_ranks_of

    rng = np.random.default_rng(30)
    x = DeltaW(rng.normal(size=(4, 7)), rng.normal(size=(9, 4)), 1.0)
    assert effective_ranks_of(x.singular_values()) == pytest.approx(x.effective_ranks())


def test_reject_is_the_orthogonal_complement_of_project():
    rng = np.random.default_rng(31)
    x = DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(9, 3)), 1.6)
    Q = np.linalg.qr(rng.normal(size=(9, 2)))[0]
    dense = 1.6 * (x.to_factors()[1] @ x.to_factors()[0])
    A, B = x.reject(Q).to_factors()
    assert np.allclose(B @ A, (np.eye(9) - Q @ Q.T) @ dense)
    total = x.project(Q).frobenius_norm() ** 2 + x.reject(Q).frobenius_norm() ** 2
    assert total == pytest.approx(x.frobenius_norm() ** 2)


def test_reject_keeps_the_rank_honest_where_subtraction_does_not():
    """`self - self.project(Q)` is the right map with the wrong factorisation: its A loses row
    rank, so column_basis over-reports the column space by the width of Q."""
    rng = np.random.default_rng(32)
    x = DeltaW(rng.normal(size=(4, 7)), rng.normal(size=(12, 4)), 1.0)
    Q = np.linalg.qr(rng.normal(size=(12, 4)))[0]
    assert x.reject(Q).column_basis().shape[1] == 4
    assert (x - x.project(Q)).column_basis().shape[1] == 8      # the trap this method avoids
    a, b = x.reject(Q).to_factors()
    c, d = (x - x.project(Q)).to_factors()
    assert np.allclose(b @ a, d @ c)                            # same map, different factors


def test_a_rejected_adapter_is_orthogonal_to_the_rejected_subspace():
    rng = np.random.default_rng(33)
    ds = [DeltaW(rng.normal(size=(3, 7)), rng.normal(size=(20, 3)), 1.2) for _ in range(5)]
    mean_r, _ = DeltaW.mean(ds).truncate(3)
    Q = mean_r.column_basis()
    for d in ds:
        assert float(np.sum((d.reject(Q).column_basis().T @ Q) ** 2)) == pytest.approx(0.0,
                                                                                       abs=1e-18)


def test_mean_removal_leaves_the_shared_directions_but_rejection_does_not():
    """The reason the residual view exists: col(dW - mean) generically CONTAINS col(mean), so
    r of the 2r principal angles between two mean-removed adapters are zero for every pair."""
    rng = np.random.default_rng(34)
    r = 3
    ds = [DeltaW(rng.normal(size=(r, 9)), rng.normal(size=(30, r)), 1.0) for _ in range(6)]
    mean_r, _ = DeltaW.mean(ds).truncate(r)
    Q = mean_r.column_basis()
    centered = [d - mean_r for d in ds]
    assert float(np.sum((centered[0].column_basis().T @ Q) ** 2)) == pytest.approx(r, abs=1e-8)
    assert centered[0].subspace_overlap(centered[1]) > r        # the free, structural floor
    assert ds[0].reject(Q).subspace_overlap(ds[1].reject(Q)) < r


def test_the_grassmannian_cannot_tell_mean_removal_from_mean_rejection():
    """A theorem worth pinning, because it decides which control is informative where.

    col(dW - mean) = col(reject) + col(mean), and the r shared directions appear as r ZERO
    principal angles. A sum of SQUARED angles is unmoved by them, so the Grassmannian distance
    is identical for the two views. A sum of cos^2 gains exactly r. Pearson ignores an additive
    constant, so a Mantel on either overlap gives the same r as well -- which means the
    residual view earns its place elsewhere, where the shared energy
    varies pair by pair, and NOT through the direction distance.
    """
    rng = np.random.default_rng(41)
    r = 4
    ds = [DeltaW(rng.normal(size=(r, 30)), rng.normal(size=(50, r)), 1.1) for _ in range(5)]
    mean_r, _ = DeltaW.mean(ds).truncate(r)
    Q = mean_r.column_basis()
    for i, j in [(0, 2), (1, 4), (3, 0)]:
        centered = (ds[i] - mean_r).principal_angles(ds[j] - mean_r)
        residual = ds[i].reject(Q).principal_angles(ds[j].reject(Q))
        assert np.allclose(np.sort(centered)[:r], 0.0, atol=1e-7)
        assert (centered**2).sum() == pytest.approx((residual**2).sum())
        assert ((np.cos(centered) ** 2).sum() - (np.cos(residual) ** 2).sum()
                == pytest.approx(r))
