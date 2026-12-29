"""The head split, checked as an identity rather than as an approximation.

headmap.py claims an EXACT algebraic decomposition of the emitted adapter -- if any of these
reconstructions is only approximately right, every share and every projection built on it is
measuring something other than what it is labelled. So the arithmetic tests demand equality on
materialised matrices at toy sizes, and the checkpoint test demands float32 agreement against
adapters the hypernetwork actually emitted.
"""

import numpy as np
import pytest
import torch

from t2l_analysis.deltaw import DeltaW
from t2l_analysis.headmap import (HeadMap, alignment, deviation_terms, explained_by, head_terms,
                                  module_heads, projection_shares)

R, D_IN, D_OUT, H_IN = 3, 5, 7, 4


def make_head(rng, scaling=5.66, r=R, d_in=D_IN, d_out=D_OUT, h_in=H_IN):
    p = r * (d_in + d_out)
    return HeadMap("q_proj", rng.normal(size=(p, h_in)), rng.normal(size=(p,)),
                   r, d_in, d_out, scaling)


def dense(delta: DeltaW) -> np.ndarray:
    A, B = delta.to_factors()
    return delta.scaling * (B @ A)


def test_the_split_follows_upstreams_own_reshape():
    """split_shapes is [r*d_in, r*d_out] with A first, and B is stored [r, d_out] then
    transposed -- get the order or the transpose wrong and every number is of another object."""
    rng = np.random.default_rng(0)
    head = make_head(rng)
    assert head.split == (R * D_IN, R * D_OUT)
    A, B = head.factors(np.zeros(H_IN))
    assert A.shape == (R, D_IN) and B.shape == (D_OUT, R)

    flat = head._b
    assert np.array_equal(A, flat[: R * D_IN].reshape(R, D_IN))
    assert np.array_equal(B, flat[R * D_IN:].reshape(R, D_OUT).T)


def test_the_four_terms_sum_to_the_emitted_edit():
    rng = np.random.default_rng(1)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    total = dense(head.delta_at(h))
    parts = sum(dense(t) for t in head.terms(h).values())
    assert np.allclose(parts, total, atol=1e-12)


def test_the_bias_term_is_the_same_edit_whatever_the_head_input():
    """The claim the whole experiment rests on: one term of ΔW cannot depend on the description
    or on the layer, because it is the bias."""
    rng = np.random.default_rng(2)
    head = make_head(rng)
    a = head.terms(rng.normal(size=H_IN))["bias_bias"]
    b = head.terms(rng.normal(size=H_IN) * 100)["bias_bias"]
    assert np.allclose(dense(a), dense(b))
    assert np.allclose(dense(a), dense(head.bias_delta()))


def test_the_perturbation_terms_reconstruct_the_deviation_from_the_constant():
    rng = np.random.default_rng(3)
    head = make_head(rng)
    h, h_mean = rng.normal(size=H_IN), rng.normal(size=H_IN)
    deviation = dense(head.delta_at(h)) - dense(head.constant_delta(h_mean))
    parts = sum(dense(t) for t in head.perturbation_terms(h, h_mean).values())
    assert np.allclose(parts, deviation, atol=1e-12)


def test_only_one_perturbation_term_is_second_order():
    """Halving the deviation must halve the linear terms and quarter the quadratic one --
    otherwise the 'is the decoder affine' measurement is reading the wrong term."""
    rng = np.random.default_rng(4)
    head = make_head(rng)
    h_mean = rng.normal(size=H_IN)
    step = rng.normal(size=H_IN)
    full = head.perturbation_terms(h_mean + step, h_mean)
    half = head.perturbation_terms(h_mean + step / 2, h_mean)
    for name in ("linear_in_A", "linear_in_B"):
        assert half[name].frobenius_norm() == pytest.approx(full[name].frobenius_norm() / 2)
    assert half["quadratic"].frobenius_norm() == pytest.approx(
        full["quadratic"].frobenius_norm() / 4)


def test_projection_shares_partition_the_total_and_energy_shares_do_not():
    """Four overlapping terms: the projection shares sum to one exactly, the energy shares do
    not, and presenting the latter as a decomposition is the error this function exists to
    prevent."""
    rng = np.random.default_rng(5)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    terms = head.terms(h)
    shares = projection_shares(terms, head.delta_at(h))

    assert sum(shares["projection"].values()) == pytest.approx(1.0)
    assert shares["closure"] == pytest.approx(1.0)
    assert sum(shares["energy"].values()) != pytest.approx(1.0)
    for name, term in terms.items():
        expected = term.frobenius_inner(head.delta_at(h)) / head.delta_at(h).frobenius_inner(
            head.delta_at(h))
        assert shares["projection"][name] == pytest.approx(expected)


def test_splitting_by_subtraction_agrees_with_splitting_through_the_head_weight():
    """The driver never recomputes W h -- it subtracts the bias off the emitted factors, which
    is exact where the recomputation is only accurate to the cache's float32. The two routes
    have to agree, or the cheap one is measuring something else."""
    rng = np.random.default_rng(11)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    A, B = head.factors(h)
    A_b, B_b = head.factors(None)
    through_weight = head.terms(h)
    by_subtraction = head_terms(A, B, A_b, B_b, head.scaling)
    for name in through_weight:
        assert np.allclose(dense(through_weight[name]), dense(by_subtraction[name]))


def test_deviation_terms_take_any_reference_not_only_a_head_output():
    """The runner subtracts the FACTOR mean over codes, which is not the head's output at any
    single input -- so the split has to be defined on arbitrary reference factors."""
    rng = np.random.default_rng(12)
    head = make_head(rng)
    A, B = head.factors(rng.normal(size=H_IN))
    A_ref = rng.normal(size=(R, D_IN))
    B_ref = rng.normal(size=(D_OUT, R))
    reference = DeltaW(A_ref, B_ref, head.scaling)
    parts = sum(dense(t) for t in deviation_terms(A, B, A_ref, B_ref, head.scaling).values())
    assert np.allclose(parts, dense(DeltaW(A, B, head.scaling)) - dense(reference))


def test_the_cross_budget_is_exactly_what_the_energy_shares_miss():
    rng = np.random.default_rng(13)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    shares = projection_shares(head.terms(h), head.delta_at(h))
    assert (sum(shares["energy"].values()) + shares["cross_budget"]
            == pytest.approx(shares["closure"]))


def test_closure_exposes_terms_that_do_not_sum_to_the_total():
    rng = np.random.default_rng(6)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    terms = head.terms(h)
    del terms["head_head"]
    assert projection_shares(terms, head.delta_at(h))["closure"] != pytest.approx(1.0)


def test_projection_shares_work_in_the_sigma_metric():
    rng = np.random.default_rng(7)
    head = make_head(rng)
    h = rng.normal(size=H_IN)
    X = rng.normal(size=(11, D_IN))
    total = head.delta_at(h)
    shares = projection_shares(head.terms(h), total, sigma_factor=X)
    assert sum(shares["projection"].values()) == pytest.approx(1.0)
    assert shares["total_energy"] == pytest.approx(total.sigma_inner(total, X))


def test_explained_by_is_exact_when_the_reference_is_the_target():
    rng = np.random.default_rng(8)
    head = make_head(rng)
    target = head.delta_at(rng.normal(size=H_IN))
    out = explained_by(target, target)
    assert out["projection_share"] == pytest.approx(1.0)
    assert out["cosine"] == pytest.approx(1.0)
    assert out["subspace_energy"] == pytest.approx(1.0)
    assert out["rejected_energy"] == pytest.approx(0.0, abs=1e-12)


def test_alignment_agrees_with_explained_by_where_they_overlap():
    """alignment exists to skip SVDs against a high-rank target. Where both are defined they
    must return the same inner-product numbers, or the cheap path is a different statistic."""
    rng = np.random.default_rng(14)
    head = make_head(rng)
    ref = head.bias_delta()
    target = head.delta_at(rng.normal(size=H_IN))
    cheap, full = alignment(ref, target), explained_by(ref, target)
    for key in ("projection_share", "cosine", "norm_ratio"):
        assert cheap[key] == pytest.approx(full[key])


def test_subspace_energy_bounds_the_direction_agreement():
    """<ref, t> = <ref, P t> because ref lives in its own column space, so Cauchy-Schwarz makes
    the subspace energy an upper bound on cosine^2 -- the ceiling any rescaling could reach."""
    rng = np.random.default_rng(9)
    head = make_head(rng)
    ref = head.bias_delta()
    target = head.delta_at(rng.normal(size=H_IN))
    out = explained_by(ref, target)
    assert out["subspace_energy"] >= out["cosine"] ** 2 - 1e-12
    assert out["subspace_energy"] + out["rejected_energy"] == pytest.approx(1.0)


def test_wrong_head_shapes_raise_rather_than_reshape_silently():
    rng = np.random.default_rng(10)
    p = R * (D_IN + D_OUT)
    with pytest.raises(ValueError, match="head weight"):
        HeadMap("q_proj", rng.normal(size=(p + 1, H_IN)), rng.normal(size=(p + 1,)),
                R, D_IN, D_OUT)
    with pytest.raises(ValueError, match="head bias"):
        HeadMap("q_proj", rng.normal(size=(p, H_IN)), rng.normal(size=(p + 1,)), R, D_IN, D_OUT)


def _write_state(path, r, d_in, d_out, h_in, offset_scale=0.0):
    torch.manual_seed(0)
    p = r * (d_in + d_out)
    state = {"heads.q_proj.weight": torch.randn(p, h_in), "heads.q_proj.bias": torch.randn(p),
             "AB_offset.A.q_proj": torch.randn(2, r, d_in) * offset_scale,
             "AB_offset.B.q_proj": torch.randn(2, d_out, r) * offset_scale}
    torch.save(state, path)


def test_from_checkpoint_refuses_a_checkpoint_whose_AB_offset_is_live(tmp_path):
    """A non-zero AB_offset adds a per-layer term the split does not model. Loading anyway would
    produce a decomposition that reconstructs nothing and says so nowhere."""
    path = tmp_path / "hypermod.pt"
    _write_state(path, R, D_IN, D_OUT, H_IN, offset_scale=1.0)
    with pytest.raises(ValueError, match="AB_offset"):
        HeadMap.from_checkpoint(path, "q_proj", R, D_IN, D_OUT)

    _write_state(path, R, D_IN, D_OUT, H_IN, offset_scale=0.0)
    head = HeadMap.from_checkpoint(path, "q_proj", R, D_IN, D_OUT, scaling=5.66)
    assert head.head_in == H_IN and head.scaling == 5.66


def test_module_heads_gives_each_module_its_own_output_width(tmp_path):
    path = tmp_path / "hypermod.pt"
    torch.manual_seed(1)
    state = {}
    for module, d_out in (("q_proj", D_OUT), ("v_proj", D_OUT // 2)):
        p = R * (D_IN + d_out)
        state[f"heads.{module}.weight"] = torch.randn(p, H_IN)
        state[f"heads.{module}.bias"] = torch.randn(p)
    torch.save(state, path)
    heads = module_heads(path, ["q_proj", "v_proj"], R, D_IN,
                         {"q_proj": D_OUT, "v_proj": D_OUT // 2}, 5.66)
    assert heads["q_proj"].bias_delta().shape == (D_OUT, D_IN)
    assert heads["v_proj"].bias_delta().shape == (D_OUT // 2, D_IN)


def test_the_split_reproduces_adapters_the_hypernetwork_actually_emitted(gated_cfg):
    """The claim is exact, so on real weights it must hold to float32 rounding. This is the
    only test that can catch a wrong reshape that happens to be self-consistent at toy sizes."""
    import hashlib
    import json
    from pathlib import Path

    from safetensors import safe_open

    from t2l_analysis.cache import canonical_key

    summary = Path(gated_cfg.results) / "exp00_level0_parametric" / "summary.json"
    if not summary.exists():
        pytest.skip("no parametric run on disk to read cached generations from")
    record = json.loads(summary.read_text())
    meta, scaling = record["meta"], record["scaling"]
    import pandas as pd

    descriptions = pd.read_parquet(
        Path(gated_cfg.results) / "exp00_level0_parametric" / "adapters.parquet")["description"]
    key = {**meta, "description": descriptions.iloc[0], "kind": "intermediates"}
    digest = hashlib.sha256(canonical_key(key).encode()).hexdigest()[:16]
    cached = Path(gated_cfg.cache) / "gen" / f"{digest}.safetensors"
    if not cached.exists():
        pytest.skip("that run's generations are not in this machine's cache")

    heads = module_heads(gated_cfg.profile.t2l_checkpoint, ["q_proj", "v_proj"], 8, 2304,
                         {"q_proj": 2048, "v_proj": 1024}, scaling)
    with safe_open(str(cached), "pt") as handle:
        for module in ("q_proj", "v_proj"):
            h = handle.get_tensor(f"hidden/mlp3/{module}")
            for layer in (0, 25):
                error = heads[module].verify_against(
                    handle.get_tensor(f"adapters/{layer}/{module}/A"),
                    handle.get_tensor(f"adapters/{layer}/{module}/B"), h[layer])
                assert error["max_rel"] < 1e-5, f"{module} layer {layer}: {error}"
