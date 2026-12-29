"""Sigma factor collection, on the toy q/v model so it runs without the base model."""

import numpy as np
import pytest
import torch

from t2l_analysis import sigma as sigma_mod
from t2l_analysis.deltaw import DeltaW


class Recorder(torch.nn.Module):
    """Minimal stand-in exposing the two things collect_inputs needs: a lora_A/lora_B pair so
    inject.lora_layers finds it, and a real forward whose input we can predict."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.base_layer = torch.nn.Linear(d_in, d_out, bias=False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(d_in, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, d_out, bias=False)})

    def forward(self, x):
        return self.base_layer(x)


class TinyNet(torch.nn.Module):
    def __init__(self, d_in=6, d_out=4):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.ModuleDict(
            {"q_proj": Recorder(d_in, d_out), "v_proj": Recorder(d_in, d_out)})
            for _ in range(2)])
        self.d_in = d_in

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, input_ids=None, **kwargs):
        x = input_ids.float().unsqueeze(-1).repeat(1, 1, self.d_in)
        for block in self.layers:
            # q and v read the SAME input, as they do in a real attention block off the
            # post-layernorm hidden state. Feeding v the post-q residual instead would make
            # the toy disagree with the model whose Sigma this code is written to estimate.
            q, _ = block["q_proj"](x), block["v_proj"](x)
            x = q.sum(-1, keepdim=True).repeat(1, 1, self.d_in) + x
        return x


class TinyTokenizer:
    def __call__(self, text, return_tensors=None, truncation=None, max_length=None):
        ids = torch.tensor([[float(len(w)) for w in text.split()]])
        return _Enc({"input_ids": ids})


class _Enc(dict):
    def to(self, device):
        return self


@pytest.fixture
def net():
    return TinyNet()


def test_collect_inputs_gathers_one_row_per_token_per_slot(net):
    prompts = ["a bb ccc", "dddd e"]
    slots = [(0, "q_proj"), (1, "v_proj")]
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), prompts, slots, n_rows=100)

    assert set(out) == set(slots)
    for X in out.values():
        assert X.shape == (5, net.d_in)          # 3 + 2 tokens
        assert X.dtype == np.float64


def test_the_captured_values_are_the_layers_actual_inputs(net):
    """Shape and dtype assertions let the whole capture be wrong -- every hook registered on
    one module, or the activations mangled -- while the suite stays green. The toy net's
    layer-0 q_proj input is exactly the token lengths broadcast over d_in, so pin that."""
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), ["a bb ccc"],
                                   [(0, "q_proj"), (1, "v_proj")], n_rows=100)
    assert np.allclose(out[(0, "q_proj")], np.array([[1.0] * 6, [2.0] * 6, [3.0] * 6]))
    # and the slots must not be cross-wired onto one module
    assert not np.allclose(out[(0, "q_proj")], out[(1, "v_proj")])


def test_the_same_input_reaches_q_and_v_of_a_layer_but_differs_across_layers(net):
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), ["a bb ccc"],
                                   [(0, "q_proj"), (0, "v_proj"), (1, "q_proj")], n_rows=100)
    assert np.allclose(out[(0, "q_proj")], out[(0, "v_proj")])
    assert not np.allclose(out[(0, "q_proj")], out[(1, "q_proj")])


def test_rows_are_subsampled_to_the_requested_budget(net):
    prompts = ["one two three four five six seven eight nine ten"]
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), prompts, [(0, "q_proj")], n_rows=4,
                                   seed=7)
    assert out[(0, "q_proj")].shape[0] == 4
    again = sigma_mod.collect_inputs(net, TinyTokenizer(), prompts, [(0, "q_proj")], n_rows=4,
                                     seed=7)
    assert np.allclose(out[(0, "q_proj")], again[(0, "q_proj")])


def test_the_reservoir_never_exceeds_its_budget_however_long_the_stream(net):
    """The failure this replaces: buffering the whole stream first needed ~16 GB at the
    driver's default of 64 prompts, and died without a traceback."""
    prompts = [" ".join(f"w{i}" for i in range(200))] * 5
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), prompts, [(0, "q_proj")], n_rows=32)
    assert out[(0, "q_proj")].shape == (32, net.d_in)


def test_the_reservoir_samples_uniformly_over_the_whole_stream():
    """Algorithm R, checked directly: every position must be equally likely to survive, or
    Sigma would be estimated from whichever tokens arrived first."""
    rng = np.random.default_rng(0)
    counts = np.zeros(20)
    for _ in range(4000):
        res = sigma_mod._Reservoir(4, rng)
        res.add(np.arange(20, dtype=np.float32).reshape(20, 1))
        counts[res.rows[:, 0].astype(int)] += 1
    share = counts / counts.sum()
    # +-50% was ~20x looser than the sampling noise, so the classic Algorithm-R off-by-one
    # (rng.integers(0, seen + 1), which biases the first element by +19%) passed comfortably.
    assert share.min() > 0.9 / 20 and share.max() < 1.1 / 20


def test_the_sigma_metric_built_from_those_rows_matches_the_direct_computation(net):
    """The whole point of keeping Sigma factored: X must reproduce tr(dW Sigma dW^T)."""
    rng = np.random.default_rng(0)
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), ["alpha beta gamma delta"],
                                   [(0, "q_proj")], n_rows=100)
    X = out[(0, "q_proj")]
    delta = DeltaW(rng.normal(size=(2, net.d_in)), rng.normal(size=(4, 2)), 5.66)
    dense = delta.scaling * (delta.to_factors()[1] @ delta.to_factors()[0])
    sigma = X.T @ X / X.shape[0]
    assert delta.sigma_norm(X) ** 2 == pytest.approx(float(np.trace(dense @ sigma @ dense.T)))


def test_the_rank_report_flags_a_semi_norm(net):
    out = sigma_mod.collect_inputs(net, TinyTokenizer(), ["a b"], [(0, "q_proj")], n_rows=100)
    rows = sigma_mod.sigma_rank_report(out)
    assert rows[0]["n_rows"] == 2 and rows[0]["d_in"] == net.d_in
    assert rows[0]["semi_norm"] is True         # 2 rows cannot span 6 input dimensions


def test_the_rank_report_calls_a_full_rank_estimate_a_norm(net):
    out = sigma_mod.collect_inputs(net, TinyTokenizer(),
                                   [" ".join(f"w{i}" for i in range(30))], [(0, "q_proj")],
                                   n_rows=30)
    rows = sigma_mod.sigma_rank_report(out)
    assert rows[0]["semi_norm"] is False
    assert rows[0]["effective_rank"] <= min(rows[0]["n_rows"], rows[0]["d_in"])


def test_a_slot_the_model_does_not_adapt_is_refused(net):
    with pytest.raises(KeyError, match="not adapted"):
        sigma_mod.collect_inputs(net, TinyTokenizer(), ["a b"], [(0, "k_proj")])


def test_collection_leaves_the_model_in_the_training_mode_it_found(net):
    net.train()
    sigma_mod.collect_inputs(net, TinyTokenizer(), ["a b"], [(0, "q_proj")])
    assert net.training
    net.eval()
    sigma_mod.collect_inputs(net, TinyTokenizer(), ["a b"], [(0, "q_proj")])
    assert not net.training


def test_compress_factors_preserves_the_metric_exactly():
    """Sigma = X^T X / n is all a downstream inner product can see, so a factor with fewer
    rows and the same Sigma is not an approximation -- it is the same metric."""
    import numpy as np

    from t2l_analysis.deltaw import DeltaW
    from t2l_analysis.sigma import compress_factors

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 30))
    (compressed,), (report,) = ([compress_factors({(0, "q"): X})[0][(0, "q")]],
                                [compress_factors({(0, "q"): X})[1][(0, "q")]])
    assert compressed.shape == (30, 30)
    assert report == {"n_rows_in": 400, "n_rows_out": 30}
    sigma_full = X.T @ X / X.shape[0]
    sigma_small = compressed.T @ compressed / compressed.shape[0]
    assert np.allclose(sigma_full, sigma_small)

    a = DeltaW(rng.normal(size=(3, 30)), rng.normal(size=(7, 3)), 1.9)
    b = DeltaW(rng.normal(size=(3, 30)), rng.normal(size=(7, 3)), 0.4)
    assert a.sigma_inner(b, X) == pytest.approx(a.sigma_inner(b, compressed))
    assert a.sigma_norm(X) == pytest.approx(a.sigma_norm(compressed))


def test_compress_factors_leaves_a_short_factor_alone():
    """Below d_in the estimate is a semi-norm and its null space is part of the measurement,
    so there is nothing to compress and shortening it would change what Sigma means."""
    import numpy as np

    from t2l_analysis.sigma import compress_factors

    X = np.random.default_rng(1).normal(size=(20, 30))
    out, report = compress_factors({(0, "q"): X})
    assert out[(0, "q")].shape == (20, 30)
    assert report[(0, "q")]["n_rows_out"] == 20
