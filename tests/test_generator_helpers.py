"""Tests for the generator's model-free seams: the state-dict <-> adapter-dict pair, the
cache flattening, and the cache key.

These are the pieces the whole study depends on being exactly upstream's layout -- they run
without a base model. Everything that needs the hypernetwork is gate 2's job.
"""

import pytest
import torch

from t2l_analysis import generator as G

TARGET_MODULES = ["q_proj", "v_proj"]
LAYERS = [0, 1, 2]
R, D_IN, D_OUT = 8, 16, 12


def _key(layer, module, side):
    return f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_{side}.weight"


def _upstream_state_dict():
    torch.manual_seed(0)
    sd = {}
    for layer in LAYERS:
        for module in TARGET_MODULES:
            sd[_key(layer, module, "A")] = torch.randn(R, D_IN)
            sd[_key(layer, module, "B")] = torch.randn(D_OUT, R)
    return sd


def _module_names():
    return {m: [[_key(l, m, "A"), _key(l, m, "B")] for l in LAYERS] for m in TARGET_MODULES}


def test_state_dict_becomes_one_entry_per_layer_and_module():
    adapters = G.state_dict_to_adapters(_upstream_state_dict(), TARGET_MODULES, LAYERS)
    assert set(adapters) == {(l, m) for l in LAYERS for m in TARGET_MODULES}


def test_adapter_entries_keep_upstream_orientation():
    sd = _upstream_state_dict()
    A, B = G.state_dict_to_adapters(sd, TARGET_MODULES, LAYERS)[(1, "v_proj")]
    assert A.shape == (R, D_IN) and B.shape == (D_OUT, R)
    assert torch.equal(A, sd[_key(1, "v_proj", "A")])
    assert torch.equal(B, sd[_key(1, "v_proj", "B")])


def test_state_dict_round_trip_is_exact():
    sd = _upstream_state_dict()
    adapters = G.state_dict_to_adapters(sd, TARGET_MODULES, LAYERS)
    back = G.adapters_to_state_dict(adapters, _module_names(), TARGET_MODULES, LAYERS)
    assert set(back) == set(sd)
    for k in sd:
        assert torch.equal(back[k], sd[k]), k


def test_round_trip_carries_an_edit_through():
    sd = _upstream_state_dict()
    adapters = G.state_dict_to_adapters(sd, TARGET_MODULES, LAYERS)
    A, B = adapters[(2, "q_proj")]
    adapters[(2, "q_proj")] = (torch.zeros_like(A), B)
    back = G.adapters_to_state_dict(adapters, _module_names(), TARGET_MODULES, LAYERS)
    assert torch.count_nonzero(back[_key(2, "q_proj", "A")]) == 0
    assert torch.equal(back[_key(1, "q_proj", "A")], sd[_key(1, "q_proj", "A")])


def test_a_missing_slot_is_an_error_not_a_zero_filled_adapter():
    sd = _upstream_state_dict()
    del sd[_key(1, "q_proj", "A")]
    with pytest.raises(ValueError, match="missing 1 slots"):
        G.state_dict_to_adapters(sd, TARGET_MODULES, LAYERS)


def test_non_contiguous_layer_indices_are_refused_because_upstream_indexes_absolutely():
    with pytest.raises(ValueError, match="range"):
        G.state_dict_to_adapters(_upstream_state_dict(), TARGET_MODULES, [0, 2])


def test_intermediates_flatten_and_unflatten_round_trip():
    inter = {
        "emb": torch.randn(1024),
        "code": torch.randn(256),
        "hidden": {"mixer/q_proj": torch.randn(3, 8), "mlp3/v_proj": torch.randn(3, 16)},
        "adapters": {(0, "q_proj"): (torch.randn(R, D_IN), torch.randn(D_OUT, R)),
                     (1, "v_proj"): (torch.randn(R, D_IN), torch.randn(D_OUT, R))},
    }
    flat = G.flatten_intermediates(inter)
    assert all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in flat.items())
    back = G.unflatten_intermediates(flat)
    assert torch.equal(back["emb"], inter["emb"])
    assert torch.equal(back["code"], inter["code"])
    assert set(back["hidden"]) == set(inter["hidden"])
    assert set(back["adapters"]) == set(inter["adapters"])
    for slot, (A, B) in inter["adapters"].items():
        assert torch.equal(back["adapters"][slot][0], A)
        assert torch.equal(back["adapters"][slot][1], B)


def test_flat_names_are_slash_joined_for_the_safetensors_cache():
    flat = G.flatten_intermediates({"emb": torch.zeros(2), "code": torch.zeros(2), "hidden": {},
                                    "adapters": {(12, "q_proj"): (torch.zeros(1), torch.zeros(1))}})
    assert "adapters/12/q_proj/A" in flat
    assert "adapters/12/q_proj/B" in flat


def test_generation_key_carries_the_run_metadata():
    meta = {"attn_implementation": "eager", "profile": "gemma", "checkpoint": "/a/b"}
    key = G.generation_key(meta, description="a task")
    assert key["description"] == "a task"
    for k, v in meta.items():
        assert key[k] == v


def test_generation_keys_differ_when_the_kernel_differs():
    a = G.generation_key({"attn_implementation": "eager"}, description="x")
    b = G.generation_key({"attn_implementation": "flash_attention_2"}, description="x")
    assert a != b
