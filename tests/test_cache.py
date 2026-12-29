"""Round-trip and key-integrity tests for the content-keyed cache."""

import dataclasses

import numpy as np
import pytest
import torch

from t2l_analysis import cache as C


@pytest.fixture
def tmp_cfg(cfg, tmp_path):
    return dataclasses.replace(cfg, cache=tmp_path / "cache")


KEY = {"kind": "gen", "desc": "a description", "meta": {"attn_implementation": "eager", "profile": "gemma"}}


def test_tensor_round_trip_preserves_values_and_names(tmp_cfg):
    tensors = {"adapters/12/q_proj/A": torch.randn(4, 6), "code": torch.arange(8).float()}
    C.save_tensors(tmp_cfg, "gen", KEY, tensors)
    got = C.load_tensors(tmp_cfg, "gen", KEY)
    assert set(got) == set(tensors)
    for k in tensors:
        assert torch.equal(got[k], tensors[k])


def test_load_returns_none_for_an_absent_entry(tmp_cfg):
    assert C.load_tensors(tmp_cfg, "gen", {"never": "written"}) is None
    assert C.load_table(tmp_cfg, "scores", {"never": "written"}) is None


def test_named_subset_read_skips_the_rest(tmp_cfg):
    C.save_tensors(tmp_cfg, "gen", KEY, {"a": torch.ones(2), "b": torch.zeros(2)})
    got = C.load_tensors(tmp_cfg, "gen", KEY, names=["b"])
    assert list(got) == ["b"]


def test_a_different_key_is_a_different_entry(tmp_cfg):
    C.save_tensors(tmp_cfg, "gen", KEY, {"a": torch.ones(2)})
    other = {**KEY, "meta": {**KEY["meta"], "attn_implementation": "flash_attention_2"}}
    assert C.load_tensors(tmp_cfg, "gen", other) is None


def test_key_order_does_not_change_the_entry(tmp_cfg):
    C.save_tensors(tmp_cfg, "gen", {"a": 1, "b": 2}, {"t": torch.ones(1)})
    assert C.load_tensors(tmp_cfg, "gen", {"b": 2, "a": 1}) is not None


def test_a_stale_stored_key_raises_instead_of_returning_the_wrong_artifact(tmp_cfg):
    from safetensors.torch import save_file

    path = C.save_tensors(tmp_cfg, "gen", KEY, {"a": torch.ones(2)})
    save_file({"a": torch.ones(2)}, str(path), metadata={"key": '{"stale":1}'})
    with pytest.raises(RuntimeError, match="cache key mismatch"):
        C.load_tensors(tmp_cfg, "gen", KEY)


def test_table_round_trip_and_key_sidecar(tmp_cfg):
    import pandas as pd

    df = pd.DataFrame({"task": ["boolq", "lol_035"], "score": [0.71, 0.42]})
    path = C.save_table(tmp_cfg, "scores", KEY, df)
    pd.testing.assert_frame_equal(C.load_table(tmp_cfg, "scores", KEY), df)
    assert path.with_suffix(".key.json").exists()


def test_table_with_a_corrupted_sidecar_raises(tmp_cfg):
    import pandas as pd

    path = C.save_table(tmp_cfg, "scores", KEY, pd.DataFrame({"a": [1]}))
    path.with_suffix(".key.json").write_text('{"stale":1}')
    with pytest.raises(RuntimeError, match="cache key mismatch"):
        C.load_table(tmp_cfg, "scores", KEY)


def test_canonical_key_is_stable_across_container_order():
    assert C.canonical_key({"a": 1, "b": [1, 2]}) == C.canonical_key({"b": [1, 2], "a": 1})
    assert C.canonical_key({"s": {2, 1}}) == C.canonical_key({"s": {1, 2}})


def test_canonical_key_separates_types_that_compare_equal():
    assert C.canonical_key({"x": 1}) != C.canonical_key({"x": 1.0})
    assert C.canonical_key({"x": 1}) != C.canonical_key({"x": "1"})


def test_canonical_key_digests_arrays_by_content_dtype_and_shape():
    a = np.arange(6, dtype=np.float32)
    assert C.canonical_key({"v": a}) == C.canonical_key({"v": a.copy()})
    assert C.canonical_key({"v": a}) != C.canonical_key({"v": a.reshape(2, 3)})
    assert C.canonical_key({"v": a}) != C.canonical_key({"v": a.astype(np.float64)})
    assert C.canonical_key({"v": torch.arange(6)}) != C.canonical_key({"v": torch.arange(6) + 1})


def test_canonical_key_refuses_a_type_it_has_no_encoding_for():
    with pytest.raises(TypeError):
        C.canonical_key({"fn": lambda x: x})


def test_no_temporary_files_survive_a_write(tmp_cfg):
    C.save_tensors(tmp_cfg, "gen", KEY, {"a": torch.ones(2)})
    assert not list((tmp_cfg.cache / "gen").glob("*.tmp"))
