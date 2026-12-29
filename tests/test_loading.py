"""Tests for the one loader's determinism guarantees.

Loading a checkpoint needs the gated base model, but the thing that has to be right --
pinning which trained layer-type embedding row each target module gets -- is a pure
function over the loaded object and runs here.
"""

import pytest

from t2l_analysis import loading


class _FakeHypermod:
    """Mimics the attribute upstream builds from peft's SET of target modules."""

    def __init__(self, modules):
        self.target_modules = set(modules)
        self.module_to_int = {m: i for i, m in enumerate(self.target_modules)}


def test_pinning_replaces_the_set_with_the_given_order():
    hypermod = _FakeHypermod(["q_proj", "v_proj"])
    order = loading.pin_module_order(hypermod, ["q_proj", "v_proj"])
    assert order == ["q_proj", "v_proj"]
    assert hypermod.target_modules == ["q_proj", "v_proj"]
    assert hypermod.module_to_int == {"q_proj": 0, "v_proj": 1}


def test_pinning_is_what_makes_two_processes_agree():
    """peft stores target_modules as a set, whose iteration order is per-process randomised,
    so module_to_int -- the index into the TRAINED layer_type embedding -- is a coin flip
    until it is pinned."""
    scrambled = _FakeHypermod(["q_proj", "v_proj"])
    scrambled.module_to_int = {"v_proj": 0, "q_proj": 1}  # the other outcome of the flip
    loading.pin_module_order(scrambled, ["q_proj", "v_proj"])
    assert scrambled.module_to_int == {"q_proj": 0, "v_proj": 1}


def test_pinning_an_order_that_is_not_the_checkpoints_modules_is_refused():
    hypermod = _FakeHypermod(["q_proj", "v_proj"])
    with pytest.raises(ValueError, match="does not match"):
        loading.pin_module_order(hypermod, ["q_proj", "k_proj"])
    with pytest.raises(ValueError, match="does not match"):
        loading.pin_module_order(hypermod, ["q_proj"])


def test_a_duplicated_module_in_the_order_is_refused():
    hypermod = _FakeHypermod(["q_proj", "v_proj"])
    with pytest.raises(ValueError, match="does not match"):
        loading.pin_module_order(hypermod, ["q_proj", "q_proj"])


def test_the_reversed_order_is_a_legal_pin_because_only_gate_1_can_settle_it():
    """Which assignment the checkpoint was TRAINED with is not recoverable from the weights --
    the two embedding rows are anonymous. The loader's job is to make the choice explicit and
    reproducible, not to guess it."""
    hypermod = _FakeHypermod(["q_proj", "v_proj"])
    loading.pin_module_order(hypermod, ["v_proj", "q_proj"])
    assert hypermod.module_to_int == {"v_proj": 0, "q_proj": 1}


def test_the_config_carries_no_module_order_by_default(cfg):
    assert cfg.raw.get("module_order", None) is None
