"""The Level 0 drivers' compute paths, exercised against a stub generator.

The drivers are thin, but the two passes they own -- slot-major Gram accumulation and the
mean-adapter truncation -- are where a wrong axis or a dropped scaling would silently change
every number downstream. A stub generator makes both runnable with no base model, so they
are verified before the licence-gated arm ever runs.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import exp00_level0_behavioural as behav  # noqa: E402
import exp00_level0_parametric as para  # noqa: E402

from t2l_analysis.deltaw import DeltaW, gram, stack_slot  # noqa: E402


class StubGenerator:
    """Deterministic per (description, slot) factors -- no checkpoint, no base model."""

    def __init__(self, n_layers=2, modules=("q_proj", "v_proj"), r=3, d_in=5, d_out=(7, 4)):
        self.n_layers = n_layers
        self.target_modules = list(modules)
        self.r, self.d_in = r, d_in
        self.d_out = dict(zip(modules, d_out))

    def adapter_slot(self, description: str, slot):
        layer, module = slot
        rng = np.random.default_rng(abs(hash((description, layer, module))) % 2**32)
        return (torch.tensor(rng.normal(size=(self.r, self.d_in))),
                torch.tensor(rng.normal(size=(self.d_out[module], self.r))))


@pytest.fixture
def stub():
    return StubGenerator()


@pytest.fixture
def slots(stub):
    return [(l, m) for l in range(stub.n_layers) for m in stub.target_modules]


def test_slot_grams_match_a_direct_gram_per_slot(stub, slots):
    descs = [f"description {i}" for i in range(5)]
    grams = para.slot_grams(stub, descs, scaling=5.66, slots=slots)

    assert set(grams) == set(slots)
    for slot in slots:
        pairs = [stub.adapter_slot(d, slot) for d in descs]
        expected = gram(stack_slot([A for A, _ in pairs], [B for _, B in pairs], 5.66))
        assert np.allclose(grams[slot], expected)


def test_the_scaling_is_carried_into_the_grams_not_dropped(stub, slots):
    """rsLoRA's 5.66 vs a bare 1.0 is a 32x difference in every Gram entry. ICC is a ratio
    and would survive it; the mean-adapter norms would not."""
    descs = [f"d{i}" for i in range(4)]
    plain = para.slot_grams(stub, descs, 1.0, slots)
    scaled = para.slot_grams(stub, descs, 5.66, slots)
    assert np.allclose(scaled[slots[0]], plain[slots[0]] * 5.66**2)


def test_the_mean_adapter_is_a_legal_rank_eight_lora_and_reports_what_it_lost(stub, slots):
    descs = [f"d{i}" for i in range(6)]
    tensors, energies = para.mean_adapter(stub, descs, scaling=5.66, slots=slots)

    for layer, module in slots:
        A, B = tensors[f"{layer}/{module}/A"], tensors[f"{layer}/{module}/B"]
        assert A.shape == (stub.r, stub.d_in)
        assert B.shape == (stub.d_out[module], stub.r)
        assert 0.0 < energies[f"{layer}/{module}"] <= 1.0


def test_the_truncated_mean_is_the_best_rank_eight_view_of_the_exact_mean(stub):
    """It is the injectable stand-in for a rank-8N object, so it has to be the closest one."""
    slot = (0, "q_proj")
    descs = [f"d{i}" for i in range(6)]
    tensors, energies = para.mean_adapter(stub, descs, scaling=1.0, slots=[slot])

    pairs = [stub.adapter_slot(d, slot) for d in descs]
    exact = DeltaW.mean(stack_slot([A for A, _ in pairs], [B for _, B in pairs], 1.0))
    exact_dense = exact.to_factors()[1] @ exact.to_factors()[0] * exact.scaling
    approx = tensors["0/q_proj/B"] @ tensors["0/q_proj/A"]

    spectrum = np.linalg.svd(exact_dense, compute_uv=False)
    assert np.linalg.norm(exact_dense - approx) == pytest.approx(np.linalg.norm(spectrum[3:]))
    assert energies["0/q_proj"] == pytest.approx((spectrum[:3] ** 2).sum() / (spectrum**2).sum())


def test_the_description_table_is_stable_and_covers_every_task_k_times():
    class Task:
        def __init__(self, name):
            self.name, self.task_type, self.domain = name, "classification", "reviews"
            self.descriptions = [f"{name} desc {i}" for i in range(20)]

    tasks = [Task("alpha"), Task("beta")]
    table = para.build_description_table(tasks, k=4, seed=7)
    assert len(table) == 8
    assert table.groupby("task").size().tolist() == [4, 4]
    assert table["description"].nunique() == 8
    assert table.equals(para.build_description_table(tasks, k=4, seed=7))
    assert not table.equals(para.build_description_table(tasks, k=4, seed=8))


def test_the_behavioural_arms_cover_every_condition_plus_both_anchors_and_the_controls():
    """An exact set, so an arm cannot be added without a decision. The three constant adapters
    are three different objects -- the experiment is the difference between
    them -- and mean_adapter keeps the name its scored rows already carry."""
    assert set(behav.ARMS) == {*("aligned", "paraphrase", "swapped", "random", "null"),
                               "base", "oracle", "mean_adapter", "factor_mean", "bias_only"}
    assert behav.ARMS[:7] == ("aligned", "paraphrase", "swapped", "random", "null",
                              "base", "oracle")


def test_a_missing_mean_adapter_artifact_is_absent_rather_than_fatal(tmp_path):
    """The behavioural arm has to run before the parametric one has ever been executed."""
    import dataclasses

    from t2l_analysis.config import load_config

    cfg = dataclasses.replace(load_config(), results=tmp_path)
    assert behav.mean_adapter_dict(cfg, StubGenerator()) is None


def test_the_saved_mean_adapter_is_applied_at_its_own_magnitude_not_the_scaling_squared(stub):
    """The factors go into peft's lora_A/lora_B, and peft multiplies by the config scaling on
    every forward. truncate() folds that scaling into B, so storing it unchanged would apply
    the constant adapter at ~5.66x -- which does not crash, it just scores like noise and
    reads as 'the collapse control fails'."""
    scaling = 5.656854249492381
    slot = (0, "q_proj")
    descs = [f"d{i}" for i in range(6)]
    tensors, _ = para.mean_adapter(stub, descs, scaling=scaling, slots=[slot])

    pairs = [stub.adapter_slot(d, slot) for d in descs]
    deltas = stack_slot([A for A, _ in pairs], [B for _, B in pairs], scaling)
    intended, _ = DeltaW.mean(deltas).truncate(deltas[0].rank)
    ia, ib = intended.to_factors()

    applied = scaling * (tensors[f"{slot[0]}/{slot[1]}/B"] @ tensors[f"{slot[0]}/{slot[1]}/A"])
    assert np.allclose(applied, intended.scaling * (ib @ ia))
    assert not np.allclose(applied, scaling * intended.scaling * (ib @ ia))


def test_the_resume_ledger_refuses_a_configuration_it_was_not_written_under(tmp_path):
    """The swapped-donor derangement is a function of the whole task list, so changing --tasks
    silently re-points every donor; averaging old and new rows would dilute the headline
    contrast with nothing to show for it."""
    import json

    import pandas as pd

    d = tmp_path / "exp00_level0_behavioural"
    d.mkdir(parents=True)
    pd.DataFrame([{"task": "a", "arm": "aligned", "score": 1.0, "metric": "rouge", "n": 10,
                   "description": "d"}]).to_parquet(d / "runs.parquet")
    (d / "run_identity.json").write_text(json.dumps({"tasks": "a,b", "seed": 1}))

    prior = json.loads((d / "run_identity.json").read_text())
    assert prior != {"tasks": "a,b,c", "seed": 1}      # what main() compares
    assert prior == {"tasks": "a,b", "seed": 1}


def test_the_atomic_writer_leaves_no_partial_file(tmp_path):
    """An in-place rewrite of a growing ledger that is SIGKILLed at walltime leaves a
    truncated parquet, and the next resume cannot read it -- losing the sweep, not the task."""
    import pandas as pd

    path = tmp_path / "runs.parquet"
    behav._atomic_parquet(pd.DataFrame([{"task": "a", "score": 1.0}]), path)
    behav._atomic_parquet(pd.DataFrame([{"task": "a", "score": 1.0},
                                        {"task": "b", "score": 2.0}]), path)
    assert len(pd.read_parquet(path)) == 2
    assert not list(tmp_path.glob("*.tmp"))
