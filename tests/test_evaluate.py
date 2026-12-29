"""Tests for evaluate.py's model-free seams: the eval spec taken off upstream, prompt
assembly, subsampling, and scoring.

Generation itself needs the base model (gate 3). Everything that decides WHAT gets asked
and HOW an answer is scored is checked here, because that is where a silent divergence
from upstream's eval would hide.
"""

import dataclasses
import json

import pytest
import yaml

from t2l_analysis import evaluate as E
from t2l_analysis import registry as reg


@pytest.fixture
def custom_task(cfg, tmp_path):
    (tmp_path / "rule_tasks.yaml").write_text(yaml.safe_dump({"descriptions": ["Apply the rule."]}))
    (tmp_path / "rule_tasks.jsonl").write_text("\n".join(json.dumps(s) for s in [
        {"prompt": "Reverse: abc", "answer": "cba"},
        {"prompt": "Reverse: xy", "answer": "yx"},
    ]))
    return reg.load_custom_task(dataclasses.replace(cfg, custom_data=tmp_path), "rule_tasks")


# ---- eval specs ----------------------------------------------------------


def test_benchmark_spec_is_taken_from_upstreams_own_eval_fn(cfg):
    spec = E.eval_spec(cfg, reg.load_upstream_task(cfg, "boolq"))
    assert spec.metric == "accuracy"
    assert spec.dataset_name == "google/boolq"
    assert spec.dataset_kwargs["split"] == "validation"  # upstream's eval split, not metadata's train
    assert "{passage}" in spec.template
    assert spec.eval_fn is not None


def test_lol_spec_uses_the_upstream_rouge_contract(cfg):
    spec = E.eval_spec(cfg, reg.load_upstream_task(cfg, "lol_035"))
    assert spec.metric == "rouge"
    assert spec.template == "{task_def}\n\n{problem}"
    assert spec.dataset_name.startswith("Lots-of-LoRAs/task035_")
    assert spec.dataset_kwargs["split"] == "test"
    assert spec.preprocessing_fn is not None
    assert spec.response_field == "answer"


def test_custom_spec_scores_by_normalized_exact_match(cfg, custom_task):
    spec = E.eval_spec(cfg, custom_task)
    assert spec.metric == "exact"
    assert spec.dataset_name is None


def test_a_benchmark_upstream_cannot_score_with_the_hf_backend_is_refused(cfg):
    with pytest.raises(NotImplementedError, match="gsm8k"):
        E.eval_spec(cfg, reg.load_upstream_task(cfg, "gsm8k"))


# ---- prompt assembly -----------------------------------------------------


def test_messages_are_system_then_user_like_upstream():
    spec = E.EvalSpec(metric="accuracy", template="{q}", system_message="be brief")
    assert E.build_messages(spec, "the question") == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "the question"},
    ]


def test_an_empty_system_message_is_still_sent_because_upstream_sends_one():
    spec = E.EvalSpec(metric="accuracy", template="{q}", system_message="")
    assert E.build_messages(spec, "q")[0] == {"role": "system", "content": ""}


def test_a_description_is_prepended_to_the_user_turn_the_way_upstream_prepends_icl():
    spec = E.EvalSpec(metric="accuracy", template="{q}", system_message="")
    msgs = E.build_messages(spec, "the question", description="You classify sentiment.")
    assert msgs[1]["content"] == "You classify sentiment.\n\nthe question"


def test_the_question_comes_from_the_template_and_the_sample():
    spec = E.EvalSpec(metric="accuracy", template="{passage}\n\nQ: {question}?")
    assert E.format_question(spec, {"passage": "P", "question": "why"}) == "P\n\nQ: why?"


def test_a_sample_missing_a_template_field_raises_rather_than_prompting_with_a_hole():
    spec = E.EvalSpec(metric="accuracy", template="{passage} {question}")
    with pytest.raises(KeyError):
        E.format_question(spec, {"passage": "P"})


# ---- subsampling ---------------------------------------------------------


def test_slice_subsampling_takes_the_first_n_so_both_backends_can_see_them():
    rows = [{"i": i} for i in range(10)]
    assert E.subsample(rows, 3, mode="slice", seed=1, task_name="t") == rows[:3]


def test_random_subsampling_is_stable_for_a_task_and_differs_across_tasks():
    rows = [{"i": i} for i in range(50)]
    a = E.subsample(rows, 5, mode="random", seed=1234, task_name="boolq")
    assert a == E.subsample(rows, 5, mode="random", seed=1234, task_name="boolq")
    assert a != E.subsample(rows, 5, mode="random", seed=1234, task_name="lol_035")


def test_subsampling_more_than_exists_returns_everything():
    rows = [{"i": i} for i in range(3)]
    assert len(E.subsample(rows, 10, mode="random", seed=1, task_name="t")) == 3


def test_the_slice_subsample_is_expressible_as_a_split_for_the_vllm_arm(cfg):
    spec = E.eval_spec(cfg, reg.load_upstream_task(cfg, "boolq"))
    assert E.sliced_dataset_kwargs(spec, 300)["split"] == "validation[:300]"
    assert E.sliced_dataset_kwargs(spec, None) == spec.dataset_kwargs


def test_slicing_an_already_sliced_split_is_refused():
    spec = E.EvalSpec(metric="accuracy", template="{q}", dataset_kwargs={"split": "train[:500]"})
    with pytest.raises(ValueError, match="already sliced"):
        E.sliced_dataset_kwargs(spec, 300)


def test_subsample_of_none_keeps_the_whole_split():
    rows = [{"i": i} for i in range(7)]
    assert E.subsample(rows, None, mode="slice", seed=1, task_name="t") == rows


# ---- scoring -------------------------------------------------------------


def test_accuracy_uses_the_upstream_eval_fn_and_reports_percent(cfg):
    spec = E.eval_spec(cfg, reg.load_upstream_task(cfg, "boolq"))
    score, per_sample = E.score_generations(spec, ["true", "no", "TRUE"], ["True", "True", "True"])
    assert [s["is_correct"] for s in per_sample] == [1, 0, 1]
    assert score == pytest.approx(200 / 3)


def test_exact_match_normalizes_case_and_punctuation():
    spec = E.EvalSpec(metric="exact", template="{q}")
    score, _ = E.score_generations(spec, [" CBA. ", "wrong"], ["cba", "yx"])
    assert score == pytest.approx(50.0)


def test_rouge_scores_are_percentages_and_perfect_on_a_copy():
    spec = E.EvalSpec(metric="rouge", template="{q}")
    score, per_sample = E.score_generations(spec, ["the cat sat"], ["the cat sat"])
    assert score == pytest.approx(100.0)
    assert per_sample[0]["rouge1_fmeasure"] == pytest.approx(1.0)


def test_rouge_of_an_unrelated_answer_is_zero():
    spec = E.EvalSpec(metric="rouge", template="{q}")
    score, _ = E.score_generations(spec, ["completely different words"], ["quantum"])
    assert score == pytest.approx(0.0)


def test_scoring_mismatched_lengths_raises():
    spec = E.EvalSpec(metric="exact", template="{q}")
    with pytest.raises(ValueError):
        E.score_generations(spec, ["a"], ["a", "b"])


def test_the_eager_batch_shrinks_only_where_the_attention_matrix_would_not_fit():
    """A long-prompt task kills an eager sweep at the configured batch, and only under eager.

    The eager kernel materialises [batch, heads, seq, seq] in float32 while flash-attention-2
    never does, so the configured batch is a ceiling that holds for short prompts only. On a
    16 GB V100 gemma-2-2b dies on lol_210 -- median prompt 2814 characters, roughly 700 tokens
    -- at batch 32, allocating 678 MiB to 1.12 GiB inside the softmax, having scored ten
    shorter tasks at that batch without trouble. The silent failure this catches is the
    reverse: shrinking the batch for tasks that never needed it, which would change generations
    that are already on disk.
    """
    from types import SimpleNamespace

    from t2l_analysis.evaluate import eager_batch_size

    eager = SimpleNamespace(attn_implementation="eager")
    flash = SimpleNamespace(attn_implementation="flash_attention_2")

    assert eager_batch_size(eager, 32, 250) == 32
    assert eager_batch_size(eager, 32, 400) == 32
    assert eager_batch_size(eager, 32, 830) < 32
    assert eager_batch_size(eager, 32, 830) >= 1
    assert eager_batch_size(eager, 32, 20000) == 1

    assert eager_batch_size(flash, 32, 830) == 32
    assert eager_batch_size(flash, 32, 20000) == 32
    assert eager_batch_size(eager, 32, 0) == 32
