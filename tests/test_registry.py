"""Registry tests against the real upstream tasks/ metadata (no model, no network)."""

import dataclasses
import json

import pytest
import yaml

from t2l_analysis import registry as reg


def test_benchmark_task_carries_descriptions_and_prompt_contract(cfg):
    task = reg.load_upstream_task(cfg, "boolq")
    assert task.source == "benchmark"
    assert len(task.descriptions) > 3
    assert "{passage}" in task.prompt_template and "{question}" in task.prompt_template
    assert task.response_field == "answer"
    assert task.ds_kwargs["path"] == "google/boolq"


def test_lol_task_is_tagged_lol_and_points_at_its_lots_of_loras_dataset(cfg):
    task = reg.load_upstream_task(cfg, "lol_035")
    assert task.source == "lol"
    assert task.ds_kwargs["path"].startswith("Lots-of-LoRAs/task035_")
    assert task.prompt_template == "{task_def}\n\n{problem}"


def test_an_unknown_task_raises_rather_than_returning_an_empty_task(cfg):
    with pytest.raises(Exception):
        reg.load_upstream_task(cfg, "definitely_not_a_task")


def test_upstream_calls_leave_the_working_directory_where_they_found_it(cfg):
    from pathlib import Path

    before = Path.cwd()
    reg.load_upstream_task(cfg, "boolq")
    assert Path.cwd() == before


def test_every_held_out_id_in_the_grid_resolves(cfg):
    tasks = reg.held_out_tasks(cfg)
    assert len(tasks) == 11
    assert all(t.descriptions for t in tasks)


def test_custom_task_loads_prompts_and_answers_from_jsonl(cfg, tmp_path):
    (tmp_path / "invented_facts.yaml").write_text(
        yaml.safe_dump({"descriptions": ["Answer questions about the Zorblatt scale."],
                        "task_type": "fact_qa", "domain": "invented"})
    )
    (tmp_path / "invented_facts.jsonl").write_text(
        "\n".join(json.dumps(s) for s in [
            {"prompt": "What unit does the Zorblatt scale use?", "answer": "quorn"},
            {"prompt": "Who defined the Zorblatt scale?", "answer": "Mira Vex"},
        ])
    )
    task = reg.load_custom_task(dataclasses.replace(cfg, custom_data=tmp_path), "invented_facts")
    assert task.source == "custom"
    assert task.task_type == "fact_qa" and task.domain == "invented"
    assert [s["answer"] for s in task.samples] == ["quorn", "Mira Vex"]


def test_a_grid_with_empty_factors_refuses_to_load(cfg, tmp_path):
    empty = tmp_path / "grid.yaml"
    empty.write_text(yaml.safe_dump({"task_types": [], "domains": [], "cells": {}}))
    with pytest.raises(ValueError, match="unfilled"):
        reg.load_grid(cfg, empty)


def test_the_committed_grid_itself_passes_the_audit(cfg):
    """The file every experiment will actually load -- a hand-prune that drops a cell or
    renames a key has to fail here, not in the middle of a sweep."""
    cells = reg.load_grid(cfg)
    assert len(cells) == 15
    assert sum(len(tasks) for tasks in cells.values()) == 58
    assert all(task.task_type and task.domain for tasks in cells.values() for task in tasks)


def test_a_filled_grid_stamps_its_factors_on_every_task(cfg, tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump({
        "task_types": ["question_answering"],
        "domains": ["general"],
        "cells": {"question_answering/general": ["boolq", "lol_035"]},
    }))
    cells = reg.load_grid(cfg, path)
    assert list(cells) == ["question_answering/general"]
    assert [t.name for t in cells["question_answering/general"]] == ["boolq", "lol_035"]
    assert all(t.task_type == "question_answering" and t.domain == "general"
               for t in cells["question_answering/general"])


def test_an_empty_cell_fails_the_audit_and_is_named_in_the_error(cfg, tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump({
        "task_types": ["qa"], "domains": ["a", "b"],
        "cells": {"qa/a": ["boolq"]},
    }))
    with pytest.raises(ValueError, match=r"empty cells.*qa/b"):
        reg.load_grid(cfg, path)


def test_an_unloadable_task_fails_the_audit_and_is_named_in_the_error(cfg, tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump({
        "task_types": ["qa"], "domains": ["a"],
        "cells": {"qa/a": ["boolq", "not_a_task"]},
    }))
    with pytest.raises(ValueError, match="unloadable tasks.*not_a_task"):
        reg.load_grid(cfg, path)


def test_missing_oracles_resolve_to_none_rather_than_raising(cfg):
    assert reg.resolve_oracle_dir(cfg, "lol_035") is None


def test_an_oracle_dir_found_through_upstreams_glob_is_absolute_and_real(cfg, tmp_path,
                                                                        monkeypatch):
    """Upstream globs under vendor_cwd, so it returns a vendor-relative path. Handing that to
    peft's load_peft_weights does not raise "no such file" -- peft treats an unresolvable path
    as an HF repo id and raises HFValidationError, which reads like a network problem."""
    import dataclasses

    from t2l_analysis import registry as reg

    vendor = tmp_path / "vendor"
    (vendor / "train_outputs" / "oracle").mkdir(parents=True)
    (vendor / "train_outputs" / "oracle" / "adapter_model.safetensors").write_bytes(b"")
    local = dataclasses.replace(cfg, vendor=vendor, assets=tmp_path / "empty")

    monkeypatch.setattr(reg, "vendor_cwd", lambda c: __import__("contextlib").nullcontext())
    import sys
    import types

    mod = types.ModuleType("hyper_llm_modulator.utils.lora_formatting")
    mod.get_target_lora_dirs = lambda names, model: ["train_outputs/oracle"]
    monkeypatch.setitem(sys.modules, "hyper_llm_modulator.utils.lora_formatting", mod)

    found = reg.resolve_oracle_dir(local, "whatever")
    assert found is not None and found.is_absolute()
    assert (found / "adapter_model.safetensors").exists()


def test_a_glob_hit_without_an_actual_adapter_is_not_returned(cfg, tmp_path, monkeypatch):
    import dataclasses
    import sys
    import types

    from t2l_analysis import registry as reg

    vendor = tmp_path / "vendor"
    (vendor / "train_outputs" / "empty_run").mkdir(parents=True)
    local = dataclasses.replace(cfg, vendor=vendor, assets=tmp_path / "none")
    monkeypatch.setattr(reg, "vendor_cwd", lambda c: __import__("contextlib").nullcontext())
    mod = types.ModuleType("hyper_llm_modulator.utils.lora_formatting")
    mod.get_target_lora_dirs = lambda names, model: ["train_outputs/empty_run"]
    monkeypatch.setitem(sys.modules, "hyper_llm_modulator.utils.lora_formatting", mod)

    assert reg.resolve_oracle_dir(local, "whatever") is None
