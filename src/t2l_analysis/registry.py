"""Glue: uniform Task view over upstream metadata, the grid, and custom jsonl tasks.

evaluate.py accepts any Task from here regardless of source. Oracle resolution is owned
here (resolve_oracle_dir) -- drivers must not invent their own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import PROJECT_ROOT, Config, vendor_cwd

GRID_PATH = PROJECT_ROOT / "configs" / "grid.yaml"


@dataclass
class Task:
    name: str
    source: str  # "benchmark" | "lol" | "custom"
    descriptions: list[str]
    task_type: str | None = None
    domain: str | None = None
    ds_kwargs: dict | None = None
    prompt_template: str | None = None
    response_field: str | None = None
    system_message: str | None = None
    oracle_dir: Path | None = None
    samples: list[dict] | None = None  # custom tasks only: [{"prompt":..., "answer":...}]


def resolve_oracle_dir(cfg: Config, task_name: str) -> Path | None:
    """Canonical drop point first (assets/oracles/<task_name>), then upstream's own
    discovery over train_outputs/sft/oracle_lora (reused, only finds locally trained
    oracles). None means no oracle -- callers decide whether that is fatal."""
    local = cfg.assets / "oracles" / task_name
    if (local / "adapter_model.safetensors").exists():
        return local
    try:
        with vendor_cwd(cfg):
            from hyper_llm_modulator.utils.lora_formatting import get_target_lora_dirs

            found = get_target_lora_dirs([task_name], cfg.profile.base_model)
        if isinstance(found, dict):
            found = list(found.values())
        if not found:
            return None
        # Upstream globs under vendor_cwd, so what comes back is relative to the vendor root
        # and means nothing to a caller with a different cwd. Worse, peft's load_peft_weights
        # treats a path that does not resolve as an HF REPO ID, so the failure surfaces as
        # HFValidationError("Repo id must be in the form ...") rather than a missing file.
        path = Path(found[0])
        if not path.is_absolute():
            path = cfg.vendor / path
        return path if (path / "adapter_model.safetensors").exists() else None
    except Exception:
        return None


def load_upstream_task(cfg: Config, task_name: str) -> Task:
    with vendor_cwd(cfg):
        from hyper_llm_modulator.utils.task_metadata import get_metadata_for_task

        meta = get_metadata_for_task(task_name)
    return Task(
        name=task_name,
        source="lol" if task_name.startswith("lol_") else "benchmark",
        descriptions=list(meta.get("descriptions", [])),
        ds_kwargs=meta.get("ds_kwargs"),
        prompt_template=meta.get("user_prompt_template"),
        response_field=meta.get("response_field"),
        system_message=meta.get("system_message"),
        oracle_dir=resolve_oracle_dir(cfg, task_name),
    )


def description_owner(cfg: Config | None = None) -> dict[str, str]:
    """description text -> the lol task whose metadata carries it, over the whole pool.

    Read straight off `text-to-lora/tasks/<name>/metadata.yaml` rather than through upstream's
    loader, because it needs every task's descriptions at once and the per-task route would
    enter the vendor cwd 500 times to answer one question.

    Lets a swapped-arm score be traced back to its donor from the ledger alone. Re-deriving the
    derangement instead would be wrong twice over: `level0.swapped_assignment` is a function of
    the WHOLE task list, so any change to the task set re-points every donor, and the swapped
    arm's donors are `sample_descriptions(donor, 3)` while the aligned arm's are
    `sample_descriptions(donor, 6)[:3]`, which coincide for 7 of 69 tasks. The text is the only
    stable key.

    Ownership is unambiguous in fact and asserted here rather than assumed: no description in
    the 99,992-entry pool is carried by two tasks. A collision would mean a donor could not be
    identified, so it raises instead of picking one.
    """
    root = (cfg.vendor if cfg is not None else PROJECT_ROOT / "text-to-lora") / "tasks"
    owner: dict[str, str] = {}
    for path in sorted(Path(root).glob("lol_*/metadata.yaml")):
        name = path.parent.name
        for desc in yaml.safe_load(path.read_text()).get("descriptions") or []:
            if owner.setdefault(desc, name) != name:
                raise ValueError(
                    f"the description {desc[:60]!r}... is carried by both {owner[desc]} and "
                    f"{name}, so a swapped score under it names no single donor"
                )
    return owner


def load_custom_task(cfg: Config, name: str) -> Task:
    meta = yaml.safe_load((cfg.custom_data / f"{name}.yaml").read_text())
    lines = (cfg.custom_data / f"{name}.jsonl").read_text().splitlines()
    samples = [json.loads(line) for line in lines if line.strip()]
    return Task(
        name=name,
        source="custom",
        descriptions=list(meta["descriptions"]),
        task_type=meta.get("task_type"),
        domain=meta.get("domain"),
        samples=samples,
    )


def load_grid(cfg: Config, grid_path: Path | None = None) -> dict[str, list[Task]]:
    """Returns {"<type>/<domain>": [Task, ...]} with grid factors stamped on every Task.

    Audit rule: raises listing ALL empty cells and unloadable tasks -- a partial grid must
    be an explicit decision (edit grid.yaml), never a silent one. That is also why
    scripts/scan_lots_of_loras.py proposes only complete rectangles: a hand-prune that drops
    one cell without dropping its row or column makes the whole grid unloadable.
    """
    grid = yaml.safe_load(Path(grid_path or GRID_PATH).read_text()) or {}
    task_types = grid.get("task_types") or []
    domains = grid.get("domains") or []
    cell_map = grid.get("cells") or {}
    if not task_types or not domains:
        raise ValueError(
            "grid.yaml unfilled (task_types/domains empty) -- run scripts/scan_lots_of_loras.py "
            "and hand-prune before any grid experiment"
        )
    cells: dict[str, list[Task]] = {}
    empty: list[str] = []
    unloadable: list[str] = []
    for t in task_types:
        for d in domains:
            cell = f"{t}/{d}"
            names = cell_map.get(cell) or []
            if not names:
                empty.append(cell)
                continue
            loaded = []
            for n in names:
                try:
                    task = load_upstream_task(cfg, n)
                except Exception as e:
                    unloadable.append(f"{cell}:{n} ({type(e).__name__}: {e})")
                    continue
                task.task_type = t
                task.domain = d
                loaded.append(task)
            cells[cell] = loaded
    problems = []
    if empty:
        problems.append(f"empty cells: {empty}")
    if unloadable:
        problems.append(f"unloadable tasks: {unloadable}")
    if problems:
        raise ValueError(
            "grid audit failed (fill or explicitly drop, never silently skip) -- " + "; ".join(problems)
        )
    return cells


def held_out_tasks(cfg: Config, grid_path: Path | None = None) -> list[Task]:
    grid = yaml.safe_load(Path(grid_path or GRID_PATH).read_text()) or {}
    return [load_upstream_task(cfg, n) for n in grid.get("held_out_ids") or []]


def oracle_peft_config(path: Path):
    """The oracle adapter dir's OWN peft config, so it is applied at its own scaling.

    Upstream trains oracles at r=8 / alpha=16 / rslora, matching the released checkpoint, but
    nothing enforces that for an adapter that arrives from anywhere else -- and a rank mismatch
    crashes on shapes while an alpha mismatch is silent.
    """
    from peft import PeftConfig, get_peft_config

    return get_peft_config(PeftConfig.from_json_file(str(Path(path) / "adapter_config.json")))
