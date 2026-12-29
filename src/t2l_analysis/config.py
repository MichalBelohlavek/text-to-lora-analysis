"""Mechanics: config loading, path resolution, vendor cwd context.

Upstream has three cwd-relative paths (tasks/, chat_templates/<model>/chat_template.jinja,
train_outputs/sft/oracle_lora), so every upstream call runs inside vendor_cwd().
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Profile:
    name: str
    base_model: str
    t2l_checkpoint: Path
    paper_reference: str


@dataclass(frozen=True)
class Config:
    profile: Profile
    attn_implementation: str
    vendor: Path
    assets: Path
    cache: Path
    results: Path
    custom_data: Path
    eval: dict[str, Any]
    capture: dict[str, Any]
    raw: dict[str, Any]
    device: str = "cpu"
    gates: dict[str, Any] = field(default_factory=dict)
    module_order: list[str] | None = None


def load_config(path: Path | str | None = None, profile: str | None = None) -> Config:
    """Config file resolution: explicit path, then $T2L_CONFIG, then configs/default.yaml.

    The env var exists so the SAME pytest gates and drivers run on a GPU cluster without
    editing a tracked file: the cluster needs device cuda, flash-attention and vLLM enabled, and
    a local edit to default.yaml would either be committed by accident or silently diverge
    from what the results were produced under.
    """
    path = Path(path or os.environ.get("T2L_CONFIG") or PROJECT_ROOT / "configs" / "default.yaml")
    raw = yaml.safe_load(path.read_text())
    name = profile or raw["profile"]
    prof_raw = raw["profiles"][name]
    prof = Profile(
        name=name,
        base_model=prof_raw["base_model"],
        t2l_checkpoint=_abs(prof_raw["t2l_checkpoint"]),
        paper_reference=prof_raw["paper_reference"],
    )
    paths = raw["paths"]
    return Config(
        profile=prof,
        attn_implementation=raw.get("attn_implementation", "flash_attention_2"),
        vendor=_abs(paths["vendor"]),
        assets=_abs(paths["assets"]),
        cache=_abs(paths["cache"]),
        results=_abs(paths["results"]),
        custom_data=_abs(paths["custom_data"]),
        eval=dict(raw["eval"]),
        capture=dict(raw["capture"]),
        raw=raw,
        device=raw.get("device", "cpu"),
        gates=dict(raw.get("gates", {})),
        module_order=raw.get("module_order") or None,
    )


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


@contextmanager
def vendor_cwd(cfg: Config) -> Iterator[Path]:
    prev = Path.cwd()
    os.chdir(cfg.vendor)
    try:
        yield cfg.vendor
    finally:
        os.chdir(prev)
