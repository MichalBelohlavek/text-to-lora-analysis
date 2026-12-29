"""Mechanics: content-keyed disk cache under results/cache/.

Keys are (kind, key-dict) -> sha256 of a canonical encoding (dicts sorted, sets ordered,
arrays digested by dtype/shape/bytes -- unknown types raise instead of degrading to str).
Tensor payloads are safetensors files (flat {str: Tensor}, lazy per-tensor reads), tables
are parquet with a key sidecar. The requested key is stored with every artifact and
validated on load, so a hash collision or an encoding change surfaces as an error, never
as a silently wrong artifact. All writes go through tmp + os.replace so interrupted runs
cannot poison an entry.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .config import Config

if TYPE_CHECKING:
    import pandas as pd


def canonical_key(key: Any) -> str:
    return json.dumps(_canon(key), sort_keys=True, separators=(",", ":"))


def _canon(x: Any) -> Any:
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return f"f:{x!r}"
    if isinstance(x, bytes):
        return "b:" + hashlib.sha256(x).hexdigest()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(json.dumps(_canon(v), sort_keys=True) for v in x)
    digest = _array_digest(x)
    if digest is not None:
        return digest
    raise TypeError(f"cache-key component of type {type(x).__name__} has no canonical encoding -- add one explicitly")


def _array_digest(x: Any) -> str | None:
    try:
        import numpy as np

        if isinstance(x, np.ndarray):
            buf = np.ascontiguousarray(x)
            return f"nd:{buf.dtype}:{buf.shape}:" + hashlib.sha256(buf.tobytes()).hexdigest()
    except ImportError:
        pass
    try:
        import torch

        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            try:
                buf = t.numpy()
            except TypeError:
                buf = t.to(torch.float32).numpy()  # bf16 etc. -- exact upcast, dtype recorded below
            return f"pt:{x.dtype}:{tuple(t.shape)}:" + hashlib.sha256(buf.tobytes()).hexdigest()
    except ImportError:
        pass
    return None


def _entry(cfg: Config, kind: str, key: dict[str, Any], suffix: str, create: bool) -> tuple[str, Path]:
    canon = canonical_key(key)
    digest = hashlib.sha256(canon.encode()).hexdigest()[:16]
    d = cfg.cache / kind
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return canon, d / f"{digest}{suffix}"


def _replace_write(path: Path, write_fn: Callable[[Path], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def save_tensors(cfg: Config, kind: str, key: dict[str, Any], tensors: dict[str, Any]) -> Path:
    """tensors must be FLAT {str: Tensor} -- '/'-join nested names ("adapters/12/q_proj/A")."""
    from safetensors.torch import save_file

    canon, p = _entry(cfg, kind, key, ".safetensors", create=True)
    payload = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    _replace_write(p, lambda tmp: save_file(payload, str(tmp), metadata={"key": canon}))
    return p


def load_tensors(cfg: Config, kind: str, key: dict[str, Any],
                 names: Iterable[str] | None = None) -> dict[str, Any] | None:
    """names selects a subset without deserializing the rest (lazy per-tensor reads)."""
    from safetensors import safe_open

    canon, p = _entry(cfg, kind, key, ".safetensors", create=False)
    if not p.exists():
        return None
    with safe_open(str(p), framework="pt", device="cpu") as f:
        stored = (f.metadata() or {}).get("key")
        if stored != canon:
            raise RuntimeError(f"cache key mismatch for {p} -- hash collision or stale key encoding, delete the entry")
        wanted = list(f.keys()) if names is None else list(names)
        return {k: f.get_tensor(k) for k in wanted}


def save_table(cfg: Config, kind: str, key: dict[str, Any], df: "pd.DataFrame") -> Path:
    canon, p = _entry(cfg, kind, key, ".parquet", create=True)
    # Sidecar first: data must never exist without its key (crash between the two writes
    # then leaves only the harmless sidecar, and load_table returns None).
    _replace_write(p.with_suffix(".key.json"), lambda tmp: tmp.write_text(canon))
    _replace_write(p, lambda tmp: df.to_parquet(tmp))
    return p


def load_table(cfg: Config, kind: str, key: dict[str, Any]) -> "pd.DataFrame | None":
    import pandas as pd

    canon, p = _entry(cfg, kind, key, ".parquet", create=False)
    if not p.exists():
        return None
    sidecar = p.with_suffix(".key.json")
    if not sidecar.exists() or sidecar.read_text() != canon:
        raise RuntimeError(f"cache key mismatch for {p} -- hash collision or stale key encoding, delete the entry")
    return pd.read_parquet(p)
