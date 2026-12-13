"""Utilitas umum: seed, perangkat, JSON, override konfigurasi dari CLI."""
from __future__ import annotations

import ast
import json
import os
import random
from pathlib import Path

import numpy as np

import config as C


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_npy(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def apply_overrides(items: list[str] | None) -> list[str]:
    """Terapkan override 'SECTION.key=value' (atau 'RUN_NAME=value') ke modul config."""
    applied = []
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Override tidak valid: {item!r} (format SECTION.key=value)")
        key, raw = item.split("=", 1)
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        if "." in key:
            # SECTION.key atau bertingkat, mis. BASELINES.patchtst.optim.lr
            sec, *path = key.split(".")
            d = getattr(C, sec, None)
            for k in path[:-1]:
                d = d.get(k) if isinstance(d, dict) else None
            if not isinstance(d, dict) or path[-1] not in d:
                raise SystemExit(f"Kunci config tidak dikenal: {key}")
            d[path[-1]] = value
        else:
            if not hasattr(C, key):
                raise SystemExit(f"Kunci config tidak dikenal: {key}")
            setattr(C, key, value)
        applied.append(f"{key}={value!r}")
    return applied


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
