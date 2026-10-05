"""Small IO helpers used by scripts and training code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON file."""
    with Path(path).open('r', encoding='utf-8') as fh:
        return json.load(fh)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting."""
    target = Path(path)
    ensure_dir(target.parent)
    with target.open('w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write('\n')


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a YAML file with stable key order preservation."""
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("write_yaml requires PyYAML to be installed.") from exc
    target = Path(path)
    ensure_dir(target.parent)
    with target.open('w', encoding='utf-8') as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)


def write_npy(path: str | Path, array: Any) -> None:
    """Write a NumPy array."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("write_npy requires numpy to be installed.") from exc
    target = Path(path)
    ensure_dir(target.parent)
    np.save(target, array)
