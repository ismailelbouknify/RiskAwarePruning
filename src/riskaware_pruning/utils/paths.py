"""Canonical output path builders."""

from __future__ import annotations

from pathlib import Path

from riskaware_pruning.utils.io import ensure_dir


def dense_checkpoint_dir(
    root: str | Path,
    dataset: str,
    model: str,
    run_name: str,
) -> Path:
    """Return and create the dense checkpoint directory."""
    return ensure_dir(Path(root) / dataset / model / run_name)


def processed_metadata_path(processed_path: str | Path, dataset: str) -> Path:
    """Return the conventional preprocessing metadata path."""
    path = Path(processed_path)
    return path.with_name(f'{dataset}_metadata.json')
