"""Checkpoint save/load helpers for dense and later pruned models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from riskaware_pruning.utils.io import ensure_dir, read_json, write_json, write_yaml


def _wrapper_diagnostics(model: nn.Module) -> dict[str, Any] | None:
    getter = getattr(model, 'get_wrapper_diagnostics', None)
    if callable(getter):
        diagnostics = getter()
        if diagnostics:
            return diagnostics
    return None


def save_dense_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_validation_metric: float,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    metrics: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    scaler_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a dense checkpoint and sidecar config/metrics/metadata files."""
    out_dir = ensure_dir(checkpoint_dir)
    payload: dict[str, Any] = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'epoch': int(epoch),
        'best_validation_metric': float(best_validation_metric),
        'model_config': model_config,
        'config': run_config,
        'scaler_metadata': scaler_metadata,
        'dataset_metadata': metadata or {},
        'metrics': metrics,
    }
    checkpoint_path = out_dir / 'model.pt'
    torch.save(payload, checkpoint_path)
    write_yaml(out_dir / 'config.yaml', run_config)
    write_yaml(out_dir / 'resolved_runtime_config.yaml', run_config)
    write_json(out_dir / 'metrics_dense.json', metrics)
    write_json(
        out_dir / 'metadata.json',
        {
            'checkpoint_type': 'dense',
            'epoch': int(epoch),
            'best_validation_metric': float(best_validation_metric),
            'dataset_metadata': metadata or {},
            'scaler_metadata': scaler_metadata,
            'model': {
                'name': run_config.get('model', {}).get('name', model_config.get('name')),
                'config': run_config.get('model', {}).get('config'),
                'resolved_config': model_config,
                'wrapper_diagnostics': _wrapper_diagnostics(model),
            },
            'runtime_config_path': 'resolved_runtime_config.yaml',
        },
    )
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = 'cpu',
    weights_only: bool = False,
) -> dict[str, Any]:
    """Load a torch checkpoint payload, including optional pruned model objects."""
    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_sidecar_metadata(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Load metadata.json if present."""
    path = Path(checkpoint_dir) / 'metadata.json'
    return read_json(path) if path.exists() else {}
