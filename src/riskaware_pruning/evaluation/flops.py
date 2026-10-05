"""Inference FLOPs benchmarking helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from riskaware_pruning.evaluation.evaluate import (
    build_evaluation_loader,
    checkpoint_kind,
    checkpoint_model_config,
    first_batch,
    load_model_from_checkpoint,
    make_synthetic_batch,
    resolve_checkpoint_evaluation_settings,
)
from riskaware_pruning.training.trainer import move_batch_to_device
from riskaware_pruning.utils.device import resolve_device
from riskaware_pruning.utils.io import write_json


def _as_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else resolve_device(device)


def _sync_if_needed(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _build_batch_from_checkpoint(
    payload: dict[str, Any],
    data_path: str | Path | None,
    split: str,
    batch_size: int,
    target_column: str | None,
    lookback: int | None,
    num_workers: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    loader_settings = resolve_checkpoint_evaluation_settings(
        payload,
        data_path=data_path,
        target_column=target_column,
        lookback=lookback,
        require_data_path=False,
    )
    settings = loader_settings['data_settings']
    resolved_data_path = settings.get('data_path')
    if resolved_data_path and Path(resolved_data_path).exists():
        loader, dataset_spec = build_evaluation_loader(
            resolved_data_path,
            target_column=settings['target_column'],
            lookback=settings['lookback'],
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            feature_columns=loader_settings['feature_columns'],
            window_config=loader_settings['window_config'],
        )
        return dict(first_batch(loader)), {
            'input_source': 'processed_data',
            'data_path': resolved_data_path,
            'split': split,
            'feature_columns': dataset_spec.feature_columns,
            'window_config': loader_settings['window_config'],
            'loader_alignment': 'matched_dense_evaluation',
        }
    return make_synthetic_batch(checkpoint_model_config(payload), batch_size=batch_size, device=device), {
        'input_source': 'synthetic',
        'data_path': resolved_data_path,
        'split': split,
    }


def _benchmark_batch_flops(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: str | torch.device = 'auto',
) -> dict[str, Any]:
    resolved_device = _as_device(device)
    model.to(resolved_device)
    model.eval()
    device_batch = move_batch_to_device(dict(batch), resolved_device)

    activities = [ProfilerActivity.CPU]
    if resolved_device.type == 'cuda':
        activities.append(ProfilerActivity.CUDA)

    with torch.no_grad():
        with profile(activities=activities, record_shapes=False, with_flops=True) as prof:
            _ = model(device_batch)
            _sync_if_needed(resolved_device)

    total_flops = float(sum(float(event.flops) for event in prof.key_averages() if getattr(event, 'flops', 0)))
    if total_flops <= 0.0:
        raise ValueError('PyTorch profiler did not report FLOPs for this model forward pass.')
    batch_size = int(device_batch['x'].shape[0])
    return {
        'flops_total': total_flops,
        'flops_per_example': total_flops / batch_size if batch_size else None,
        'macs_total': total_flops / 2.0,
        'macs_per_example': (total_flops / 2.0) / batch_size if batch_size else None,
        'batch_size': batch_size,
        'device': str(resolved_device),
        'benchmark_scope': 'fixed_batch',
    }


def benchmark_checkpoint_flops(
    checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    model_name: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    device: str | torch.device = 'auto',
    output_path: str | Path | None = None,
    strict_load: bool = True,
    use_model_object: bool = True,
) -> dict[str, Any]:
    resolved_device = _as_device(device)
    model, payload = load_model_from_checkpoint(
        checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    batch, input_metadata = _build_batch_from_checkpoint(
        payload,
        data_path=data_path,
        split=split,
        batch_size=batch_size,
        target_column=target_column,
        lookback=lookback,
        num_workers=num_workers,
        device=resolved_device,
    )
    metrics = _benchmark_batch_flops(model, batch, device=resolved_device)
    metrics.update(
        {
            'checkpoint_path': str(checkpoint_path),
            'checkpoint_type': checkpoint_kind(payload),
            'pruning_method': payload.get('pruning_method'),
            **input_metadata,
        }
    )
    if output_path is not None:
        write_json(output_path, metrics)
    return metrics
