"""CodeCarbon-based inference energy and CO2 benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from riskaware_pruning.evaluation.evaluate import (
    build_evaluation_loader,
    checkpoint_kind,
    checkpoint_model_config,
    load_model_from_checkpoint,
    make_synthetic_batch,
    resolve_checkpoint_evaluation_settings,
)
from riskaware_pruning.training.trainer import move_batch_to_device
from riskaware_pruning.utils.device import resolve_device
from riskaware_pruning.utils.io import ensure_dir, write_json


def _as_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else resolve_device(device)


def _sync_if_needed(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _emissions_data_to_dict(data: Any) -> dict[str, Any]:
    if data is None:
        return {}
    fields = {}
    for name in (
        'emissions',
        'emissions_rate',
        'cpu_power',
        'gpu_power',
        'ram_power',
        'cpu_energy',
        'gpu_energy',
        'ram_energy',
        'energy_consumed',
        'duration',
    ):
        if hasattr(data, name):
            fields[name] = getattr(data, name)
    return fields


def _build_loader_or_batch(
    payload: dict[str, Any],
    data_path: str | Path | None,
    split: str,
    batch_size: int,
    target_column: str | None,
    lookback: int | None,
    num_workers: int,
    device: torch.device,
) -> tuple[DataLoader | dict[str, Any], dict[str, Any]]:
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
        return loader, {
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


def benchmark_checkpoint_energy(
    checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    model_name: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    num_batches: int = 100,
    num_workers: int = 0,
    device: str | torch.device = 'auto',
    emissions_output_dir: str | Path = 'outputs/metrics/codecarbon',
    output_path: str | Path | None = None,
    strict_load: bool = True,
    use_model_object: bool = True,
) -> dict[str, Any]:
    """Run an inference workload under a CodeCarbon tracker."""
    if num_batches < 1:
        raise ValueError('num_batches must be at least 1')
    try:
        from codecarbon import EmissionsTracker
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError('Install codecarbon to run energy and CO2 benchmarking.') from exc

    resolved_device = _as_device(device)
    model, payload = load_model_from_checkpoint(
        checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    source, input_metadata = _build_loader_or_batch(
        payload,
        data_path=data_path,
        split=split,
        batch_size=batch_size,
        target_column=target_column,
        lookback=lookback,
        num_workers=num_workers,
        device=resolved_device,
    )

    model.eval()
    tracker = EmissionsTracker(
        project_name='risk-aware-pruning-inference',
        output_dir=str(ensure_dir(emissions_output_dir)),
        log_level='error',
    )
    tracker.start()
    processed_batches = 0
    processed_examples = 0
    benchmark_scope = 'fixed_batch'
    with torch.no_grad():
        if isinstance(source, DataLoader):
            benchmark_scope = 'full_split'
            for batch in source:
                device_batch = move_batch_to_device(dict(batch), resolved_device)
                _ = model(device_batch)
                _sync_if_needed(resolved_device)
                processed_batches += 1
                processed_examples += int(device_batch['x'].shape[0])
        else:
            for _ in range(num_batches):
                device_batch = move_batch_to_device(dict(source), resolved_device)
                _ = model(device_batch)
                _sync_if_needed(resolved_device)
                processed_batches += 1
                processed_examples += int(device_batch['x'].shape[0])
    emissions_kg = tracker.stop()
    emissions_data = _emissions_data_to_dict(getattr(tracker, 'final_emissions_data', None))
    energy_kwh = emissions_data.get('energy_consumed')

    metrics: dict[str, Any] = {
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_type': checkpoint_kind(payload),
        'pruning_method': payload.get('pruning_method'),
        'device': str(resolved_device),
        'batch_size': batch_size,
        'num_batches': processed_batches,
        'num_examples': processed_examples,
        'co2_kg': emissions_kg,
        'co2_per_example_kg': (emissions_kg / processed_examples) if emissions_kg is not None and processed_examples else None,
        'energy_kwh': energy_kwh,
        'energy_per_example_kwh': (energy_kwh / processed_examples) if energy_kwh is not None and processed_examples else None,
        'codecarbon': emissions_data,
        'benchmark_scope': benchmark_scope,
        **input_metadata,
    }
    if output_path is not None:
        write_json(output_path, metrics)
    return metrics
