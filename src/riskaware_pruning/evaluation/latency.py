"""Inference latency benchmarking helpers."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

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


MIN_RECOMMENDED_WARMUP = 20
LATENCY_SUSPECT_RELATIVE_TOLERANCE = 0.10


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already-sorted list (numpy 'linear' method)."""
    if not sorted_values:
        return math.nan
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _summarize_latencies(
    latencies_ms: list[float],
    batch_size: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    """Summarize a list of per-forward-pass latencies, median/IQR-first.

    Mean/std are kept too (useful diagnostics) but median/IQR are the primary
    reported statistic: a handful of scheduler-jitter outliers should not move
    the headline number the way they move a mean.
    """
    ordered = sorted(latencies_ms)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    std_ms = math.sqrt(sum((value - mean_ms) ** 2 for value in latencies_ms) / len(latencies_ms))
    median_ms = _quantile(ordered, 0.5)
    q1_ms = _quantile(ordered, 0.25)
    q3_ms = _quantile(ordered, 0.75)
    return {
        'latency_median_ms': median_ms,
        'latency_iqr_ms': q3_ms - q1_ms,
        'latency_q1_ms': q1_ms,
        'latency_q3_ms': q3_ms,
        'latency_mean_ms': mean_ms,
        'latency_std_ms': std_ms,
        'latency_min_ms': ordered[0],
        'latency_max_ms': ordered[-1],
        'latency_total_ms': sum(latencies_ms),
        'latency_per_example_ms': median_ms / batch_size if batch_size else math.nan,
        'warmup': int(warmup),
        'repeats': int(repeats),
        'num_batches': int(repeats),
        'num_examples': int(repeats * batch_size),
        'batch_size': batch_size,
        'device': str(device),
        'benchmark_scope': 'fixed_batch',
    }


def _benchmark_fixed_batch_latency(
    model: nn.Module,
    batch: dict[str, Any],
    device: str | torch.device = 'auto',
    warmup: int = 10,
    repeats: int = 100,
) -> dict[str, Any]:
    """Benchmark repeated forward passes on one fixed batch (single model).

    Kept for standalone single-checkpoint benchmarking; the pruning pipeline uses
    `benchmark_checkpoint_latency_pair` below so dense and pruned are measured
    under an identical, interleaved protocol instead of two separate calls to
    this function minutes apart.
    """
    if repeats < 1:
        raise ValueError('repeats must be at least 1')
    if warmup < MIN_RECOMMENDED_WARMUP:
        import warnings

        warnings.warn(
            f'Latency warmup={warmup} is below the recommended minimum of {MIN_RECOMMENDED_WARMUP} '
            'iterations; measurements may not reflect steady state.',
            RuntimeWarning,
            stacklevel=2,
        )
    resolved_device = _as_device(device)
    was_num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.to(resolved_device)
        model.eval()
        device_batch = move_batch_to_device(dict(batch), resolved_device)

        with torch.no_grad():
            for _ in range(max(0, warmup)):
                _ = model(device_batch)
            _sync_if_needed(resolved_device)

            latencies_ms: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                _ = model(device_batch)
                _sync_if_needed(resolved_device)
                latencies_ms.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(was_num_threads)

    batch_size = int(device_batch['x'].shape[0])
    return _summarize_latencies(latencies_ms, batch_size, warmup, repeats, resolved_device)


def _benchmark_fixed_batch_latency_interleaved(
    model_a: nn.Module,
    model_b: nn.Module,
    batch: dict[str, Any],
    device: str | torch.device = 'auto',
    warmup: int = MIN_RECOMMENDED_WARMUP,
    repeats: int = 100,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark two models on the identical fixed batch, timed interleaved.

    Interleaving (measure A, then B, then A, then B, ...) means any drift in
    thermal state, scheduler contention, or cache warmth over the course of the
    benchmark affects both models' distributions symmetrically, rather than
    biasing whichever model happens to be measured first or last. A single
    fixed batch is reused for both models -- masking-based pruning never changes
    tensor shapes, so this is a fair like-for-like input in every case.
    """
    if repeats < 1:
        raise ValueError('repeats must be at least 1')
    if warmup < MIN_RECOMMENDED_WARMUP:
        import warnings

        warnings.warn(
            f'Latency warmup={warmup} is below the recommended minimum of {MIN_RECOMMENDED_WARMUP} '
            'iterations; measurements may not reflect steady state.',
            RuntimeWarning,
            stacklevel=2,
        )
    resolved_device = _as_device(device)
    was_num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model_a.to(resolved_device)
        model_a.eval()
        model_b.to(resolved_device)
        model_b.eval()
        device_batch = move_batch_to_device(dict(batch), resolved_device)

        with torch.no_grad():
            for _ in range(max(0, warmup)):
                _ = model_a(device_batch)
                _ = model_b(device_batch)
            _sync_if_needed(resolved_device)

            latencies_a: list[float] = []
            latencies_b: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                _ = model_a(device_batch)
                _sync_if_needed(resolved_device)
                latencies_a.append((time.perf_counter() - start) * 1000.0)

                start = time.perf_counter()
                _ = model_b(device_batch)
                _sync_if_needed(resolved_device)
                latencies_b.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(was_num_threads)

    batch_size = int(device_batch['x'].shape[0])
    return (
        _summarize_latencies(latencies_a, batch_size, warmup, repeats, resolved_device),
        _summarize_latencies(latencies_b, batch_size, warmup, repeats, resolved_device),
    )


def _benchmark_input_from_checkpoint(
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


def benchmark_checkpoint_latency(
    checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    model_name: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    warmup: int = MIN_RECOMMENDED_WARMUP,
    repeats: int = 100,
    num_workers: int = 0,
    device: str | torch.device = 'auto',
    output_path: str | Path | None = None,
    strict_load: bool = True,
    use_model_object: bool = True,
) -> dict[str, Any]:
    """Benchmark inference latency for a dense or pruned checkpoint."""
    resolved_device = _as_device(device)
    model, payload = load_model_from_checkpoint(
        checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    batch, input_metadata = _benchmark_input_from_checkpoint(
        payload,
        data_path=data_path,
        split=split,
        batch_size=batch_size,
        target_column=target_column,
        lookback=lookback,
        num_workers=num_workers,
        device=resolved_device,
    )
    metrics = _benchmark_fixed_batch_latency(model, batch, device=resolved_device, warmup=warmup, repeats=repeats)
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


def benchmark_checkpoint_latency_pair(
    dense_checkpoint_path: str | Path,
    pruned_checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    model_name: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    warmup: int = MIN_RECOMMENDED_WARMUP,
    repeats: int = 100,
    num_workers: int = 0,
    device: str | torch.device = 'auto',
    strict_load: bool = True,
    use_model_object: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark a dense checkpoint and its pruned counterpart under one identical,
    interleaved protocol (single process, single thread, shared input batch).

    This is the fix for the latency harness bug documented in docs/audit_phase0.md
    Q3: measuring dense and pruned separately (potentially minutes apart, with no
    thread pinning and warmup=1) produced latency deltas of up to +140% for methods
    that only zero weights in place and cannot physically change a forward pass's
    cost. Returns `(dense_metrics, pruned_metrics)`, both carrying a shared
    `latency_measurement_suspect` flag: True when the median latencies differ by
    more than `LATENCY_SUSPECT_RELATIVE_TOLERANCE` (10%), which -- for a masking
    method with unchanged tensor shapes -- indicates the *measurement*, not the
    model, is suspect.
    """
    resolved_device = _as_device(device)
    dense_model, dense_payload = load_model_from_checkpoint(
        dense_checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    pruned_model, pruned_payload = load_model_from_checkpoint(
        pruned_checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    batch, input_metadata = _benchmark_input_from_checkpoint(
        dense_payload,
        data_path=data_path,
        split=split,
        batch_size=batch_size,
        target_column=target_column,
        lookback=lookback,
        num_workers=num_workers,
        device=resolved_device,
    )
    dense_metrics, pruned_metrics = _benchmark_fixed_batch_latency_interleaved(
        dense_model, pruned_model, batch, device=resolved_device, warmup=warmup, repeats=repeats
    )

    dense_median = dense_metrics.get('latency_median_ms')
    pruned_median = pruned_metrics.get('latency_median_ms')
    if dense_median:
        median_ratio = pruned_median / dense_median
        suspect = bool(abs(median_ratio - 1.0) > LATENCY_SUSPECT_RELATIVE_TOLERANCE)
    else:
        median_ratio = math.nan
        suspect = True

    shared = {
        'latency_median_ratio_pruned_over_dense': median_ratio,
        'latency_measurement_suspect': suspect,
        'latency_measurement_protocol': 'single_process_single_thread_interleaved_shared_batch',
        **input_metadata,
    }
    dense_metrics.update(
        {'checkpoint_path': str(dense_checkpoint_path), 'checkpoint_type': checkpoint_kind(dense_payload),
         'pruning_method': dense_payload.get('pruning_method'), **shared}
    )
    pruned_metrics.update(
        {'checkpoint_path': str(pruned_checkpoint_path), 'checkpoint_type': checkpoint_kind(pruned_payload),
         'pruning_method': pruned_payload.get('pruning_method'), **shared}
    )
    return dense_metrics, pruned_metrics
