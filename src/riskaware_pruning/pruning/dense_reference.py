"""Full-precision dense-consistency references.

Before any pruning runs for a model, the dense checkpoint is re-evaluated and
compared against a stored full-precision reference at
`outputs/reports/dense_references/{DATASET}_{MODEL}_{device}.json`. References
are device-specific: a CPU reference must never validate a CUDA run or vice
versa. The rounded values in `outputs/all_model_results.csv` are only used as
a loose advisory cross-check, never as the strict source of truth.

Do not fix a consistency failure by widening these tolerances; fix the source
of nondeterminism (device, CUBLAS_WORKSPACE_CONFIG, stale reference) instead.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from riskaware_pruning.utils.io import read_json, write_json

#: Strict tolerances for full-precision reference comparison. On a fixed
#: device with deterministic kernels the evaluator is exactly reproducible,
#: so these only absorb float accumulation noise, not real drift.
STRICT_RTOL = 1e-7
STRICT_ATOL = 1e-9
#: Advisory tolerance against the rounded training-time CSV row.
CSV_ADVISORY_RTOL = 0.05

REFERENCE_METRIC_KEYS = (
    'mse',
    'mae',
    'directional_accuracy',
    'strategy_sortino_ratio',
    'strategy_max_drawdown',
)


def dense_reference_path(output_root: str | Path, dataset: str, model: str, device: torch.device) -> Path:
    return Path(output_root) / 'reports' / 'dense_references' / f'{dataset}_{model}_{device.type}.json'


def build_dense_reference(
    dense_evaluation: dict[str, Any],
    dataset: str,
    model: str,
    device: torch.device,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path)
    return {
        'dataset': dataset,
        'model': model,
        'device_type': device.type,
        'torch_version': torch.__version__,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'checkpoint_path': str(checkpoint),
        'checkpoint_mtime': checkpoint.stat().st_mtime if checkpoint.exists() else None,
        'checkpoint_size_bytes': checkpoint.stat().st_size if checkpoint.exists() else None,
        'num_test_examples': int(dense_evaluation.get('num_test_examples', 0)),
        'num_test_batches': int(dense_evaluation.get('num_test_batches', 0)),
        'metrics': {key: dense_evaluation.get(key) for key in REFERENCE_METRIC_KEYS},
        'first_20_predictions': list(dense_evaluation.get('first_20_predictions', [])),
    }


def save_dense_reference(path: str | Path, reference: dict[str, Any]) -> None:
    write_json(path, reference)


def load_dense_reference(path: str | Path) -> dict[str, Any] | None:
    reference_path = Path(path)
    return read_json(reference_path) if reference_path.exists() else None


def assert_dense_reference_device_matches(reference: dict[str, Any], device: torch.device) -> None:
    reference_device = str(reference.get('device_type'))
    if reference_device != device.type:
        raise ValueError(
            f'Dense reference was generated on device {reference_device!r} but this run uses '
            f'{device.type!r}. Device-specific references must not be mixed: regenerate them for '
            f'this device with --regenerate_dense_references, or run on {reference_device!r}.'
        )


def _values_close(current: float, reference: float) -> bool:
    if current is None or reference is None:
        return current is None and reference is None
    if math.isnan(current) and math.isnan(reference):
        return True
    return abs(current - reference) <= STRICT_ATOL + STRICT_RTOL * abs(reference)


def check_dense_consistency(dense_evaluation: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    """Return a list of strict-consistency violations (empty means consistent)."""
    issues: list[str] = []
    if int(dense_evaluation.get('num_test_examples', 0)) != int(reference.get('num_test_examples', 0)):
        issues.append(
            f"num_test_examples mismatch: current {dense_evaluation.get('num_test_examples')} "
            f"vs reference {reference.get('num_test_examples')}"
        )
    reference_metrics = reference.get('metrics', {})
    for key in REFERENCE_METRIC_KEYS:
        current = dense_evaluation.get(key)
        expected = reference_metrics.get(key)
        if not _values_close(current, expected):
            issues.append(f'{key} mismatch: current {current!r} vs reference {expected!r}')
    current_predictions = list(dense_evaluation.get('first_20_predictions', []))
    reference_predictions = list(reference.get('first_20_predictions', []))
    if len(current_predictions) != len(reference_predictions):
        issues.append(
            f'first_20_predictions length mismatch: {len(current_predictions)} vs {len(reference_predictions)}'
        )
    else:
        for index, (current, expected) in enumerate(zip(current_predictions, reference_predictions)):
            if not _values_close(current, expected):
                issues.append(f'first_20_predictions[{index}] mismatch: {current!r} vs {expected!r}')
                break
    return issues


def csv_advisory_check(
    dense_evaluation: dict[str, Any],
    dataset: str,
    model: str,
    results_csv: str | Path,
) -> str | None:
    """Loose cross-check against the rounded training-time dense CSV row.

    Returns a warning string on large disagreement, else None. This is
    advisory only (the CSV is rounded and may come from a different device);
    the strict check above is the source of truth.
    """
    csv_path = Path(results_csv)
    if not csv_path.exists():
        return f'advisory: {csv_path} not found; skipped CSV cross-check'
    dense_row: dict[str, str] | None = None
    with csv_path.open('r', encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            if row.get('dataset') == dataset and row.get('model') == model and row.get('method') == 'Dense':
                dense_row = row
                break
    if dense_row is None:
        return f'advisory: no Dense row for {dataset}/{model} in {csv_path.name}; skipped CSV cross-check'
    warnings: list[str] = []
    for key in ('mse', 'mae'):
        try:
            expected = float(dense_row.get(key, 'nan'))
        except ValueError:
            continue
        current = dense_evaluation.get(key)
        if current is None or not math.isfinite(expected):
            continue
        if abs(current - expected) > CSV_ADVISORY_RTOL * abs(expected):
            warnings.append(f'{key} current {current:.6g} vs training-time CSV {expected:.6g}')
    if warnings:
        return 'advisory: dense evaluation deviates >5% from training-time CSV (' + '; '.join(warnings) + ')'
    return None


def explain_dense_consistency_failure(dataset: str, model: str, device: torch.device, issues: list[str]) -> str:
    lines = [
        f'Dense consistency FAILED for {dataset}/{model} on device {device.type!r}:',
        *[f'  - {issue}' for issue in issues],
        'All pruning methods for this model are skipped. To resolve:',
        '  - use --device cpu for final results (deterministic, no extra setup), or',
        '  - regenerate device-specific dense references with the same evaluator and device:',
        '      python run_pruning_from_checkpoints.py --verify_only --regenerate_dense_references '
        f'--device {device.type} --datasets {dataset} --models {model}',
    ]
    if device.type == 'cuda':
        lines.append(
            '  - ensure CUBLAS_WORKSPACE_CONFIG=:4096:8 was exported before Python started; '
            'CUDA dense consistency is not valid without it.'
        )
    return '\n'.join(lines)
