#!/usr/bin/env python
"""Train all dense forecasting models across all configured datasets in one run."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import DATASETS, MODELS, RESULT_FIELDNAMES  # noqa: E402
from riskaware_pruning.study import _format_value  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / 'configs' / 'experiment' / 'default.yaml'
DEFAULT_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
OUTPUT_PLACEHOLDER_DIRS = (
    'checkpoints',
    'tslib_dense',
    'pruned_checkpoints',
    'metrics',
    'reports',
)


@dataclass
class RunResult:
    dataset: str
    model: str
    status: str
    checkpoint_path: Path | None
    log_path: Path
    raw_csv_path: Path | None
    global_csv_path: Path | None
    row: dict[str, Any] | None
    error: str | None = None
    warnings: list[str] | None = None


@dataclass(frozen=True)
class ObjectiveSettings:
    training_target_column: str
    objective_target_column: str
    horizon: int


@dataclass(frozen=True)
class EvaluationArtifacts:
    metrics: dict[str, Any]
    predictions_model_space: Any
    targets_model_space: Any
    predictions_raw: Any
    targets_raw: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2021)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--restore_best_checkpoint_before_test', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--continue_on_error', action='store_true')
    parser.add_argument('--smoke_test', action='store_true')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--tslib_root', default=str(DEFAULT_TSLIB_ROOT))
    parser.add_argument('--output_root', default='outputs')
    parser.add_argument(
        '--model_config_dir',
        default=str(PROJECT_ROOT / 'configs' / 'model'),
        help='Directory of {model_key}.yaml model configs (default: configs/model). '
        'Used for the size-matched train-small baselines; the training protocol is unchanged.',
    )
    parser.add_argument('--worker', action='store_true', help='Internal: run one dataset/model experiment without resetting outputs.')
    parser.add_argument('--models', nargs='+', default=None, help='Optional subset of model keys to train.')
    parser.add_argument('--model', action='append', default=None, help='Optional singular alias for one model selection.')
    parser.add_argument('--datasets', nargs='+', default=None, help='Optional subset of dataset keys to train.')
    parser.add_argument('--dataset', action='append', default=None, help='Optional singular alias for one dataset selection.')
    args = parser.parse_args()
    if args.model:
        args.models = [*(args.models or []), *args.model]
    if args.dataset:
        args.datasets = [*(args.datasets or []), *args.dataset]
    return args


def _ensure_tslib_root_on_path(tslib_root: str | Path) -> None:
    resolved = Path(tslib_root).resolve()
    if resolved.exists() and str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))


def _touch_placeholder(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / '.gitkeep').touch(exist_ok=True)


def _prepare_output_layout(outputs_dir: Path) -> dict[str, Path]:
    raw_dir = outputs_dir / 'raw'
    checkpoints_dir = outputs_dir / 'checkpoints'
    logs_dir = outputs_dir / 'logs'
    metrics_dir = outputs_dir / 'metrics'
    smoke_dir = outputs_dir / 'smoke_data'
    artifact_dir = checkpoints_dir / '_artifacts'
    tslib_dense_dir = outputs_dir / 'tslib_dense'
    pruned_checkpoints_dir = outputs_dir / 'pruned_checkpoints'
    reports_dir = outputs_dir / 'reports'
    for path in (raw_dir, checkpoints_dir, logs_dir, metrics_dir, smoke_dir, artifact_dir):
        path.mkdir(parents=True, exist_ok=True)
    for relative in OUTPUT_PLACEHOLDER_DIRS:
        _touch_placeholder(outputs_dir / relative)
    return {
        'output_root': outputs_dir,
        'raw_dir': raw_dir,
        'checkpoints_dir': checkpoints_dir,
        'logs_dir': logs_dir,
        'metrics_dir': metrics_dir,
        'smoke_dir': smoke_dir,
        'artifact_dir': artifact_dir,
        'tslib_dense_dir': tslib_dense_dir,
        'pruned_checkpoints_dir': pruned_checkpoints_dir,
        'reports_dir': reports_dir,
        'global_csv': outputs_dir / 'all_model_results.csv',
    }


def _existing_outputs(output_root: str | Path) -> dict[str, Path]:
    outputs_dir = Path(output_root).resolve()
    return _prepare_output_layout(outputs_dir)


def _nan() -> float:
    return float('nan')


def _to_float(value: Any) -> float:
    if value in (None, ''):
        return _nan()
    try:
        return float(value)
    except (TypeError, ValueError):
        return _nan()


#: Fields identifying a logical result row. A saved row whose key matches an
#: existing row replaces it in place instead of appending a duplicate -- this is
#: what keeps e.g. NaiveLastReturn to one row per dataset/seed/split even though
#: `_build_naive_baseline_rows` recomputes it once per model trained.
_ROW_KEY_FIELDS = ('dataset', 'model', 'method', 'pruning_rate', 'seed', 'split')


@contextmanager
def _locked_csv(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+', encoding='utf-8') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class ExperimentResultStore:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.global_csv = output_root / 'all_model_results.csv'
        self.raw_dir = output_root / 'raw'
        self._lock_path = self.global_csv.with_suffix(f'{self.global_csv.suffix}.lock')

    @staticmethod
    def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
        return {field: row.get(field) for field in RESULT_FIELDNAMES}

    @staticmethod
    def _row_key(row: dict[str, Any]) -> tuple[str, ...]:
        # Values loaded back from CSV are always strings (via csv.DictReader), while
        # freshly built rows carry native int/float types. Formatting both sides
        # through the same _format_value() before comparing is what makes an
        # on-disk row and a newly computed row with the same logical identity
        # compare equal -- comparing raw values directly (e.g. int 42 vs str '42')
        # silently fails and was the cause of duplicate NaiveLastReturn rows.
        return tuple(_format_value(row.get(field)).strip() for field in _ROW_KEY_FIELDS)

    def _read_rows(self) -> list[dict[str, Any]]:
        if not self.global_csv.exists():
            return []
        with self.global_csv.open('r', encoding='utf-8', newline='') as fh:
            return [self._normalize_row(dict(row)) for row in csv.DictReader(fh)]

    def _upsert(self, existing_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_key: dict[tuple[str, ...], dict[str, Any]] = {}
        order: list[tuple[str, ...]] = []
        for row in (*existing_rows, *new_rows):
            key = self._row_key(row)
            if key not in by_key:
                order.append(key)
            by_key[key] = row
        return [by_key[key] for key in order]

    def save_experiment_results(
        self,
        row: dict[str, Any],
        *,
        extra_global_rows: list[dict[str, Any]] | None = None,
    ) -> tuple[Path, Path]:
        normalized = self._normalize_row(row)
        raw_csv = self.raw_dir / f"{normalized['dataset']}_{normalized['model']}_raw.csv"
        self._write_csv(raw_csv, [normalized])
        new_rows = [normalized, *(self._normalize_row(extra) for extra in extra_global_rows or [])]
        # Re-read and merge under a file lock: each dataset/model pair is trained in
        # its own worker subprocess, so the global CSV is shared, read-modify-write
        # state across sibling processes, not just across reruns.
        with _locked_csv(self._lock_path):
            merged_rows = self._upsert(self._read_rows(), new_rows)
            self._write_csv(self.global_csv, merged_rows)
        return raw_csv, self.global_csv

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f'.{path.name}.tmp')
        with tmp_path.open('w', encoding='utf-8', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDNAMES)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: _format_value(row.get(field)) for field in RESULT_FIELDNAMES})
        tmp_path.replace(path)


def _load_experiment_config(config_path: str | Path) -> dict[str, Any]:
    from riskaware_pruning.utils.config import deep_update, load_yaml

    experiment_config = load_yaml(config_path)
    data_config_path = experiment_config.get('data', {}).get('config')
    data_defaults = load_yaml(data_config_path) if data_config_path else {}
    merged_data = deep_update(data_defaults, dict(experiment_config.get('data', {})))
    merged = dict(experiment_config)
    merged['data'] = merged_data
    return merged


def _build_smoke_subset(frame: 'pd.DataFrame', lookback: int, horizon: int) -> 'pd.DataFrame':
    import pandas as pd
    split_column = 'split'
    required_counts = {
        'train': max(lookback + horizon + 64, 160),
        'val': max(lookback + horizon + 32, 128),
        'test': max(lookback + horizon + 32, 128),
    }
    if split_column in frame.columns:
        parts: list[pd.DataFrame] = []
        split_series = frame[split_column].astype(str).str.lower()
        for split_name, count in required_counts.items():
            split_frame = frame.loc[split_series == split_name].copy()
            if len(split_frame) < lookback + horizon:
                raise ValueError(
                    f'Smoke-test subset cannot be created: split {split_name!r} has only {len(split_frame)} rows.'
                )
            take = min(len(split_frame), count)
            parts.append(split_frame.head(take).copy())
        return pd.concat(parts, ignore_index=True)

    total_required = sum(required_counts.values())
    if len(frame) < max(total_required, lookback + horizon):
        raise ValueError(f'Smoke-test subset cannot be created from only {len(frame)} rows.')
    return frame.head(total_required).copy()


def _resolve_training_config(experiment_config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    training = dict(experiment_config.get('training', {}))
    if args.epochs is not None:
        training['epochs'] = args.epochs
    if args.batch_size is not None:
        training['batch_size'] = args.batch_size
    if args.num_workers is not None:
        training['num_workers'] = args.num_workers
    if args.patience is not None:
        training['patience'] = args.patience
    if args.restore_best_checkpoint_before_test is not None:
        training['restore_best_checkpoint_before_test'] = args.restore_best_checkpoint_before_test
    if args.smoke_test:
        training['num_workers'] = 0
    training.setdefault('patience', 10)
    training.setdefault('restore_best_checkpoint_before_test', True)
    return training


def _selected_items(requested: list[str] | None, available: list[tuple[str, str]], kind: str) -> list[tuple[str, str]]:
    if not requested:
        return list(available)
    requested_keys = {value.strip().lower() for value in requested}
    selected = [item for item in available if item[1].lower() in requested_keys or item[0].lower() in requested_keys]
    if not selected:
        raise ValueError(f'No {kind} matched {sorted(requested_keys)}.')
    missing = requested_keys.difference({item[1].lower() for item in selected}).difference({item[0].lower() for item in selected})
    if missing:
        raise ValueError(f'Unknown {kind}: {sorted(missing)}')
    return selected


def _objective_settings(experiment_config: dict[str, Any]) -> ObjectiveSettings:
    from riskaware_pruning.data.schema import LOG_RETURN_COLUMN, target_column_for_horizon

    data_config = dict(experiment_config.get('data', {}))
    target_config = dict(data_config.get('target', {}))
    horizon = int(target_config.get('horizon', data_config.get('horizon', 5)))
    objective_target_column = str(
        data_config.get('target_column')
        or target_config.get('column')
        or target_column_for_horizon(horizon)
    )
    return ObjectiveSettings(
        training_target_column=LOG_RETURN_COLUMN,
        objective_target_column=objective_target_column,
        horizon=horizon,
    )


def _tslib_objective_model_config(model_config: dict[str, Any], horizon: int) -> dict[str, Any]:
    from riskaware_pruning.utils.config import deep_update

    internal_pred_len = 8 if str(model_config.get('name', '')).lower() == 'multipatchformer' else int(horizon)
    resolved = deep_update(
        model_config,
        {
            'prediction_length': internal_pred_len,
            'pred_len': internal_pred_len,
            'output_dim': 1,
            'tslib_c_out': 'enc_in',
            'aggregate_output': 'sum',
            'aggregate_steps': int(horizon),
            'features': 'MS',
            'tslib': {
                **dict(model_config.get('tslib', {})),
                'features': 'MS',
            },
        },
    )
    resolved.pop('output_head', None)
    return resolved


def _maybe_smoke_data_path(
    *,
    dataset_display: str,
    dataset_key: str,
    experiment_config: dict[str, Any],
    outputs: dict[str, Path],
    lookback: int,
    objective: ObjectiveSettings,
    smoke_cache: dict[str, Path],
) -> Path | None:
    if dataset_key in smoke_cache:
        return smoke_cache[dataset_key]
    from riskaware_pruning.data.catalog import resolve_dataset_paths
    from riskaware_pruning.data.loaders import load_processed

    resolved = resolve_dataset_paths(dataset_key, data_config=dict(experiment_config.get('data', {})))
    processed_path = Path(resolved['processed_path'])
    frame = load_processed(processed_path)
    subset = _build_smoke_subset(frame, lookback, objective.horizon)
    subset_path = outputs['smoke_dir'] / f'{dataset_display}_smoke_processed.csv'
    subset.to_csv(subset_path, index=False)
    smoke_cache[dataset_key] = subset_path
    return subset_path


def _metric_value(metrics: dict[str, Any], key: str) -> float:
    return _to_float(metrics.get(key))


def _energy_kwh(energy_metrics: dict[str, Any] | None) -> float:
    if not energy_metrics:
        return _nan()
    energy_kwh = _to_float(energy_metrics.get('energy_kwh'))
    return energy_kwh if math.isfinite(energy_kwh) else _nan()


def _latency_ms_per_batch(latency_metrics: dict[str, Any] | None) -> float:
    if not latency_metrics:
        return _nan()
    mean_ms = _to_float(latency_metrics.get('latency_mean_ms'))
    if math.isfinite(mean_ms):
        return mean_ms
    total_ms = _to_float(latency_metrics.get('latency_total_ms'))
    num_batches = _to_float(latency_metrics.get('num_batches'))
    if math.isfinite(total_ms) and math.isfinite(num_batches) and num_batches > 0:
        return total_ms / num_batches
    return _nan()


def _latency_ms_per_example(latency_metrics: dict[str, Any] | None) -> float:
    if not latency_metrics:
        return _nan()
    per_example = _to_float(latency_metrics.get('latency_per_example_ms'))
    if math.isfinite(per_example):
        return per_example
    per_batch = _latency_ms_per_batch(latency_metrics)
    batch_size = _to_float(latency_metrics.get('batch_size'))
    if math.isfinite(per_batch) and math.isfinite(batch_size) and batch_size > 0:
        return per_batch / batch_size
    return _nan()


def _build_dense_row(
    *,
    dataset_display: str,
    model_display: str,
    seed: int,
    training_config: dict[str, Any],
    training_result: Any,
    checkpoint_used_for_test: str,
    checkpoint_epoch_used_for_test: int | None,
    evaluation: dict[str, Any],
    latency_metrics: dict[str, Any] | None,
    energy_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    _ = checkpoint_used_for_test
    _ = checkpoint_epoch_used_for_test
    return {
        'dataset': dataset_display,
        'model': model_display,
        'method': 'Dense',
        'pruning_rate': 0.0,
        'seed': int(seed),
        'split': str(evaluation.get('split', 'test')),
        'epochs': int(training_config.get('epochs', 0)),
        'best_epoch': int(training_result.best_epoch),
        'best_val_mse': float(training_result.best_val_mse),
        'metric_scale': 'real_return',
        'parameters': _metric_value(evaluation, 'parameter_count'),
        'sparsity': _metric_value(evaluation, 'sparsity'),
        'latency_ms_per_batch': _latency_ms_per_batch(latency_metrics),
        'latency_ms_per_example': _latency_ms_per_example(latency_metrics),
        'energy_kwh': _energy_kwh(energy_metrics),
        'co2_kg': _metric_value(energy_metrics or {}, 'co2_kg'),
        'mse': _metric_value(evaluation, 'mse'),
        'mae': _metric_value(evaluation, 'mae'),
        'directional_accuracy': _metric_value(evaluation, 'directional_accuracy'),
        'sortino_ratio': _metric_value(evaluation, 'strategy_sortino_ratio'),
        'max_drawdown': _metric_value(evaluation, 'strategy_max_drawdown'),
    }


def _build_naive_baseline_rows(
    *,
    dataset_display: str,
    seed: int,
    objective: ObjectiveSettings,
    dataset_spec: Any,
    test_dataset: Any,
    evaluation_artifacts: EvaluationArtifacts,
) -> list[dict[str, Any]]:
    import torch

    from riskaware_pruning.training.metrics import financial_metrics, regression_metrics

    feature_index = dataset_spec.feature_columns.index(objective.training_target_column)
    if dataset_spec.feature_means is None or dataset_spec.feature_stds is None:
        return []
    target_mean = float(dataset_spec.feature_means[feature_index])
    target_std = float(dataset_spec.feature_stds[feature_index])
    horizon = int(objective.horizon)
    if target_std == 0.0 or not math.isfinite(target_std):
        return []

    targets_model_space = torch.as_tensor(evaluation_artifacts.targets_model_space).reshape(-1).float()
    targets_raw = torch.as_tensor(evaluation_artifacts.targets_raw).reshape(-1).float()
    window_count = len(test_dataset)
    if targets_model_space.numel() != window_count or targets_raw.numel() != window_count:
        return []

    naive_last_model_space = torch.empty(window_count, dtype=torch.float32)
    for index in range(window_count):
        sample = test_dataset[index]
        naive_last_model_space[index] = float(sample['x'][-1, feature_index].item()) * horizon

    naive_last_raw = naive_last_model_space * target_std + horizon * target_mean

    def build_row(model_name: str, prediction_model_space: torch.Tensor, prediction_raw: torch.Tensor) -> dict[str, Any]:
        raw_regression = regression_metrics(prediction_raw, targets_raw)
        _ = regression_metrics(prediction_model_space, targets_model_space)
        financial = financial_metrics(prediction_raw, targets_raw)
        return {
            'dataset': dataset_display,
            'model': model_name,
            'method': 'Baseline',
            'pruning_rate': 0.0,
            'seed': int(seed),
            'split': 'test',
            'epochs': 0,
            'best_epoch': 0,
            'best_val_mse': _nan(),
            'metric_scale': 'real_return',
            'parameters': 0,
            'sparsity': 0,
            'latency_ms_per_batch': 0,
            'latency_ms_per_example': 0,
            'energy_kwh': 0,
            'co2_kg': 0,
            'mse': raw_regression.get('mse'),
            'mae': raw_regression.get('mae'),
            'directional_accuracy': financial.get('directional_accuracy'),
            'sortino_ratio': financial.get('strategy_sortino_ratio'),
            'max_drawdown': financial.get('strategy_max_drawdown'),
        }

    return [build_row('NaiveLastReturn', naive_last_model_space, naive_last_raw)]


def _artifact_paths(metrics_path: Path) -> dict[str, Path]:
    stem = metrics_path.stem
    prefix = stem[:-8] if stem.endswith('_metrics') else stem
    base = metrics_path.with_name(prefix)
    return {
        'metrics': metrics_path,
        'diagnostics': base.with_name(f'{base.name}_diagnostics.json'),
        'predictions_model_space': base.with_name(f'{base.name}_predictions_model_space.npy'),
        'targets_model_space': base.with_name(f'{base.name}_targets_model_space.npy'),
        'predictions_raw': base.with_name(f'{base.name}_predictions_raw.npy'),
        'targets_raw': base.with_name(f'{base.name}_targets_raw.npy'),
    }


def _run_benchmark_script(script_name: str, script_args: list[str], output_path: Path) -> dict[str, Any]:
    command = [sys.executable, str(PROJECT_ROOT / 'scripts' / script_name), *script_args, '--output_path', str(output_path)]
    completed = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f'{script_name} failed with exit code {completed.returncode}. '
            f'stdout={completed.stdout.strip()} stderr={completed.stderr.strip()}'
        )
    if not output_path.exists():
        raise FileNotFoundError(f'{script_name} did not create expected output: {output_path}')
    return json.loads(output_path.read_text(encoding='utf-8'))


def _evaluate_cumulative_objective(
    *,
    model: Any,
    loader: Any,
    dataset_spec: Any,
    device: Any,
    objective: ObjectiveSettings,
    checkpoint_path: Path,
    dataset_key: str,
    metrics_path: Path,
) -> EvaluationArtifacts:
    import numpy as np
    import torch

    from riskaware_pruning.training.metrics import count_parameters, financial_metrics, regression_metrics, sparsity
    from riskaware_pruning.training.trainer import evaluate_outputs
    from riskaware_pruning.utils.io import write_json, write_npy

    try:
        feature_index = dataset_spec.feature_columns.index(objective.training_target_column)
    except ValueError as exc:
        raise ValueError(
            f'Training target column {objective.training_target_column!r} is missing from feature columns '
            f'{dataset_spec.feature_columns}. This breaks the TSLib-style cumulative-return objective.'
        ) from exc
    if dataset_spec.feature_means is None or dataset_spec.feature_stds is None:
        raise ValueError('Feature standardization metadata is required for cumulative-return inverse transforms.')

    target_mean = float(dataset_spec.feature_means[feature_index])
    target_std = float(dataset_spec.feature_stds[feature_index])
    if target_std == 0.0 or not math.isfinite(target_std):
        raise ValueError(f'Invalid target standard deviation for {objective.training_target_column!r}: {target_std}')

    outputs = evaluate_outputs(model, loader, device)
    predictions_model_space = outputs['predictions'].detach().float().cpu()
    targets_model_space = outputs['targets'].detach().float().cpu()
    if predictions_model_space.numel() == 0 or targets_model_space.numel() == 0:
        raise ValueError('Test evaluation produced empty prediction or target arrays.')
    predictions_raw = predictions_model_space * target_std + objective.horizon * target_mean
    targets_raw = targets_model_space * target_std + objective.horizon * target_mean

    for name, tensor in (
        ('predictions_model_space', predictions_model_space),
        ('targets_model_space', targets_model_space),
        ('predictions_raw', predictions_raw),
        ('targets_raw', targets_raw),
    ):
        if not torch.isfinite(tensor).all():
            count = int((~torch.isfinite(tensor)).sum().item())
            raise ValueError(f'{name} contains {count} non-finite values during test evaluation.')

    raw_regression = regression_metrics(predictions_raw, targets_raw)
    model_space_regression = regression_metrics(predictions_model_space, targets_model_space)
    financial = financial_metrics(predictions_raw, targets_raw)

    metrics: dict[str, Any] = {
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_type': 'dense',
        'dataset': dataset_key,
        'split': 'test',
        'target_column': objective.objective_target_column,
        'training_target_column': objective.training_target_column,
        'prediction_horizon': objective.horizon,
        'windows': len(loader.dataset),
        'feature_columns': dataset_spec.feature_columns,
        'parameter_count': count_parameters(model),
        'sparsity': sparsity(model),
        'run_status': 'ok',
        'invalid_reason': None,
        'non_finite_prediction_count': 0,
        'non_finite_target_count': 0,
        'prediction_target_scale': f'raw_unscaled_{objective.objective_target_column}',
        'model_space_prediction_target_scale': f'standardized_sum_of_{objective.training_target_column}',
        'financial_metrics_input_scale': f'raw_unscaled_{objective.objective_target_column}',
        'strategy_returns_scale': f'raw_unscaled_{objective.objective_target_column}',
        'target_transform': {
            'applied': True,
            'reason': 'sum_of_standardized_daily_log_returns',
            'training_target_column': objective.training_target_column,
            'objective_target_column': objective.objective_target_column,
            'steps': int(objective.horizon),
            'mean': target_mean,
            'std': target_std,
        },
        'mse': raw_regression.get('mse'),
        'mae': raw_regression.get('mae'),
        'model_space_mse': model_space_regression.get('mse'),
        'model_space_mae': model_space_regression.get('mae'),
        'directional_accuracy': financial.get('directional_accuracy'),
        'directional_accuracy_zero_handling': financial.get('directional_accuracy_zero_handling'),
        'strategy_sortino_ratio': financial.get('strategy_sortino_ratio'),
        'strategy_max_drawdown': financial.get('strategy_max_drawdown'),
        'strategy_return_count': int(financial.get('strategy_return_count', 0)),
    }

    paths = _artifact_paths(metrics_path)
    metrics.update(
        {
            'metrics_path': str(paths['metrics']),
            'diagnostics_path': str(paths['diagnostics']),
            'predictions_model_space_path': str(paths['predictions_model_space']),
            'targets_model_space_path': str(paths['targets_model_space']),
            'predictions_raw_path': str(paths['predictions_raw']),
            'targets_raw_path': str(paths['targets_raw']),
        }
    )
    for metric_name in ('mse', 'mae', 'model_space_mse', 'model_space_mae', 'directional_accuracy', 'strategy_sortino_ratio', 'strategy_max_drawdown'):
        metric_value = metrics.get(metric_name)
        if metric_value is None or not math.isfinite(float(metric_value)):
            raise ValueError(f'Test metric {metric_name} is non-finite: {metric_value}')
    write_json(paths['metrics'], metrics)
    write_npy(paths['predictions_model_space'], predictions_model_space.numpy())
    write_npy(paths['targets_model_space'], targets_model_space.numpy())
    write_npy(paths['predictions_raw'], predictions_raw.numpy())
    write_npy(paths['targets_raw'], targets_raw.numpy())
    write_json(
        paths['diagnostics'],
        {
            'objective_target_column': objective.objective_target_column,
            'training_target_column': objective.training_target_column,
            'prediction_horizon': objective.horizon,
            'first_20_predictions_model_space': [float(value) for value in predictions_model_space[:20].tolist()],
            'first_20_targets_model_space': [float(value) for value in targets_model_space[:20].tolist()],
            'first_20_predictions_raw': [float(value) for value in predictions_raw[:20].tolist()],
            'first_20_targets_raw': [float(value) for value in targets_raw[:20].tolist()],
            'prediction_model_space_mean': float(predictions_model_space.mean().item()) if predictions_model_space.numel() else None,
            'prediction_model_space_std': float(predictions_model_space.std(unbiased=False).item()) if predictions_model_space.numel() else None,
            'target_model_space_mean': float(targets_model_space.mean().item()) if targets_model_space.numel() else None,
            'target_model_space_std': float(targets_model_space.std(unbiased=False).item()) if targets_model_space.numel() else None,
            'prediction_raw_mean': float(predictions_raw.mean().item()) if predictions_raw.numel() else None,
            'prediction_raw_std': float(predictions_raw.std(unbiased=False).item()) if predictions_raw.numel() else None,
            'target_raw_mean': float(targets_raw.mean().item()) if targets_raw.numel() else None,
            'target_raw_std': float(targets_raw.std(unbiased=False).item()) if targets_raw.numel() else None,
        },
    )
    return EvaluationArtifacts(
        metrics=metrics,
        predictions_model_space=predictions_model_space.numpy(),
        targets_model_space=targets_model_space.numpy(),
        predictions_raw=predictions_raw.numpy(),
        targets_raw=targets_raw.numpy(),
    )


def _write_run_log(
    *,
    log_path: Path,
    dataset_display: str,
    model_display: str,
    data_path: Path,
    smoke_test: bool,
    training_target_column: str,
    objective_target_column: str,
    objective_horizon: int,
    training_config: dict[str, Any],
    model_config: dict[str, Any],
    training_metrics: dict[str, Any],
    evaluation: dict[str, Any],
    latency_metrics: dict[str, Any] | None,
    energy_metrics: dict[str, Any] | None,
    checkpoint_path: Path,
    checkpoint_used_for_test: str,
    checkpoint_epoch_used_for_test: int | None,
    raw_csv_path: Path,
    global_csv_path: Path,
    warnings: list[str],
) -> None:
    lines = [
        f'dataset={dataset_display}',
        f'model={model_display}',
        f'data_path={data_path}',
        f'smoke_test={smoke_test}',
        f'training_target_column={training_target_column}',
        f'objective_target_column={objective_target_column}',
        f'objective_horizon={objective_horizon}',
        f'checkpoint_path={checkpoint_path}',
        f'checkpoint_used_for_test={checkpoint_used_for_test}',
        f'checkpoint_epoch_used_for_test={checkpoint_epoch_used_for_test}',
        f'restore_best_checkpoint_before_test={training_config.get("restore_best_checkpoint_before_test", True)}',
        f'best_epoch={training_metrics.get("best_epoch")}',
        f'best_val_mse={training_metrics.get("best_val_mse")}',
        f'epochs_completed={training_metrics.get("epochs_completed")}',
        f'stopped_early={training_metrics.get("stopped_early")}',
        f'raw_csv_path={raw_csv_path}',
        f'global_csv_path={global_csv_path}',
        'training_config:',
    ]
    for key in sorted(training_config):
        lines.append(f'  {key}: {training_config[key]}')
    lines.append('model_config:')
    for key in ('lookback', 'prediction_length', 'label_len', 'input_dim', 'output_dim', 'features', 'aggregate_output'):
        if key in model_config:
            lines.append(f'  {key}: {model_config[key]}')
    lines.append('epoch_history:')
    for entry in training_metrics.get('history', []):
        lines.append(
            '  ' + ' '.join(
                f'{key}={entry.get(key)}' for key in ('epoch', 'train_mse', 'val_mse', 'val_mae') if key in entry
            )
        )
    lines.append('final_test_metrics:')
    for key in (
        'mse',
        'mae',
        'directional_accuracy',
        'strategy_sortino_ratio',
        'strategy_max_drawdown',
        'parameter_count',
    ):
        lines.append(f'  {key}: {evaluation.get(key)}')
    lines.append('latency_metrics:')
    if latency_metrics is None:
        lines.append('  unavailable')
    else:
        lines.append('  latency_ms_per_batch_definition: fixed-batch mean inference latency over repeated forwards')
        lines.append('  latency_ms_per_example_definition: latency_ms_per_batch divided by batch_size')
        for key in ('benchmark_scope', 'latency_mean_ms', 'latency_per_example_ms', 'num_batches', 'batch_size'):
            lines.append(f'  {key}: {latency_metrics.get(key)}')
    lines.append('energy_metrics:')
    if energy_metrics is None:
        lines.append('  unavailable')
    else:
        for key in ('benchmark_scope', 'energy_kwh', 'co2_kg', 'num_batches'):
            lines.append(f'  {key}: {energy_metrics.get(key)}')
    if warnings:
        lines.append('warnings:')
        for warning in warnings:
            lines.append(f'  {warning}')
    log_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _write_failure_log(
    *,
    log_path: Path,
    dataset_display: str,
    model_display: str,
    error_message: str,
) -> None:
    lines = [
        f'dataset={dataset_display}',
        f'model={model_display}',
        'status=FAILED',
        'error:',
        error_message,
    ]
    log_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _build_run_config(
    *,
    experiment_config: dict[str, Any],
    dataset_key: str,
    dataset_display: str,
    model_key: str,
    model_config_path: Path,
    model_config: dict[str, Any],
    data_path: Path,
    objective: ObjectiveSettings,
    lookback: int,
    training_config: dict[str, Any],
    seed: int,
    device: str,
    smoke_test: bool,
) -> dict[str, Any]:
    from riskaware_pruning.utils.config import deep_update

    return deep_update(
        experiment_config,
        {
            'seed': int(seed),
            'device': str(device),
            'source': 'local_dense_orchestrator',
            'data': {
                **dict(experiment_config.get('data', {})),
                'dataset_name': dataset_key,
                'dataset_display_name': dataset_display,
                'processed_path': str(data_path),
                'target_column': objective.training_target_column,
                'objective_target_column': objective.objective_target_column,
                'objective_horizon': int(objective.horizon),
                'lookback': lookback,
                'smoke_test': bool(smoke_test),
            },
            'model': {
                'name': model_key,
                'config': str(model_config_path),
                'resolved_config': model_config,
            },
            'training': dict(training_config),
        },
    )


def run_dense_experiment(
    *,
    dataset_display: str,
    dataset_key: str,
    model_display: str,
    model_key: str,
    seed: int,
    device: str,
    outputs: dict[str, Path],
    result_store: ExperimentResultStore,
    args: argparse.Namespace,
    smoke_cache: dict[str, Path],
) -> RunResult:
    from riskaware_pruning.data.catalog import resolve_dataset_paths
    from riskaware_pruning.data.datasets import build_dataloader, build_split_datasets, dataset_window_config
    from riskaware_pruning.data.loaders import load_processed
    from riskaware_pruning.models.registry import build_model
    from riskaware_pruning.training.checkpointing import load_checkpoint
    from riskaware_pruning.training.trainer import train_dense_model
    from riskaware_pruning.utils.config import deep_update, load_yaml
    from riskaware_pruning.utils.device import resolve_device
    from riskaware_pruning.utils.io import write_json
    from riskaware_pruning.utils.seed import set_seed

    log_path = outputs['logs_dir'] / f'{dataset_display}_{model_display}_train.log'
    checkpoint_path: Path | None = None
    raw_csv_path: Path | None = None
    global_csv_path: Path | None = None
    warnings: list[str] = []
    try:
        experiment_config = _load_experiment_config(args.config)
        set_seed(int(seed), deterministic=False)
        objective = _objective_settings(experiment_config)
        training_config = _resolve_training_config(experiment_config, args)
        model_config_path = Path(args.model_config_dir) / f'{model_key}.yaml'
        base_model_config = load_yaml(model_config_path)
        resolved_model_config = _tslib_objective_model_config(base_model_config, objective.horizon)
        data_config = dict(experiment_config.get('data', {}))
        lookback = int(data_config.get('lookback') or resolved_model_config.get('lookback') or 60)

        smoke_data_path = None
        if args.smoke_test:
            smoke_data_path = _maybe_smoke_data_path(
                dataset_display=dataset_display,
                dataset_key=dataset_key,
                experiment_config=experiment_config,
                outputs=outputs,
                lookback=lookback,
                objective=objective,
                smoke_cache=smoke_cache,
            )

        resolved_paths = resolve_dataset_paths(
            dataset_key,
            data_config=data_config,
            data_path=smoke_data_path,
        )
        data_path = Path(resolved_paths['processed_path'])
        frame = load_processed(data_path)
        window_config = dataset_window_config(resolved_model_config, tslib_compat=True)
        split_datasets, dataset_spec = build_split_datasets(
            frame,
            target_column=objective.training_target_column,
            lookback=lookback,
            feature_columns=None,
            **window_config,
        )
        for split_name in ('train', 'val', 'test'):
            if split_name not in split_datasets:
                raise ValueError(f'Missing split {split_name!r} for {dataset_display}/{model_display}.')
            if len(split_datasets[split_name]) == 0:
                raise ValueError(f'Split {split_name!r} produced no windows for {dataset_display}/{model_display}.')

        batch_size = int(training_config.get('batch_size', 32))
        num_workers = int(training_config.get('num_workers', 0))
        train_loader = build_dataloader(split_datasets['train'], batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = build_dataloader(split_datasets['val'], batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = build_dataloader(split_datasets['test'], batch_size=batch_size, shuffle=False, num_workers=num_workers)

        resolved_model_config = deep_update(
            resolved_model_config,
            {
                'input_dim': len(dataset_spec.feature_columns),
                'lookback': lookback,
                'output_dim': 1,
                'target_feature_index': dataset_spec.target_feature_index,
            },
        )
        model = build_model(model_key, resolved_model_config)
        import_error = getattr(model, 'import_error', None)
        if import_error is not None:
            raise RuntimeError(
                f'Model {model_key} requires TSLib class {getattr(model, "tslib_class_path", "unknown")}, '
                f'but it could not be imported: {import_error}'
            )

        resolved_device = resolve_device(device)
        work_checkpoint_dir = outputs['artifact_dir'] / f'{dataset_display}_{model_display}_dense'
        work_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        run_config = _build_run_config(
            experiment_config=experiment_config,
            dataset_key=dataset_key,
            dataset_display=dataset_display,
            model_key=model_key,
            model_config_path=model_config_path,
            model_config=resolved_model_config,
            data_path=data_path,
            objective=objective,
            lookback=lookback,
            training_config=training_config,
            seed=seed,
            device=str(resolved_device),
            smoke_test=args.smoke_test,
        )
        dataset_metadata = {
            'feature_columns': dataset_spec.feature_columns,
            'target_column': objective.training_target_column,
            'objective_target_column': objective.objective_target_column,
            'objective_horizon': objective.horizon,
            'lookback': dataset_spec.lookback,
            'label_len': dataset_spec.label_len,
            'pred_len': dataset_spec.pred_len,
            'features_mode': dataset_spec.features_mode,
            'tslib_compat': True,
            'processed_path': str(data_path),
            'dataset_name': dataset_key,
            'split_window_counts': {name: len(split) for name, split in split_datasets.items()},
        }
        training_result = train_dense_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            training_config=training_config,
            checkpoint_dir=work_checkpoint_dir,
            device=resolved_device,
            model_config=resolved_model_config,
            run_config=run_config,
            metadata=dataset_metadata,
        )

        checkpoint_path = outputs['checkpoints_dir'] / f'{dataset_display}_{model_display}_dense.pt'
        shutil.copy2(training_result.checkpoint_path, checkpoint_path)

        checkpoint_used_for_test = str(checkpoint_path)
        checkpoint_epoch_used_for_test = int(training_result.best_epoch)
        restore_best_checkpoint_before_test = bool(training_config.get('restore_best_checkpoint_before_test', True))
        if restore_best_checkpoint_before_test:
            checkpoint_payload = load_checkpoint(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint_payload['model_state_dict'], strict=True)
            model.to(resolved_device)
            checkpoint_epoch_used_for_test = int(checkpoint_payload.get('epoch', training_result.best_epoch))
        else:
            checkpoint_used_for_test = 'final_in_memory_model'
            latest_epoch = (training_result.metrics.get('latest') or {}).get('epoch')
            checkpoint_epoch_used_for_test = int(latest_epoch) if latest_epoch is not None else int(training_result.best_epoch)

        evaluation_output_path = outputs['metrics_dir'] / f'{dataset_display}_{model_display}_dense_test_metrics.json'
        evaluation_artifacts = _evaluate_cumulative_objective(
            model=model,
            loader=test_loader,
            dataset_spec=dataset_spec,
            device=resolved_device,
            objective=objective,
            checkpoint_path=checkpoint_path,
            dataset_key=dataset_key,
            metrics_path=evaluation_output_path,
        )
        evaluation = dict(evaluation_artifacts.metrics)
        evaluation.update(
            {
                'best_epoch': int(training_result.best_epoch),
                'best_val_mse': float(training_result.best_val_mse),
                'checkpoint_used_for_test': checkpoint_used_for_test,
                'checkpoint_epoch_used_for_test': checkpoint_epoch_used_for_test,
                'restore_best_checkpoint_before_test': restore_best_checkpoint_before_test,
            }
        )
        write_json(evaluation_output_path, evaluation)

        latency_metrics = None
        try:
            latency_metrics = _run_benchmark_script(
                'benchmark_latency.py',
                [
                    '--checkpoint', str(checkpoint_path),
                    '--model', model_key,
                    '--data_path', str(data_path),
                    '--split', 'test',
                    '--target_column', objective.training_target_column,
                    '--lookback', str(lookback),
                    '--batch_size', str(batch_size),
                    '--warmup', '1',
                    '--repeats', str(10 if args.smoke_test else 100),
                    '--num_workers', str(num_workers),
                    '--device', str(resolved_device),
                    '--strict_load',
                    '--no-use_model_object',
                ],
                outputs['metrics_dir'] / f'{dataset_display}_{model_display}_latency.json',
            )
        except Exception as exc:
            warnings.append(f'latency benchmark unavailable: {type(exc).__name__}: {exc}')

        energy_metrics = None
        try:
            energy_metrics = _run_benchmark_script(
                'benchmark_energy.py',
                [
                    '--checkpoint', str(checkpoint_path),
                    '--model', model_key,
                    '--data_path', str(data_path),
                    '--split', 'test',
                    '--target_column', objective.training_target_column,
                    '--lookback', str(lookback),
                    '--batch_size', str(batch_size),
                    '--num_batches', str(1 if args.smoke_test else 100),
                    '--num_workers', str(num_workers),
                    '--device', str(resolved_device),
                    '--emissions_output_dir', str(outputs['metrics_dir'] / 'codecarbon'),
                    '--strict_load',
                    '--no-use_model_object',
                ],
                outputs['metrics_dir'] / f'{dataset_display}_{model_display}_energy.json',
            )
        except Exception as exc:
            warnings.append(f'energy benchmark unavailable: {type(exc).__name__}: {exc}')

        row = _build_dense_row(
            dataset_display=dataset_display,
            model_display=model_display,
            seed=seed,
            training_config=training_config,
            training_result=training_result,
            checkpoint_used_for_test=checkpoint_used_for_test,
            checkpoint_epoch_used_for_test=checkpoint_epoch_used_for_test,
            evaluation=evaluation,
            latency_metrics=latency_metrics,
            energy_metrics=energy_metrics,
        )
        baseline_rows = _build_naive_baseline_rows(
            dataset_display=dataset_display,
            seed=seed,
            objective=objective,
            dataset_spec=dataset_spec,
            test_dataset=split_datasets['test'],
            evaluation_artifacts=evaluation_artifacts,
        )
        raw_csv_path, global_csv_path = result_store.save_experiment_results(
            row,
            extra_global_rows=baseline_rows,
        )
        _write_run_log(
            log_path=log_path,
            dataset_display=dataset_display,
            model_display=model_display,
            data_path=data_path,
            smoke_test=args.smoke_test,
            training_target_column=objective.training_target_column,
            objective_target_column=objective.objective_target_column,
            objective_horizon=objective.horizon,
            training_config=training_config,
            model_config=resolved_model_config,
            training_metrics=training_result.metrics,
            evaluation=evaluation,
            latency_metrics=latency_metrics,
            energy_metrics=energy_metrics,
            checkpoint_path=checkpoint_path,
            checkpoint_used_for_test=checkpoint_used_for_test,
            checkpoint_epoch_used_for_test=checkpoint_epoch_used_for_test,
            raw_csv_path=raw_csv_path,
            global_csv_path=global_csv_path,
            warnings=warnings,
        )
        return RunResult(
            dataset=dataset_display,
            model=model_display,
            status='OK',
            checkpoint_path=checkpoint_path,
            log_path=log_path,
            raw_csv_path=raw_csv_path,
            global_csv_path=global_csv_path,
            row=row,
            warnings=warnings,
        )
    except Exception:
        error_message = traceback.format_exc()
        _write_failure_log(
            log_path=log_path,
            dataset_display=dataset_display,
            model_display=model_display,
            error_message=error_message,
        )
        return RunResult(
            dataset=dataset_display,
            model=model_display,
            status='FAILED',
            checkpoint_path=checkpoint_path,
            log_path=log_path,
            raw_csv_path=raw_csv_path,
            global_csv_path=global_csv_path,
            row=None,
            error=error_message,
            warnings=warnings,
        )


def _print_failure(result: RunResult, continue_on_error: bool) -> None:
    action = 'continuing' if continue_on_error else 'stopping'
    print(f'FAILED dataset={result.dataset} model={result.model}')
    print(result.error or 'Unknown error')
    print(f'{action} after failure')


def _load_result_row(raw_csv_path: Path) -> dict[str, Any] | None:
    if not raw_csv_path.exists():
        return None
    with raw_csv_path.open('r', encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    return dict(rows[-1]) if rows else None


def _run_worker_experiment(
    *,
    dataset_display: str,
    dataset_key: str,
    model_display: str,
    model_key: str,
    outputs: dict[str, Path],
    args: argparse.Namespace,
) -> RunResult:
    command = [
        sys.executable,
        str(PROJECT_ROOT / 'train_all_models.py'),
        '--worker',
        '--dataset', dataset_key,
        '--model', model_key,
        '--seed', str(args.seed),
        '--device', str(args.device),
        '--config', str(args.config),
        '--tslib_root', str(args.tslib_root),
        '--output_root', str(outputs['output_root']),
        '--model_config_dir', str(args.model_config_dir),
    ]
    if args.epochs is not None:
        command.extend(['--epochs', str(args.epochs)])
    if args.batch_size is not None:
        command.extend(['--batch_size', str(args.batch_size)])
    if args.num_workers is not None:
        command.extend(['--num_workers', str(args.num_workers)])
    if args.patience is not None:
        command.extend(['--patience', str(args.patience)])
    if args.restore_best_checkpoint_before_test is not None:
        command.append(
            '--restore_best_checkpoint_before_test'
            if args.restore_best_checkpoint_before_test
            else '--no-restore_best_checkpoint_before_test'
        )
    if args.smoke_test:
        command.append('--smoke_test')
    completed = subprocess.run(command, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    log_path = outputs['logs_dir'] / f'{dataset_display}_{model_display}_train.log'
    raw_csv_path = outputs['raw_dir'] / f'{dataset_display}_{model_display}_raw.csv'
    checkpoint_path = outputs['checkpoints_dir'] / f'{dataset_display}_{model_display}_dense.pt'
    row = _load_result_row(raw_csv_path)
    status = 'OK' if completed.returncode == 0 and row is not None else 'FAILED'
    error = None
    if status != 'OK':
        error = log_path.read_text(encoding='utf-8') if log_path.exists() else completed.stderr or completed.stdout
    return RunResult(
        dataset=dataset_display,
        model=model_display,
        status=status,
        checkpoint_path=checkpoint_path if checkpoint_path.exists() else None,
        log_path=log_path,
        raw_csv_path=raw_csv_path if raw_csv_path.exists() else None,
        global_csv_path=outputs['global_csv'] if outputs['global_csv'].exists() else None,
        row=row,
        error=error,
        warnings=None,
    )


def _print_summary(results: list[RunResult], outputs: dict[str, Path]) -> None:
    header = f"{'Dataset':<8} {'Model':<18} {'Status':<8} {'MSE':<10} {'MAE':<10} {'Sortino':<10} {'MDD':<10} Checkpoint"
    print(header)
    for result in results:
        row = result.row or {}
        checkpoint_text = str(result.checkpoint_path) if result.checkpoint_path else '-'
        print(
            f"{result.dataset:<8} {result.model:<18} {result.status:<8} "
            f"{_format_value(row.get('mse')):<10} {_format_value(row.get('mae')):<10} "
            f"{_format_value(row.get('sortino_ratio')):<10} {_format_value(row.get('max_drawdown')):<10} "
            f"{checkpoint_text}"
        )
    print(f"Saved global results to {outputs['global_csv']}")
    print(f"Saved raw results to {outputs['raw_dir']}")
    print(f"Saved checkpoints to {outputs['checkpoints_dir']}")
    print(f"Saved logs to {outputs['logs_dir']}")


def main() -> None:
    args = parse_args()
    _ensure_tslib_root_on_path(args.tslib_root)

    if args.worker:
        outputs = _existing_outputs(args.output_root)
        result_store = ExperimentResultStore(outputs['output_root'])
        smoke_cache: dict[str, Path] = {}
        results: list[RunResult] = []
        selected_datasets = _selected_items(args.datasets, DATASETS, 'datasets')
        selected_models = _selected_items(args.models, MODELS, 'models')
        for dataset_display, dataset_key in selected_datasets:
            for model_display, model_key in selected_models:
                result = run_dense_experiment(
                    dataset_display=dataset_display,
                    dataset_key=dataset_key,
                    model_display=model_display,
                    model_key=model_key,
                    seed=args.seed,
                    device=args.device,
                    outputs=outputs,
                    result_store=result_store,
                    args=args,
                    smoke_cache=smoke_cache,
                )
                results.append(result)
                if result.status != 'OK':
                    _print_failure(result, args.continue_on_error)
                    _print_summary(results, outputs)
                    raise SystemExit(1)
        _print_summary(results, outputs)
        return

    # Non-destructive: reuse whatever is already on disk (checkpoints, raw CSVs,
    # all_model_results.csv) rather than wiping outputs/ on every invocation. The
    # global CSV writer upserts by (dataset, model, method, pruning_rate, seed,
    # split), so reruns and multi-dataset runs update/replace rows in place instead
    # of duplicating or losing prior results.
    outputs = _existing_outputs(args.output_root)
    results: list[RunResult] = []
    selected_datasets = _selected_items(args.datasets, DATASETS, 'datasets')
    selected_models = _selected_items(args.models, MODELS, 'models')

    for dataset_display, dataset_key in selected_datasets:
        for model_display, model_key in selected_models:
            result = _run_worker_experiment(
                dataset_display=dataset_display,
                dataset_key=dataset_key,
                model_display=model_display,
                model_key=model_key,
                outputs=outputs,
                args=args,
            )
            results.append(result)
            if result.status != 'OK':
                _print_failure(result, args.continue_on_error)
                if not args.continue_on_error:
                    _print_summary(results, outputs)
                    raise SystemExit(1)

    _print_summary(results, outputs)


if __name__ == '__main__':
    main()
