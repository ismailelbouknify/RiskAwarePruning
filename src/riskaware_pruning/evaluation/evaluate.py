"""Checkpoint evaluation helpers for dense and pruned models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from riskaware_pruning.data.datasets import DatasetSpec, build_dataloader, build_split_datasets, dataset_window_config
from riskaware_pruning.data.loaders import load_processed
from riskaware_pruning.models.registry import build_model
from riskaware_pruning.training.checkpointing import load_checkpoint
from riskaware_pruning.training.metrics import count_parameters, financial_metric_inputs, financial_metrics, regression_metrics, sparsity
from riskaware_pruning.training.trainer import evaluate_outputs
from riskaware_pruning.utils.device import resolve_device
from riskaware_pruning.utils.io import ensure_dir, write_json, write_npy, write_yaml
from riskaware_pruning.utils.seed import DEFAULT_EVALUATION_SEED, configure_deterministic_evaluation

DEFAULT_TARGET_COLUMN = 'target_log_return_h5'


def _as_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else resolve_device(device)


def checkpoint_model_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve the model config stored in a dense or pruned checkpoint."""
    model_config = payload.get('model_config')
    if model_config:
        return dict(model_config)
    run_config = payload.get('config', {})
    model_config = run_config.get('model', {}).get('resolved_config')
    if model_config:
        return dict(model_config)
    checkpoint_config = run_config.get('checkpoint_config', {})
    model_config = checkpoint_config.get('model', {}).get('resolved_config')
    if model_config:
        return dict(model_config)
    raise ValueError('Checkpoint does not contain a resolvable model config.')


def checkpoint_model_name(payload: dict[str, Any], requested: str | None = None) -> str:
    """Resolve the model registry name for a checkpoint."""
    if requested:
        return requested
    model_config = checkpoint_model_config(payload)
    if model_config.get('name'):
        return str(model_config['name'])
    run_config = payload.get('config', {})
    name = run_config.get('model', {}).get('name')
    if name:
        return str(name)
    checkpoint_config = run_config.get('checkpoint_config', {})
    name = checkpoint_config.get('model', {}).get('name')
    if name:
        return str(name)
    raise ValueError('Could not infer model name from checkpoint; pass --model.')


def checkpoint_data_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve the original data config from a dense or pruned checkpoint."""
    run_config = payload.get('config', {})
    if run_config.get('data'):
        return dict(run_config['data'])
    checkpoint_config = run_config.get('checkpoint_config', {})
    return dict(checkpoint_config.get('data', {}))


def checkpoint_kind(payload: dict[str, Any]) -> str:
    """Return `dense` or `pruned` from checkpoint payload keys."""
    return 'pruned' if payload.get('pruning_method') else 'dense'


def _wrapper_diagnostics(model: nn.Module) -> dict[str, Any] | None:
    getter = getattr(model, 'get_wrapper_diagnostics', None)
    if callable(getter):
        diagnostics = getter()
        if diagnostics:
            return diagnostics
    return None


def _artifact_paths(output_path: str | Path) -> dict[str, Path]:
    metrics_path = Path(output_path)
    ensure_dir(metrics_path.parent)
    stem = metrics_path.stem
    prefix = stem[:-8] if stem.endswith('_metrics') else stem
    base = metrics_path.with_name(prefix)
    return {
        'metrics': metrics_path,
        'diagnostics': base.with_name(f'{base.name}_diagnostics.json'),
        'metadata': base.with_name(f'{base.name}_metadata.json'),
        'config': base.with_name(f'{base.name}_config.yaml'),
        'runtime_config': base.with_name(f'{base.name}_resolved_runtime_config.yaml'),
        'predictions': base.with_name(f'{base.name}_predictions.npy'),
        'targets': base.with_name(f'{base.name}_targets.npy'),
        'strategy_returns': base.with_name(f'{base.name}_strategy_returns.npy'),
    }


def _first_n_list(tensor: torch.Tensor, n: int = 20) -> list[float]:
    return [float(value) for value in tensor[:n].tolist()]


def _first_n_signs(tensor: torch.Tensor, n: int = 20) -> list[int]:
    return [int(value) for value in tensor[:n].tolist()]


def _non_finite_count(tensor: torch.Tensor) -> int:
    return int((~torch.isfinite(tensor)).sum().item())


def _is_invalid_run(prediction: torch.Tensor, target: torch.Tensor) -> bool:
    return _non_finite_count(prediction) > 0 or _non_finite_count(target) > 0


def _build_diagnostics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    debug_financial_metrics: dict[str, Any],
    financial_prediction: torch.Tensor | None = None,
    financial_target: torch.Tensor | None = None,
    financial_metrics_input_scale: str = 'raw_unscaled_target_log_return_h5',
) -> dict[str, Any]:
    prediction_signs = torch.sign(torch.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0))
    target_signs = torch.sign(torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0))
    diagnostics = {
        'run_status': 'invalid_non_finite_outputs' if _is_invalid_run(prediction, target) else 'ok',
        'invalid_reason': 'Model outputs or targets contain NaN/Inf values.' if _is_invalid_run(prediction, target) else None,
        'non_finite_prediction_count': _non_finite_count(prediction),
        'non_finite_target_count': _non_finite_count(target),
        'prediction_mean': float(prediction.mean().item()) if prediction.numel() else None,
        'prediction_std': float(prediction.std(unbiased=False).item()) if prediction.numel() else None,
        'target_mean': float(target.mean().item()) if target.numel() else None,
        'target_std': float(target.std(unbiased=False).item()) if target.numel() else None,
        'positive_prediction_count': int((prediction > 0).sum().item()),
        'negative_prediction_count': int((prediction < 0).sum().item()),
        'zero_prediction_count': int((prediction == 0).sum().item()),
        'prediction_scale': 'standardized_model_space',
        'target_scale': 'standardized_model_space',
        'financial_metrics_input_scale': financial_metrics_input_scale,
        'strategy_returns_scale': financial_metrics_input_scale,
        'first_20_predictions': _first_n_list(prediction),
        'first_20_targets': _first_n_list(target),
        'first_20_prediction_signs': _first_n_signs(prediction_signs),
        'first_20_target_signs': _first_n_signs(target_signs),
        'debug_only_financial_metrics': debug_financial_metrics,
    }
    if financial_prediction is not None and financial_target is not None:
        diagnostics['first_20_predictions_unscaled'] = _first_n_list(financial_prediction)
        diagnostics['first_20_targets_unscaled'] = _first_n_list(financial_target)
    return diagnostics


def _resolved_model_config_path(run_config: dict[str, Any], model_name: str) -> str:
    configured_path = run_config.get('model', {}).get('config')
    expected_suffix = f'configs/model/{model_name}.yaml'
    if configured_path == expected_suffix:
        return configured_path
    return expected_suffix


def _resolved_runtime_config(
    payload: dict[str, Any],
    model_name: str,
    model_config: dict[str, Any],
    data_settings: dict[str, Any],
    split: str,
    batch_size: int,
    num_workers: int,
    checkpoint_path: str | Path,
    artifact_paths: dict[str, Path],
) -> dict[str, Any]:
    runtime_config = dict(payload.get('config', {}))
    runtime_config['model'] = {
        **runtime_config.get('model', {}),
        'name': model_name,
        'config': _resolved_model_config_path(runtime_config, model_name),
        'resolved_config': model_config,
    }
    runtime_config['data'] = {
        **runtime_config.get('data', {}),
        **data_settings,
    }
    runtime_config['evaluation'] = {
        'checkpoint_path': str(checkpoint_path),
        'split': split,
        'batch_size': batch_size,
        'num_workers': num_workers,
        'metrics_path': str(artifact_paths['metrics']),
        'diagnostics_path': str(artifact_paths['diagnostics']),
        'predictions_path': str(artifact_paths['predictions']),
        'targets_path': str(artifact_paths['targets']),
        'strategy_returns_path': str(artifact_paths['strategy_returns']),
    }
    return runtime_config


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    model_name: str | None = None,
    device: str | torch.device = 'cpu',
    strict_load: bool = True,
    use_model_object: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a dense or pruned checkpoint into a PyTorch model."""
    resolved_device = _as_device(device)
    payload = load_checkpoint(checkpoint_path, map_location=resolved_device)
    if use_model_object and payload.get('model_object') is not None:
        model = payload['model_object']
        model.to(resolved_device)
        model.eval()
        return model, payload

    resolved_model_name = checkpoint_model_name(payload, model_name)
    model_config = checkpoint_model_config(payload)
    model = build_model(resolved_model_name, model_config)
    import_error = getattr(model, 'import_error', None)
    if import_error is not None:
        raise RuntimeError(
            f'Model {resolved_model_name} requires TSLib class {getattr(model, "tslib_class_path", "unknown")}, '
            f'but it could not be imported: {import_error}'
        )
    model.load_state_dict(payload['model_state_dict'], strict=strict_load)
    model.to(resolved_device)
    model.eval()
    return model, payload


def resolve_data_settings(
    payload: dict[str, Any],
    dataset: str | None = None,
    data_path: str | Path | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    require_data_path: bool = True,
) -> dict[str, Any]:
    """Resolve evaluation dataset settings from CLI overrides and checkpoint metadata."""
    data_config = checkpoint_data_config(payload)
    model_config = checkpoint_model_config(payload)
    dataset_name = dataset or data_config.get('dataset_name') or payload.get('config', {}).get('dataset') or 'unknown_dataset'
    resolved_data_path = data_path or data_config.get('processed_path')
    if require_data_path and not resolved_data_path:
        raise ValueError('No processed data path found. Pass --data_path.')
    resolved_target = target_column or data_config.get('target_column') or DEFAULT_TARGET_COLUMN
    resolved_lookback = int(lookback or data_config.get('lookback') or model_config.get('lookback') or 60)
    return {
        'dataset_name': str(dataset_name),
        'data_path': str(resolved_data_path) if resolved_data_path else None,
        'target_column': str(resolved_target),
        'lookback': resolved_lookback,
    }


def resolve_checkpoint_evaluation_settings(
    payload: dict[str, Any],
    dataset: str | None = None,
    data_path: str | Path | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    require_data_path: bool = True,
) -> dict[str, Any]:
    """Resolve the exact loader settings shared by dense evaluation and benchmarks."""
    data_settings = resolve_data_settings(
        payload,
        dataset=dataset,
        data_path=data_path,
        target_column=target_column,
        lookback=lookback,
        require_data_path=require_data_path,
    )
    dataset_metadata = payload.get('dataset_metadata') or {}
    return {
        'data_settings': data_settings,
        'feature_columns': dataset_metadata.get('feature_columns'),
        'window_config': dataset_window_config(
            checkpoint_model_config(payload),
            bool(dataset_metadata.get('tslib_compat', False)),
        ),
    }


def _target_inverse_transform(payload: dict[str, Any], dataset_spec: DatasetSpec) -> dict[str, Any]:
    """Resolve how to map model-space target values back to raw target returns."""
    feature_index = dataset_spec.target_feature_index
    if feature_index is None:
        try:
            feature_index = dataset_spec.feature_columns.index(dataset_spec.target_column)
        except ValueError:
            return {
                'applied': False,
                'reason': 'target_already_raw_unscaled',
                'target_column': dataset_spec.target_column,
                'reported_target_column': dataset_spec.target_column,
                'feature_index': None,
                'mean': None,
                'std': None,
                'mean_multiplier': 1,
            }

    if dataset_spec.feature_means is None or dataset_spec.feature_stds is None:
        return {
            'applied': False,
            'reason': 'feature_standardization_metadata_unavailable',
            'target_column': dataset_spec.target_column,
            'reported_target_column': dataset_spec.target_column,
            'feature_index': feature_index,
            'mean': None,
            'std': None,
            'mean_multiplier': 1,
        }

    transform = {
        'applied': True,
        'reason': 'inverse_standard_scaling',
        'target_column': dataset_spec.target_column,
        'reported_target_column': dataset_spec.target_column,
        'feature_index': feature_index,
        'mean': float(dataset_spec.feature_means[feature_index]),
        'std': float(dataset_spec.feature_stds[feature_index]),
        'mean_multiplier': 1,
    }

    data_config = dict(payload.get('config', {}).get('data', {}))
    objective_target_column = data_config.get('objective_target_column')
    training_target_column = data_config.get('target_column')
    objective_horizon = data_config.get('objective_horizon')
    if objective_target_column and training_target_column and objective_target_column != training_target_column and objective_horizon:
        transform.update(
            {
                'reason': 'sum_of_standardized_daily_log_returns',
                'reported_target_column': str(objective_target_column),
                'training_target_column': str(training_target_column),
                'mean_multiplier': int(objective_horizon),
                'horizon': int(objective_horizon),
            }
        )
    return transform


def _inverse_transform_target(values: torch.Tensor, transform: dict[str, Any]) -> torch.Tensor:
    tensor = values.detach().float().cpu()
    if not bool(transform.get('applied')):
        return tensor
    mean_multiplier = float(transform.get('mean_multiplier', 1))
    return tensor * float(transform['std']) + mean_multiplier * float(transform['mean'])


def build_evaluation_loader(
    data_path: str | Path,
    target_column: str,
    lookback: int,
    split: str = 'test',
    batch_size: int = 32,
    num_workers: int = 0,
    feature_columns: list[str] | None = None,
    window_config: dict[str, Any] | None = None,
) -> tuple[DataLoader, DatasetSpec]:
    """Build a dataloader for one chronological split."""
    frame = load_processed(data_path)
    split_datasets, dataset_spec = build_split_datasets(
        frame,
        target_column=target_column,
        lookback=lookback,
        feature_columns=feature_columns,
        **(window_config or {}),
    )
    if split not in split_datasets:
        raise ValueError(f'Split {split!r} not found. Available splits: {sorted(split_datasets)}')
    dataset = split_datasets[split]
    if len(dataset) == 0:
        raise ValueError(f'Split {split!r} produced no evaluation windows.')
    return build_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers), dataset_spec


def make_synthetic_batch(
    model_config: dict[str, Any],
    batch_size: int,
    device: str | torch.device = 'cpu',
) -> dict[str, torch.Tensor]:
    """Build a deterministic synthetic batch for benchmark-only fallback use."""
    resolved_device = _as_device(device)
    lookback = int(model_config.get('lookback') or model_config.get('seq_len') or 60)
    input_dim = int(model_config.get('input_dim') or model_config.get('enc_in') or 1)
    output_dim = int(model_config.get('output_dim') or model_config.get('c_out') or 1)
    return {
        'x': torch.zeros(batch_size, lookback, input_dim, device=resolved_device),
        'y': torch.zeros(batch_size, output_dim, device=resolved_device),
    }


def first_batch(loader: DataLoader) -> dict[str, Any]:
    """Return the first batch from a non-empty dataloader."""
    try:
        return next(iter(loader))
    except StopIteration as exc:
        raise ValueError('Dataloader produced no batches.') from exc


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    model_name: str | None = None,
    dataset: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    device: str | torch.device = 'auto',
    output_path: str | Path | None = None,
    strict_load: bool = True,
    use_model_object: bool = True,
    max_batches: int | None = None,
    seed: int = DEFAULT_EVALUATION_SEED,
) -> dict[str, Any]:
    """Evaluate a dense or pruned checkpoint on one data split.

    This is the single evaluator used for dense baselines, pruned checkpoints,
    and dense-reference generation (see `src/riskaware_pruning/pruning/dense_reference.py`).
    Sharing one function is what makes strict dense-consistency checks
    meaningful: any two calls with identical arguments run the identical
    deterministic pipeline (seeding, `model.eval()`, `no_grad`, `shuffle=False`
    dataloaders).
    """
    configure_deterministic_evaluation(seed)
    resolved_device = _as_device(device)
    model, payload = load_model_from_checkpoint(
        checkpoint_path,
        model_name=model_name,
        device=resolved_device,
        strict_load=strict_load,
        use_model_object=use_model_object,
    )
    resolved_model_name = checkpoint_model_name(payload, model_name)
    model_config = checkpoint_model_config(payload)
    data_config = checkpoint_data_config(payload)
    loader_settings = resolve_checkpoint_evaluation_settings(
        payload,
        dataset=dataset,
        data_path=data_path,
        target_column=target_column,
        lookback=lookback,
        require_data_path=True,
    )
    data_settings = loader_settings['data_settings']
    loader, dataset_spec = build_evaluation_loader(
        data_settings['data_path'],
        target_column=data_settings['target_column'],
        lookback=data_settings['lookback'],
        split=split,
        batch_size=batch_size,
        num_workers=num_workers,
        feature_columns=loader_settings['feature_columns'],
        window_config=loader_settings['window_config'],
    )
    evaluation = evaluate_outputs(model, loader, resolved_device, max_batches=max_batches)
    prediction_tensor = evaluation['predictions'].detach().float().cpu()
    target_tensor = evaluation['targets'].detach().float().cpu()
    model_space_metrics: dict[str, Any] = dict(evaluation['metrics'])
    target_inverse_transform = _target_inverse_transform(payload, dataset_spec)
    target_already_raw = target_inverse_transform.get('reason') == 'target_already_raw_unscaled'
    if not bool(target_inverse_transform.get('applied')) and not target_already_raw:
        raise ValueError(
            'Financial metrics must be computed on raw unscaled target returns, '
            f'but inverse-transform metadata is unavailable for {dataset_spec.target_column!r}.'
        )
    reported_target_column = str(target_inverse_transform.get('reported_target_column', data_settings['target_column']))
    financial_metrics_input_scale = f"raw_unscaled_{reported_target_column}"
    # Keep regression metrics on model-space standardized values, but always
    # inverse-transform financial-metric inputs back to raw target returns.
    financial_prediction_tensor = _inverse_transform_target(prediction_tensor, target_inverse_transform)
    financial_target_tensor = _inverse_transform_target(target_tensor, target_inverse_transform)
    financial_inputs = financial_metric_inputs(financial_prediction_tensor, financial_target_tensor)
    financial_metric_values = financial_metrics(financial_prediction_tensor, financial_target_tensor)
    real_return_metrics = regression_metrics(financial_prediction_tensor, financial_target_tensor)
    strategy_returns = financial_inputs['strategy_returns'].detach().float().cpu()
    invalid_run = _is_invalid_run(prediction_tensor, target_tensor)
    metrics: dict[str, Any] = {
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_type': checkpoint_kind(payload),
        'dataset': data_settings['dataset_name'],
        'split': split,
        'target_column': reported_target_column,
        'training_target_column': data_settings['target_column'],
        'objective_target_column': data_config.get('objective_target_column') or reported_target_column,
        'objective_horizon': data_config.get('objective_horizon'),
        'lookback': data_settings['lookback'],
        'batch_size': batch_size,
        'windows': len(loader.dataset),
        'num_batches_evaluated': int(evaluation.get('num_batches_evaluated', 0)),
        'num_values_evaluated': int(evaluation.get('num_values_evaluated', 0)),
        'num_test_batches': int(evaluation.get('num_batches_evaluated', 0)),
        'num_test_examples': int(evaluation.get('num_values_evaluated', 0)),
        'max_eval_batches': max_batches,
        'feature_columns': dataset_spec.feature_columns,
        'parameter_count': count_parameters(model),
        'sparsity': sparsity(model),
        'pruning_method': payload.get('pruning_method'),
        'target_sparsity': payload.get('target_sparsity'),
        'achieved_sparsity': payload.get('achieved_sparsity'),
        'run_status': 'invalid_non_finite_outputs' if invalid_run else 'ok',
        'invalid_reason': 'Model outputs or targets contain NaN/Inf values.' if invalid_run else None,
        'non_finite_prediction_count': _non_finite_count(prediction_tensor),
        'non_finite_target_count': _non_finite_count(target_tensor),
        'prediction_target_scale': 'standardized_model_space',
        'financial_metrics_input_scale': financial_metrics_input_scale,
        'strategy_returns_scale': financial_metrics_input_scale,
        'financial_metrics_inverse_transform': target_inverse_transform,
        'metric_scale': 'real_return',
        'model_space_mse': None if invalid_run else model_space_metrics.get('mse'),
        'model_space_mae': None if invalid_run else model_space_metrics.get('mae'),
        'mse': None if invalid_run else real_return_metrics.get('mse'),
        'mae': None if invalid_run else real_return_metrics.get('mae'),
        'directional_accuracy': None if invalid_run else financial_metric_values.get('directional_accuracy'),
        'directional_accuracy_zero_handling': financial_metric_values.get('directional_accuracy_zero_handling'),
        'strategy_sortino_ratio': None if invalid_run else financial_metric_values.get('strategy_sortino_ratio'),
        'strategy_downside_deviation': None if invalid_run else financial_metric_values.get('strategy_downside_deviation'),
        'strategy_max_drawdown': None if invalid_run else financial_metric_values.get('strategy_max_drawdown'),
        'strategy_return_count': int(strategy_returns.numel()),
        # Always populated (not gated on output_path) so strict dense-consistency
        # checks can report sample-level mismatches without a second eval pass.
        'first_20_predictions': _first_n_list(financial_prediction_tensor),
        'first_20_targets': _first_n_list(financial_target_tensor),
        'first_20_prediction_signs': _first_n_signs(torch.sign(financial_prediction_tensor)),
        'first_20_target_signs': _first_n_signs(torch.sign(financial_target_tensor)),
    }
    if invalid_run:
        metrics['debug_only'] = {
            'model_space_metrics_from_current_code_path': model_space_metrics,
            'real_return_regression_metrics': real_return_metrics,
            'financial_metrics_on_unscaled_returns': financial_metric_values,
            'strategy_returns_path': None,
        }
    if output_path is not None:
        artifact_paths = _artifact_paths(output_path)
        wrapper_diagnostics = _wrapper_diagnostics(model)
        runtime_config = _resolved_runtime_config(
            payload=payload,
            model_name=resolved_model_name,
            model_config=model_config,
            data_settings=data_settings,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            checkpoint_path=checkpoint_path,
            artifact_paths=artifact_paths,
        )
        metrics.update(
            {
                'predictions_path': str(artifact_paths['predictions']),
                'targets_path': str(artifact_paths['targets']),
                'strategy_returns_path': str(artifact_paths['strategy_returns']),
                'diagnostics_path': str(artifact_paths['diagnostics']),
                'metadata_path': str(artifact_paths['metadata']),
                'config_path': str(artifact_paths['config']),
                'resolved_runtime_config_path': str(artifact_paths['runtime_config']),
            }
        )
        if invalid_run:
            metrics['debug_only']['strategy_returns_path'] = str(artifact_paths['strategy_returns'])
        write_json(artifact_paths['metrics'], metrics)
        write_npy(artifact_paths['predictions'], prediction_tensor.numpy())
        write_npy(artifact_paths['targets'], target_tensor.numpy())
        write_npy(artifact_paths['strategy_returns'], strategy_returns.numpy())
        write_json(
            artifact_paths['diagnostics'],
            _build_diagnostics(
                prediction_tensor,
                target_tensor,
                financial_metric_values,
                financial_prediction=financial_prediction_tensor,
                financial_target=financial_target_tensor,
                financial_metrics_input_scale=metrics['financial_metrics_input_scale'],
            ),
        )
        write_yaml(artifact_paths['config'], runtime_config)
        write_yaml(artifact_paths['runtime_config'], runtime_config)
        write_json(
            artifact_paths['metadata'],
            {
                'checkpoint_path': str(checkpoint_path),
                'checkpoint_type': checkpoint_kind(payload),
                'run_status': metrics['run_status'],
                'invalid_reason': metrics['invalid_reason'],
                'non_finite_prediction_count': metrics['non_finite_prediction_count'],
                'non_finite_target_count': metrics['non_finite_target_count'],
                'model': {
                    'name': resolved_model_name,
                    'config': runtime_config.get('model', {}).get('config'),
                    'resolved_config': model_config,
                    'wrapper_diagnostics': wrapper_diagnostics,
                },
                'evaluation': {
                    'split': split,
                    'batch_size': batch_size,
                    'num_workers': num_workers,
                    'data_settings': data_settings,
                    'feature_columns': dataset_spec.feature_columns,
                    'window_config': loader_settings['window_config'],
                    'metric_scale': metrics['metric_scale'],
                    'prediction_target_scale': metrics['prediction_target_scale'],
                    'financial_metrics_input_scale': metrics['financial_metrics_input_scale'],
                    'strategy_returns_scale': metrics['strategy_returns_scale'],
                    'financial_metrics_inverse_transform': target_inverse_transform,
                    'artifact_paths': {key: str(value) for key, value in artifact_paths.items()},
                },
            },
        )
    return metrics


NAIVE_BASELINES = ('predict_zero', 'persistence_last_value')


def evaluate_naive_baseline(
    baseline: str,
    checkpoint_path: str | Path,
    data_path: str | Path | None = None,
    split: str = 'test',
    dataset: str | None = None,
    target_column: str | None = None,
    lookback: int | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a naive, model-free forecasting baseline (Phase 1.4).

    `checkpoint_path` is any dense checkpoint for this (dataset), used only to
    resolve data settings (path, target column, lookback, feature columns) and
    the target inverse-transform metadata -- no model weights are loaded or used.
    Predictions are computed directly, then pushed through the *exact same*
    inverse-transform + `regression_metrics`/`financial_metrics` pipeline as
    `evaluate_checkpoint`, so these baselines are comparable number-for-number
    with every real model's row.

    - `predict_zero`: always predicts zero return.
    - `persistence_last_value`: predicts the last observed (most recent lookback
      timestep) value of the target feature, i.e. a random-walk/persistence
      forecast.
    """
    if baseline not in NAIVE_BASELINES:
        raise ValueError(f'Unknown naive baseline {baseline!r}. Use one of {NAIVE_BASELINES}.')

    payload = load_checkpoint(checkpoint_path, map_location='cpu')
    data_config = checkpoint_data_config(payload)
    loader_settings = resolve_checkpoint_evaluation_settings(
        payload,
        dataset=dataset,
        data_path=data_path,
        target_column=target_column,
        lookback=lookback,
        require_data_path=True,
    )
    data_settings = loader_settings['data_settings']
    loader, dataset_spec = build_evaluation_loader(
        data_settings['data_path'],
        target_column=data_settings['target_column'],
        lookback=data_settings['lookback'],
        split=split,
        batch_size=batch_size,
        num_workers=num_workers,
        feature_columns=loader_settings['feature_columns'],
        window_config=loader_settings['window_config'],
    )
    target_feature_index = dataset_spec.target_feature_index
    if baseline == 'persistence_last_value' and target_feature_index is None:
        raise ValueError(
            'persistence_last_value requires dataset_spec.target_feature_index to read the last '
            'observed value, but it is unavailable for this checkpoint/dataset.'
        )

    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    num_batches_evaluated = 0
    for batch in loader:
        if max_batches is not None and num_batches_evaluated >= max_batches:
            break
        x = batch['x']
        y = batch['y']
        if baseline == 'predict_zero':
            prediction = torch.zeros_like(y)
        else:
            last_value = x[:, -1, target_feature_index]
            prediction = last_value.reshape(-1, *([1] * (y.dim() - 1))).expand_as(y).clone()
        predictions.append(prediction.detach().float().cpu().reshape(-1))
        targets.append(y.detach().float().cpu().reshape(-1))
        num_batches_evaluated += 1

    if not predictions:
        raise ValueError(f'Naive baseline {baseline!r} evaluation produced no batches.')
    prediction_tensor = torch.cat(predictions)
    target_tensor = torch.cat(targets)
    num_values_evaluated = int(target_tensor.numel())

    target_inverse_transform = _target_inverse_transform(payload, dataset_spec)
    target_already_raw = target_inverse_transform.get('reason') == 'target_already_raw_unscaled'
    if not bool(target_inverse_transform.get('applied')) and not target_already_raw:
        raise ValueError(
            'Financial metrics must be computed on raw unscaled target returns, but '
            f'inverse-transform metadata is unavailable for {dataset_spec.target_column!r}.'
        )
    reported_target_column = str(target_inverse_transform.get('reported_target_column', data_settings['target_column']))
    financial_prediction_tensor = _inverse_transform_target(prediction_tensor, target_inverse_transform)
    financial_target_tensor = _inverse_transform_target(target_tensor, target_inverse_transform)
    financial_metric_values = financial_metrics(financial_prediction_tensor, financial_target_tensor)
    real_return_metrics = regression_metrics(financial_prediction_tensor, financial_target_tensor)
    invalid_run = _is_invalid_run(prediction_tensor, target_tensor)

    return {
        'baseline': baseline,
        'dataset': data_settings['dataset_name'],
        'split': split,
        'target_column': reported_target_column,
        'lookback': data_settings['lookback'],
        'batch_size': batch_size,
        'num_test_batches': num_batches_evaluated,
        'num_test_examples': num_values_evaluated,
        'run_status': 'invalid_non_finite_outputs' if invalid_run else 'ok',
        'invalid_reason': 'Baseline outputs or targets contain NaN/Inf values.' if invalid_run else None,
        'metric_scale': 'real_return',
        'mse': None if invalid_run else real_return_metrics.get('mse'),
        'mae': None if invalid_run else real_return_metrics.get('mae'),
        'directional_accuracy': None if invalid_run else financial_metric_values.get('directional_accuracy'),
        'strategy_sortino_ratio': None if invalid_run else financial_metric_values.get('strategy_sortino_ratio'),
        'strategy_downside_deviation': None if invalid_run else financial_metric_values.get('strategy_downside_deviation'),
        'strategy_max_drawdown': None if invalid_run else financial_metric_values.get('strategy_max_drawdown'),
        'parameter_count': 0,
        'sparsity': 0.0,
    }
