"""Dense model training loop."""

from __future__ import annotations

from contextlib import nullcontext
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from riskaware_pruning.training.checkpointing import save_dense_checkpoint
from riskaware_pruning.training.losses import mse_loss
from riskaware_pruning.training.metrics import count_parameters, financial_metric_inputs, financial_metrics, sparsity

TSLIB_TRAINING_DEFAULTS: dict[str, Any] = {
    'learning_rate': 1e-4,
    'weight_decay': 0.0,
    'epochs': 10,
    'loss': 'MSE',
    'lradj': 'type1',
    'use_amp': False,
    'patience': 10,
    'restore_best_checkpoint_before_test': True,
}


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a dense training run."""

    checkpoint_path: Path
    best_epoch: int
    best_val_mse: float
    metrics: dict[str, Any]


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move tensor values in a batch to the selected device."""
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _raise_non_finite(name: str, tensor: torch.Tensor, *, batch_index: int | None = None) -> None:
    count = int((~torch.isfinite(tensor)).sum().item())
    location = f' in batch {batch_index}' if batch_index is not None else ''
    raise ValueError(f'{name}{location} contains {count} non-finite values.')


def _assert_finite_tensor(name: str, tensor: torch.Tensor, *, batch_index: int | None = None) -> None:
    if not torch.isfinite(tensor).all():
        _raise_non_finite(name, tensor, batch_index=batch_index)


def _assert_finite_batch(batch: dict[str, Any], *, batch_index: int | None = None) -> None:
    for key, value in batch.items():
        if torch.is_tensor(value):
            _assert_finite_tensor(f'batch[{key!r}]', value, batch_index=batch_index)


def _target_from_batch(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    getter = getattr(model, 'loss_target', None)
    if callable(getter):
        return getter(batch)
    return batch['y']


def _select_loss_fn(training_config: dict[str, Any]) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    loss_name = str(training_config.get('loss', TSLIB_TRAINING_DEFAULTS['loss'])).upper()
    if loss_name != 'MSE':
        raise ValueError(f'Unsupported dense training loss {loss_name!r}; only MSE is supported.')
    return mse_loss


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler | None,
) -> float:
    model.train()
    losses: list[float] = []
    for batch_index, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        _assert_finite_batch(batch, batch_index=batch_index)
        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.autocast(device_type=device.type, dtype=torch.float16)
            if use_amp and device.type == 'cuda'
            else nullcontext()
        )
        with autocast_context:
            prediction = model(batch)
            target = _target_from_batch(model, batch)
            _assert_finite_tensor('prediction', prediction, batch_index=batch_index)
            _assert_finite_tensor('target', target, batch_index=batch_index)
            loss = loss_fn(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError(f'train loss became non-finite in batch {batch_index}: {float(loss.detach().cpu())}')
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                _raise_non_finite(f'gradient[{name}]', parameter.grad, batch_index=batch_index)
            if not torch.isfinite(parameter).all():
                _raise_non_finite(f'parameter[{name}]', parameter, batch_index=batch_index)
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise ValueError('Training loader produced no batches.')
    return float(sum(losses) / len(losses))


@torch.no_grad()
def evaluate_outputs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a model and return scalar metrics plus the exact current-run outputs."""
    if max_batches is not None and max_batches < 1:
        raise ValueError('max_batches must be at least 1 when provided.')
    model.eval()
    total_examples = 0
    sum_squared = 0.0
    sum_absolute = 0.0
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    processed_batches = 0
    for batch_index, batch in enumerate(loader, start=1):
        if max_batches is not None and processed_batches >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        _assert_finite_batch(batch, batch_index=batch_index)
        prediction = model(batch)
        target = _target_from_batch(model, batch)
        _assert_finite_tensor('prediction', prediction, batch_index=batch_index)
        _assert_finite_tensor('target', target, batch_index=batch_index)
        error = prediction - target
        total_examples += int(target.numel())
        sum_squared += float(error.pow(2).sum().detach().cpu())
        sum_absolute += float(error.abs().sum().detach().cpu())
        predictions.append(prediction.detach().reshape(-1).cpu())
        targets.append(target.detach().reshape(-1).cpu())
        processed_batches += 1

    if predictions:
        prediction_tensor = torch.cat(predictions)
        target_tensor = torch.cat(targets)
    else:
        prediction_tensor = torch.empty(0)
        target_tensor = torch.empty(0)

    if total_examples == 0:
        raise ValueError('Evaluation loader produced no predictions or targets.')

    metrics = {'mse': sum_squared / total_examples, 'mae': sum_absolute / total_examples}
    metrics.update(financial_metrics(prediction_tensor, target_tensor))
    strategy_inputs = financial_metric_inputs(prediction_tensor, target_tensor)
    return {
        'metrics': metrics,
        'predictions': prediction_tensor,
        'targets': target_tensor,
        'prediction_signs': strategy_inputs['prediction_signs'],
        'target_signs': strategy_inputs['target_signs'],
        'strategy_returns': strategy_inputs['strategy_returns'],
        'directional_accuracy_zero_handling': strategy_inputs['directional_accuracy_zero_handling'],
        'num_batches_evaluated': processed_batches,
        'num_values_evaluated': total_examples,
    }


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float | str | int]:
    """Evaluate TSLib-style batch-mean loss plus run-level diagnostics."""
    model.eval()
    mse_values: list[float] = []
    mae_values: list[float] = []
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for batch_index, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        _assert_finite_batch(batch, batch_index=batch_index)
        prediction = model(batch)
        target = _target_from_batch(model, batch)
        _assert_finite_tensor('prediction', prediction, batch_index=batch_index)
        _assert_finite_tensor('target', target, batch_index=batch_index)
        mse_value = float(nn.functional.mse_loss(prediction, target).detach().cpu())
        mae_value = float(nn.functional.l1_loss(prediction, target).detach().cpu())
        if not math.isfinite(mse_value):
            raise ValueError(f'validation loss became non-finite in batch {batch_index}: {mse_value}')
        if not math.isfinite(mae_value):
            raise ValueError(f'validation MAE became non-finite in batch {batch_index}: {mae_value}')
        mse_values.append(mse_value)
        mae_values.append(mae_value)
        predictions.append(prediction.detach().reshape(-1).cpu())
        targets.append(target.detach().reshape(-1).cpu())

    if predictions:
        prediction_tensor = torch.cat(predictions)
        target_tensor = torch.cat(targets)
    else:
        raise ValueError('Validation loader produced no predictions or targets.')

    metrics: dict[str, float | str | int] = {
        'mse': float(sum(mse_values) / len(mse_values)),
        'mae': float(sum(mae_values) / len(mae_values)),
    }
    metrics.update(financial_metrics(prediction_tensor, target_tensor))
    return metrics


def train_dense_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    training_config: dict[str, Any],
    checkpoint_dir: str | Path,
    device: torch.device,
    model_config: dict[str, Any],
    run_config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> TrainingResult:
    """Train a dense model and save the best validation checkpoint."""
    model.to(device)
    base_learning_rate = float(training_config.get('learning_rate', TSLIB_TRAINING_DEFAULTS['learning_rate']))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=base_learning_rate,
        weight_decay=float(training_config.get('weight_decay', TSLIB_TRAINING_DEFAULTS['weight_decay'])),
    )
    epochs = int(training_config.get('epochs', TSLIB_TRAINING_DEFAULTS['epochs']))
    patience_value = training_config.get('patience', TSLIB_TRAINING_DEFAULTS['patience'])
    patience = int(patience_value) if patience_value not in (None, '') else None
    if patience is not None and patience < 1:
        patience = None
    use_amp = bool(training_config.get('use_amp', TSLIB_TRAINING_DEFAULTS['use_amp'])) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if device.type == 'cuda' else None
    loss_fn = _select_loss_fn(training_config)
    best_val_mse = math.inf
    best_epoch = -1
    best_checkpoint: Path | None = None
    history: list[dict[str, Any]] = []
    epochs_without_improvement = 0
    stopped_early = False

    print(
        f'Dense training configured for up to {epochs} epochs; '
        f'early stopping patience={patience if patience is not None else "disabled"}; '
        'best checkpoint selection uses validation MSE.'
    )

    for epoch in range(1, epochs + 1):
        train_mse = _run_train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            loss_fn=loss_fn,
            use_amp=use_amp,
            scaler=scaler,
        )
        val_metrics = evaluate_loss(model, val_loader, device)
        epoch_metrics = {
            'epoch': epoch,
            'train_mse': train_mse,
            'val_mse': val_metrics['mse'],
            'val_mae': val_metrics['mae'],
        }
        history.append(epoch_metrics)
        print(
            f"epoch={epoch} train_mse={train_mse:.6g} "
            f"val_mse={val_metrics['mse']:.6g} val_mae={val_metrics['mae']:.6g}"
        )

        val_mse = val_metrics['mse']
        improved = not math.isnan(val_mse) and val_mse < best_val_mse
        if improved:
            best_val_mse = val_mse
            best_epoch = epoch
            checkpoint_metrics = {
                'best_epoch': best_epoch,
                'best_val_mse': best_val_mse,
                'latest': epoch_metrics,
                'history': history,
                'parameter_count': count_parameters(model),
                'sparsity': sparsity(model),
            }
            best_checkpoint = save_dense_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_metric=best_val_mse,
                model_config=model_config,
                run_config=run_config,
                metrics=checkpoint_metrics,
                metadata=metadata,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience is not None and epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"early_stopping_triggered epoch={epoch} best_epoch={best_epoch} "
                f"best_val_mse={best_val_mse:.6g} patience={patience}"
            )
            break

    if best_checkpoint is None:
        raise ValueError('No finite validation checkpoint was produced during training.')

    metrics = {
        'best_epoch': best_epoch,
        'best_val_mse': best_val_mse,
        'latest': history[-1] if history else None,
        'history': history,
        'parameter_count': count_parameters(model),
        'sparsity': sparsity(model),
        'epochs_completed': len(history),
        'stopped_early': stopped_early,
        'patience': patience,
        'restore_best_checkpoint_before_test': bool(
            training_config.get('restore_best_checkpoint_before_test', TSLIB_TRAINING_DEFAULTS['restore_best_checkpoint_before_test'])
        ),
    }
    return TrainingResult(best_checkpoint, best_epoch, best_val_mse, metrics)
