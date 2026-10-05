"""Metrics for dense and eventually pruned forecasting models."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

ZERO_HANDLING_NOTE = (
    'Directional accuracy excludes zero realized returns from the denominator because realized '
    'direction is undefined for those cases. Zero predictions are kept and count as incorrect on '
    'non-zero targets because sign(0) does not match sign(target).'
)


def mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Mean squared error."""
    return float(nn.functional.mse_loss(prediction, target).detach().cpu())


def mae(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Mean absolute error."""
    return float(nn.functional.l1_loss(prediction, target).detach().cpu())


def _flatten_pair(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    prediction_flat = prediction.detach().float().reshape(-1).cpu()
    target_flat = target.detach().float().reshape(-1).cpu()
    if prediction_flat.numel() != target_flat.numel():
        raise ValueError(
            f'prediction and target must contain the same number of values; '
            f'got {prediction_flat.numel()} and {target_flat.numel()}'
        )
    return prediction_flat, target_flat


def financial_metric_inputs(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor | str]:
    """Build the exact flattened inputs used by the dense financial metrics.

    Directional accuracy is computed from flattened prediction/target signs after
    dropping any non-finite values. Sortino ratio and maximum drawdown are
    computed from the ordered `strategy_returns` stream defined here as
    `sign(prediction) * target`.
    """
    prediction_flat, target_flat = _flatten_pair(prediction, target)
    valid = torch.isfinite(prediction_flat) & torch.isfinite(target_flat)
    prediction_valid = prediction_flat[valid]
    target_valid = target_flat[valid]
    prediction_signs = torch.sign(prediction_valid)
    target_signs = torch.sign(target_valid)
    strategy_returns = prediction_signs * target_valid
    return {
        'prediction': prediction_valid,
        'target': target_valid,
        'prediction_signs': prediction_signs,
        'target_signs': target_signs,
        'strategy_returns': strategy_returns,
        'directional_accuracy_zero_handling': ZERO_HANDLING_NOTE,
    }


def directional_accuracy_from_signs(prediction_signs: torch.Tensor, target_signs: torch.Tensor) -> float:
    """Share of non-zero target signs matched by prediction signs.

    Targets equal to zero are excluded from the denominator. Prediction zeros are
    kept explicit: they count as incorrect whenever the corresponding target sign
    is non-zero because `sign(0) != sign(target)`.
    """
    valid = target_signs != 0
    if int(valid.sum()) == 0:
        return math.nan
    matches = prediction_signs[valid] == target_signs[valid]
    return float(matches.float().mean().item())


def directional_accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Share of non-zero target returns whose direction is predicted correctly."""
    inputs = financial_metric_inputs(prediction, target)
    return directional_accuracy_from_signs(inputs['prediction_signs'], inputs['target_signs'])


def downside_deviation(strategy_returns: torch.Tensor, target_return: float = 0.0) -> float:
    """Downside deviation of strategy returns below `target_return`.

    Factored out of `sortino_ratio` so validation-driven tuning can rank
    candidates on downside risk directly, not only through the Sortino ratio.
    """
    returns_flat = strategy_returns.detach().float().reshape(-1).cpu()
    returns_flat = returns_flat[torch.isfinite(returns_flat)]
    if returns_flat.numel() == 0:
        return math.nan
    excess_returns = returns_flat - float(target_return)
    downside_returns = torch.minimum(excess_returns, torch.zeros_like(excess_returns))
    return float(torch.sqrt(downside_returns.pow(2).mean()).item())


def sortino_ratio(strategy_returns: torch.Tensor, target_return: float = 0.0) -> float:
    """Sortino ratio from the exact ordered strategy-return inputs for the run."""
    returns_flat = strategy_returns.detach().float().reshape(-1).cpu()
    returns_flat = returns_flat[torch.isfinite(returns_flat)]
    if returns_flat.numel() == 0:
        return math.nan
    excess_returns = returns_flat - float(target_return)
    deviation = downside_deviation(strategy_returns, target_return)
    if math.isnan(deviation) or deviation == 0.0:
        return math.nan
    return float((excess_returns.mean() / deviation).item())


def max_drawdown(strategy_returns: torch.Tensor) -> float:
    """Maximum drawdown magnitude from the exact ordered strategy-return stream.

    The input is treated as a stream of log returns. We therefore form an equity
    curve with `exp(cumsum(strategy_returns))` before computing peak-to-trough
    drawdown.
    """
    returns_flat = strategy_returns.detach().float().reshape(-1).cpu()
    returns_flat = returns_flat[torch.isfinite(returns_flat)]
    if returns_flat.numel() == 0:
        return math.nan
    cumulative_log_returns = torch.cat([torch.zeros(1), torch.cumsum(returns_flat, dim=0)])
    equity_curve = torch.exp(cumulative_log_returns)
    running_peak = torch.cummax(equity_curve, dim=0).values
    drawdowns = 1.0 - (equity_curve / running_peak)
    return float(drawdowns.max().item())


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count model parameters."""
    params = model.parameters()
    if trainable_only:
        return sum(param.numel() for param in params if param.requires_grad)
    return sum(param.numel() for param in params)


def sparsity(model: nn.Module) -> float:
    """Compute unstructured zero-parameter sparsity as a general diagnostic."""
    total = 0
    zeros = 0
    for param in model.parameters():
        total += param.numel()
        zeros += int(torch.count_nonzero(param.detach() == 0).cpu())
    return float(zeros / total) if total else 0.0


def regression_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Compute the default dense forecasting metrics for a batch or epoch."""
    return {'mse': mse(prediction, target), 'mae': mae(prediction, target)}


def financial_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    """Compute financial diagnostics from the current run's predictions and targets."""
    inputs = financial_metric_inputs(prediction, target)
    strategy_returns = inputs['strategy_returns']
    return {
        'directional_accuracy': directional_accuracy_from_signs(inputs['prediction_signs'], inputs['target_signs']),
        'directional_accuracy_zero_handling': ZERO_HANDLING_NOTE,
        'strategy_sortino_ratio': sortino_ratio(strategy_returns),
        'strategy_downside_deviation': downside_deviation(strategy_returns),
        'strategy_max_drawdown': max_drawdown(strategy_returns),
        'strategy_return_count': int(strategy_returns.numel()),
    }
