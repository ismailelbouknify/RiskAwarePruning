"""Training losses."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error loss."""
    return nn.functional.mse_loss(prediction, target)


def _match_weight_dims(weights: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    while weights.ndim < loss.ndim:
        weights = weights.unsqueeze(-1)
    return weights


def weighted_mse_loss(prediction: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted MSE used later by risk-aware pruning variants."""
    loss = (prediction - target).pow(2)
    weights = _match_weight_dims(weights, loss)
    return (loss * weights).mean()


def downside_weighted_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    downside_multiplier: float = 2.0,
) -> torch.Tensor:
    """Weighted MSE with extra emphasis on samples with negative realized returns.

    Financial mistakes on negative-return samples (missed downside moves) are
    usually more costly than symmetric MSE implies, so this scales the squared
    error by `1 + downside_multiplier` on samples where `target < 0`.
    """
    loss = (prediction - target).pow(2)
    weights = _match_weight_dims(weights, loss)
    downside_mask = (target < 0).to(dtype=loss.dtype)
    downside_boost = 1.0 + float(downside_multiplier) * downside_mask
    return (loss * weights * downside_boost).mean()


def _smooth_direction_penalty(
    prediction: torch.Tensor,
    target: torch.Tensor,
    direction_temperature: float,
) -> torch.Tensor:
    """Differentiable proxy for directional disagreement.

    `torch.sign(prediction)` has zero gradient almost everywhere, so this uses
    `tanh(direction_temperature * prediction)` as a smooth sign proxy. `target`
    only contributes its sign, which carries no gradient, so the penalty stays
    differentiable with respect to `prediction`.
    """
    direction_proxy = torch.tanh(float(direction_temperature) * prediction)
    target_sign = torch.sign(target).detach()
    return torch.relu(-direction_proxy * target_sign)


def direction_weighted_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    direction_penalty_weight: float = 0.5,
    direction_temperature: float = 10.0,
) -> torch.Tensor:
    """Weighted MSE plus a smooth directional-disagreement penalty."""
    mse_component = (prediction - target).pow(2)
    weights = _match_weight_dims(weights, mse_component)
    mse_term = (mse_component * weights).mean()
    direction_term = (_smooth_direction_penalty(prediction, target, direction_temperature) * weights).mean()
    return mse_term + float(direction_penalty_weight) * direction_term


def hybrid_financial_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    downside_multiplier: float = 2.0,
    direction_penalty_weight: float = 0.5,
    direction_temperature: float = 10.0,
) -> torch.Tensor:
    """Combine magnitude accuracy, downside risk, and direction into one loss.

    `hybrid_financial` is deliberately a sum of three differentiable, bounded
    components rather than anything relying on a hard non-differentiable sign:
    plain MSE for magnitude accuracy, a downside-weighted MSE term for
    negative-return mistakes, and a smooth direction penalty (see
    `_smooth_direction_penalty`). All hyperparameters are configuration-only
    and are never selected using test-set financial metrics.
    """
    squared_error = (prediction - target).pow(2)
    weights = _match_weight_dims(weights, squared_error)
    mse_term = (squared_error * weights).mean()
    downside_mask = (target < 0).to(dtype=squared_error.dtype)
    downside_term = (squared_error * weights * downside_mask).mean()
    direction_term = (_smooth_direction_penalty(prediction, target, direction_temperature) * weights).mean()
    return mse_term + float(downside_multiplier) * downside_term + float(direction_penalty_weight) * direction_term


RiskLossFn = Callable[..., torch.Tensor]

RISK_LOSS_REGISTRY: dict[str, RiskLossFn] = {
    'weighted_mse': weighted_mse_loss,
    'downside_weighted_mse': downside_weighted_mse_loss,
    'direction_weighted_mse': direction_weighted_mse_loss,
    'hybrid_financial': hybrid_financial_loss,
}


def available_risk_loss_types() -> list[str]:
    """Return available risk-aware scoring loss names."""
    return sorted(RISK_LOSS_REGISTRY)


def get_risk_loss_fn(name: str) -> RiskLossFn:
    """Resolve a risk-aware scoring loss by config name."""
    key = str(name).lower()
    if key not in RISK_LOSS_REGISTRY:
        raise KeyError(f'Unknown risk_loss_type {name!r}. Available: {available_risk_loss_types()}')
    return RISK_LOSS_REGISTRY[key]
