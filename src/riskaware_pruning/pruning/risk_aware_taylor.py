"""RiskAwareTaylorV1: Taylor importance with financial risk sensitivity.

ABLATION / EXPERIMENTAL ONLY. This weighted-average V1 is superseded by the
final proposed method registered as `RiskAwareTaylor` (the unique-risk
protective method in `riskaware_pruning.pruning.risk_aware_taylor_v3`). It stays available
as the `RiskAwareTaylorV1` method for ablation studies and is excluded from
the main report tables. This module also hosts the shared helpers
(`_per_sample_target_series`, `_stress_mask`, `_rank_normalize`) reused by
the V2 ablation and the final method.

Extends first-order Taylor pruning with two additional gradient signals that
target the failure mode documented in Data.ipynb: standard pruning can improve
MSE while hurting the Sortino ratio and max drawdown. For each structured
group g, three importances are computed from the same calibration batches
(validation split only; pruning scores never see test data):

- predictive: gradients of the plain MSE loss (same loss as baseline Taylor);
- stress: gradients of a stress-weighted MSE, `mean((1 + lambda_stress *
  stress_t) * (y_hat_t - y_t)^2)`, where `stress_t = 1` when the rolling
  volatility of the calibration target (window `volatility_window`) is at or
  above its `stress_percentile` percentile;
- downside: gradients of a downside-weighted MSE, `mean((1 + lambda_downside *
  downside_t) * (y_hat_t - y_t)^2)`, where `downside_t = 1` when `y_t < 0`.

Each importance is `sum(|weight * grad|)` over the group's parameters. The
three scores are rank-normalized to [0, 1] across groups and combined as
`alpha * pred + beta * stress + gamma * downside` (weights must sum to 1);
the lowest-scoring groups are pruned first. Selection reuses the exact
parameter-matched budget shared by Random/Magnitude/LAMP/Taylor, so the
comparison is budget-fair. Masking only: weights are zeroed in place and no
structural compression is claimed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from riskaware_pruning.pruning.methods import (
    PruningContext,
    PruningOutcome,
    _discover,
    _prune_by_scores,
    taylor_group_scores,
)

METHOD_NAME = 'RiskAwareTaylorV1'

DEFAULTS: dict[str, float | int] = {
    'alpha': 0.5,
    'beta': 0.3,
    'gamma': 0.2,
    'volatility_window': 20,
    'stress_percentile': 80,
    'lambda_stress': 2.0,
    'lambda_downside': 1.5,
}


def _per_sample_target_series(
    model: nn.Module, batches: list[dict]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Per-batch target tensors plus one scalar per sample, in the batches'
    chronological order (the calibration loader is sequential)."""
    from riskaware_pruning.training.trainer import _target_from_batch

    per_batch = [_target_from_batch(model, dict(batch)).detach() for batch in batches]
    scalars = torch.cat([target.reshape(target.shape[0], -1).mean(dim=1) for target in per_batch])
    return per_batch, scalars


def _stress_mask(series: torch.Tensor, window: int, percentile: float) -> tuple[torch.Tensor, float]:
    """Rolling-volatility stress mask over the calibration target series.

    Position t is stress when the trailing `window`-observation std (available
    from t = window - 1 on) is at or above the `percentile` percentile of all
    rolling-volatility values; warm-up positions are never stress.
    """
    n = int(series.numel())
    mask = torch.zeros(n, dtype=series.dtype, device=series.device)
    if n < window + 1:
        print(
            f'[{METHOD_NAME}] WARNING: only {n} calibration samples for '
            f'volatility_window={window}; stress mask left empty.'
        )
        return mask, math.nan
    volatility = series.unfold(0, window, 1).std(dim=1)
    threshold = float(torch.quantile(volatility, float(percentile) / 100.0))
    mask[window - 1:] = (volatility >= threshold).to(mask.dtype)
    return mask, threshold


def _rank_normalize(scores: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    """Map scores to ranks scaled to [0, 1]; tied scores share their mean rank."""
    keys = sorted(scores, key=lambda key: (scores[key], key))
    n = len(keys)
    if n <= 1:
        return {key: 0.0 for key in keys}
    normalized: dict[tuple[str, int], float] = {}
    start = 0
    while start < n:
        stop = start
        while stop + 1 < n and scores[keys[stop + 1]] == scores[keys[start]]:
            stop += 1
        rank = (start + stop) / 2.0 / (n - 1)
        for key in keys[start:stop + 1]:
            normalized[key] = rank
        start = stop + 1
    return normalized


def prune_risk_aware_taylor(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Risk-aware Taylor pruning under the shared parameter-matched budget."""
    config = {**DEFAULTS, **{key: value for key, value in context.method_config.items() if value is not None}}
    alpha, beta, gamma = float(config['alpha']), float(config['beta']), float(config['gamma'])
    if abs(alpha + beta + gamma - 1.0) > 1e-6:
        raise ValueError(
            f'{METHOD_NAME} requires alpha + beta + gamma = 1.0; '
            f'got {alpha} + {beta} + {gamma} = {alpha + beta + gamma}.'
        )
    window = int(config['volatility_window'])
    percentile = float(config['stress_percentile'])
    lambda_stress = float(config['lambda_stress'])
    lambda_downside = float(config['lambda_downside'])
    if not context.calibration_batches:
        raise ValueError(
            f'{METHOD_NAME} requires calibration batches; the pipeline must pass '
            'PruningContext.calibration_batches (see configs/pruning/ablations/risk_aware_taylor_v1.yaml).'
        )

    groups = _discover(model, context)
    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, stress_threshold = _stress_mask(series, window, percentile)
    downside = (series < 0).to(series.dtype)
    batch_sizes = [int(target.shape[0]) for target in per_batch_targets]
    stress_weights = [1.0 + lambda_stress * chunk for chunk in stress.split(batch_sizes)]
    downside_weights = [1.0 + lambda_downside * chunk for chunk in downside.split(batch_sizes)]

    predictive_scores = taylor_group_scores(model, groups, context, transform='abs')
    stress_scores = taylor_group_scores(model, groups, context, sample_weights=stress_weights, transform='abs')
    downside_scores = taylor_group_scores(model, groups, context, sample_weights=downside_weights, transform='abs')

    predictive_rank = _rank_normalize(predictive_scores)
    stress_rank = _rank_normalize(stress_scores)
    downside_rank = _rank_normalize(downside_scores)
    final_scores = {
        key: alpha * predictive_rank[key] + beta * stress_rank[key] + gamma * downside_rank[key]
        for key in predictive_rank
    }

    outcome = _prune_by_scores(model, pruning_rate, context, METHOD_NAME, final_scores, groups)

    reporting = {
        'alpha': alpha,
        'beta': beta,
        'gamma': gamma,
        'volatility_window': window,
        'stress_percentile': percentile,
        'lambda_stress': lambda_stress,
        'lambda_downside': lambda_downside,
        'calibration_batches': len(context.calibration_batches),
        'score_type': str(config.get('score_type', 'risk_aware_abs_weight_times_gradient')),
        'score_normalization': str(config.get('score_normalization', 'rank')),
        'stress_fraction': round(float(stress.mean()), 6),
        'downside_fraction': round(float(downside.mean()), 6),
    }
    outcome.details.update(
        {
            'reporting': reporting,
            'stress_threshold': stress_threshold,
            'calibration_samples': int(series.numel()),
        }
    )

    budget = outcome.budget
    print(
        f'[{METHOD_NAME}] {context.dataset}/{context.model_display}: '
        f'calibration_batches={reporting["calibration_batches"]} (samples={int(series.numel())}), '
        f'stress_fraction={reporting["stress_fraction"]:.3f}, '
        f'downside_fraction={reporting["downside_fraction"]:.3f}, '
        f'prunable_groups={budget.total_group_count}, '
        f'target_parameter_budget={budget.target_parameter_budget}, '
        f'selected_parameter_budget={budget.selected_parameter_budget}, '
        f'achieved_parameter_sparsity={budget.achieved_parameter_sparsity:.4f}, '
        f'budget_error_fraction={budget.budget_error_fraction:.5f}'
    )
    max_overshoot = float(config.get('max_budget_overshoot_fraction', 0.02))
    if math.isfinite(budget.budget_error_fraction) and abs(budget.budget_error_fraction) > max_overshoot:
        print(
            f'[{METHOD_NAME}] WARNING: |budget_error_fraction|='
            f'{abs(budget.budget_error_fraction):.5f} exceeds '
            f'max_budget_overshoot_fraction={max_overshoot}.'
        )
    return outcome
