"""Shared risk signals and rank utilities for the risk-aware Taylor pruners.

Used by the final `RiskAwareTaylor` method and by the V1/V2/WeightedRiskTaylor
ablations, so every risk-aware variant derives its stress mask, downside tail,
PnL proxy and rank normalization from exactly the same code:

- `per_sample_target_series`: one scalar target per calibration sample, in the
  (sequential) calibration-loader order;
- `stress_mask`: rolling-volatility stress regime over that series;
- `downside_tail_mask`: worst `quantile` fraction of calibration targets;
- `pnl_downside_loss`: differentiable downside-PnL proxy
  `mean(relu(-tanh(k * y_hat) * y)^2)`;
- `rank_normalize`: tie-aware ranks scaled to [0, 1];
- `spearman` / `jaccard` / `selected_keys`: selection diagnostics.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from riskaware_pruning.pruning.groups import PrunableGroup, select_groups_parameter_matched
from riskaware_pruning.pruning.methods import _group_key


def per_sample_target_series(
    model: nn.Module, batches: list[dict]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Per-batch target tensors plus one scalar per sample, in the batches'
    chronological order (the calibration loader is sequential)."""
    from riskaware_pruning.training.trainer import _target_from_batch

    per_batch = [_target_from_batch(model, dict(batch)).detach() for batch in batches]
    scalars = torch.cat([target.reshape(target.shape[0], -1).mean(dim=1) for target in per_batch])
    return per_batch, scalars


def stress_mask(series: torch.Tensor, window: int, percentile: float) -> tuple[torch.Tensor, float]:
    """Rolling-volatility stress mask over the calibration target series.

    Position t is stress when the trailing `window`-observation std (available
    from t = window - 1 on) is at or above the `percentile` percentile of all
    rolling-volatility values; warm-up positions are never stress.
    """
    n = int(series.numel())
    mask = torch.zeros(n, dtype=series.dtype, device=series.device)
    if n < window + 1:
        print(
            f'[risk_signals] WARNING: only {n} calibration samples for '
            f'volatility_window={window}; stress mask left empty.'
        )
        return mask, math.nan
    volatility = series.unfold(0, window, 1).std(dim=1)
    threshold = float(torch.quantile(volatility, float(percentile) / 100.0))
    mask[window - 1:] = (volatility >= threshold).to(mask.dtype)
    return mask, threshold


def rank_normalize(scores: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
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


def downside_tail_mask(series: torch.Tensor, quantile: float) -> tuple[torch.Tensor, float]:
    """1 where the calibration target is in its worst `quantile` tail."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f'downside_quantile must satisfy 0 < downside_quantile < 1; got {quantile}.')
    threshold = float(torch.quantile(series, float(quantile)))
    return (series <= threshold).to(series.dtype), threshold


def pnl_downside_loss(prediction: torch.Tensor, target: torch.Tensor, k_position: float) -> torch.Tensor:
    """Differentiable downside-PnL proxy: mean(relu(-tanh(k * y_hat) * y)^2)."""
    pnl = torch.tanh(float(k_position) * prediction) * target
    return torch.relu(-pnl).pow(2).mean()


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return math.nan
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0.0 or var_y == 0.0:
        return math.nan
    return cov / math.sqrt(var_x * var_y)


def spearman(a: dict[tuple[str, int], float], b: dict[tuple[str, int], float]) -> float:
    """Spearman correlation: Pearson on tie-aware [0, 1] ranks."""
    ranks_a = rank_normalize(a)
    ranks_b = rank_normalize(b)
    keys = sorted(ranks_a)
    return pearson([ranks_a[key] for key in keys], [ranks_b[key] for key in keys])


def jaccard(a: set[tuple[str, int]], b: set[tuple[str, int]]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else math.nan


def selected_keys(
    groups: list[PrunableGroup],
    scores: dict[tuple[str, int], float],
    pruning_rate: float,
    keep_one: bool,
) -> set[tuple[str, int]]:
    selected, _ = select_groups_parameter_matched(groups, scores, pruning_rate, keep_one_group_per_module=keep_one)
    return {_group_key(group) for group in selected}
