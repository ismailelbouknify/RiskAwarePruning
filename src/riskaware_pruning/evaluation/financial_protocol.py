"""Overlap-aware financial evaluation on raw (original-scale) returns.

Every window's target is the sum of the next `horizon` daily log returns and
windows advance by one day, so consecutive strategy returns
`sign(prediction) * target` share `horizon - 1` days. Compounding that stream
(maximum drawdown) or treating it as i.i.d. (Sortino, CVaR) counts each day up
to `horizon` times.

This protocol splits the ordered stream into `horizon` non-overlapping
tranches (offsets `0..horizon-1`, stride `horizon`); each tranche is a valid
sequence of back-to-back `horizon`-day holding-period returns. Sortino,
maximum drawdown, CVaR and the mean return are computed per tranche and
averaged over tranches (equal-capital staggered sub-portfolios). MSE, MAE and
directional accuracy are pointwise and use all windows.

CVaR_a is the expected loss in the worst `ceil(a * n)` holding periods,
reported as a positive number (lower is better).

Used by the per-window prediction export (`scripts/ijf_collect_predictions.py`).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from riskaware_pruning.training.metrics import directional_accuracy, max_drawdown, sortino_ratio

PROTOCOL_NAME = 'nonoverlapping_tranche_mean'
DEFAULT_CVAR_ALPHAS = (0.05, 0.10)


def downside_cvar(returns: torch.Tensor, alpha: float) -> float:
    """Expected loss of the worst `ceil(alpha * n)` returns (positive = loss)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f'CVaR alpha must be in (0, 1); got {alpha}.')
    values = returns.detach().double().reshape(-1).cpu()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return math.nan
    k = max(1, int(math.ceil(alpha * values.numel())))
    worst = torch.sort(values).values[:k]
    return float(-worst.mean())


def tranche_indices(count: int, horizon: int) -> list[torch.Tensor]:
    """Index sets of the `horizon` non-overlapping tranches of an ordered stream."""
    if horizon < 1:
        raise ValueError(f'horizon must be >= 1; got {horizon}.')
    return [torch.arange(offset, count, horizon) for offset in range(min(horizon, count))]


def _nanmean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan


def tranche_mean_cvar(returns: torch.Tensor, horizon: int, alpha: float) -> float:
    """CVaR_alpha averaged over the non-overlapping tranches of an ordered return stream."""
    returns = returns.detach().reshape(-1)
    return _nanmean([downside_cvar(returns[index], alpha) for index in tranche_indices(returns.numel(), horizon)])


def protocol_financial_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    horizon: int,
    cvar_alphas: tuple[float, ...] = DEFAULT_CVAR_ALPHAS,
) -> dict[str, Any]:
    """Overlap-aware metrics from raw-scale predictions/targets in chronological order."""
    prediction = prediction.detach().double().reshape(-1).cpu()
    target = target.detach().double().reshape(-1).cpu()
    if prediction.numel() != target.numel():
        raise ValueError(f'prediction/target length mismatch: {prediction.numel()} vs {target.numel()}.')
    strategy = torch.sign(prediction) * target  # NaN propagates and is dropped per tranche
    finite = torch.isfinite(prediction) & torch.isfinite(target)
    error = (prediction - target)[finite]

    per_tranche: dict[str, list[float]] = {'sortino': [], 'max_drawdown': [], 'mean_return': []}
    for alpha in cvar_alphas:
        per_tranche[f'cvar_{alpha:g}'] = []
    lengths: list[int] = []
    for index in tranche_indices(strategy.numel(), horizon):
        returns = strategy[index]
        returns = returns[torch.isfinite(returns)]
        lengths.append(int(returns.numel()))
        if returns.numel() == 0:
            continue
        per_tranche['sortino'].append(sortino_ratio(returns.float()))
        per_tranche['max_drawdown'].append(max_drawdown(returns.float()))
        per_tranche['mean_return'].append(float(returns.mean()))
        for alpha in cvar_alphas:
            per_tranche[f'cvar_{alpha:g}'].append(downside_cvar(returns, alpha))

    overlapping = strategy[torch.isfinite(strategy)].float()
    metrics: dict[str, Any] = {
        'protocol': PROTOCOL_NAME,
        'horizon': int(horizon),
        'num_windows': int(prediction.numel()),
        'num_tranches': len(lengths),
        'min_tranche_length': min(lengths) if lengths else 0,
        'mse': float(error.pow(2).mean()) if error.numel() else math.nan,
        'mae': float(error.abs().mean()) if error.numel() else math.nan,
        'directional_accuracy': directional_accuracy(prediction[finite].float(), target[finite].float()),
        'sortino_ratio': _nanmean(per_tranche['sortino']),
        'max_drawdown': _nanmean(per_tranche['max_drawdown']),
        'mean_holding_return': _nanmean(per_tranche['mean_return']),
        # The previous (overlapping, stride-1) definitions, for reference only.
        'overlapping_sortino_ratio': sortino_ratio(overlapping),
        'overlapping_max_drawdown': max_drawdown(overlapping),
    }
    for alpha in cvar_alphas:
        metrics[f'cvar_{alpha:g}'] = _nanmean(per_tranche[f'cvar_{alpha:g}'])
    return metrics


def _np_sortino(returns) -> float:
    import numpy as np

    deviation = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
    return float(np.mean(returns)) / deviation if deviation > 0.0 else math.nan


def _np_max_drawdown(returns) -> float:
    import numpy as np

    equity = np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return float(np.max(1.0 - equity / np.maximum.accumulate(equity)))


def _np_cvar(returns, alpha: float) -> float:
    import numpy as np

    k = max(1, int(math.ceil(alpha * returns.size)))
    return float(-np.sort(returns)[:k].mean())


def paired_block_bootstrap_probability(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    horizon: int,
    alpha: float,
    scales: dict[str, float],
    block_length: int,
    samples: int,
    seed: int,
) -> float:
    """P(composite financial gain of `candidate` over `reference` > 0) under resampling.

    Both inputs are the ordered per-window strategy returns of two masks on the
    same windows. Within each non-overlapping tranche, blocks of
    `block_length` consecutive holding periods are resampled (circular moving
    blocks, identical indices for both masks, so the comparison is paired).
    The composite gain is the tranche mean of
    `dCVaR / s_cvar + dSortino / s_sortino + dMDD / s_mdd` (oriented so that
    positive = candidate better), the same scales as the acceptance rule.
    Ties count one half.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    a = candidate.detach().double().reshape(-1).cpu().numpy()
    b = reference.detach().double().reshape(-1).cpu().numpy()
    tranches = [index.numpy() for index in tranche_indices(a.size, horizon)]
    wins = 0.0
    for _ in range(samples):
        composite = []
        for index in tranches:
            n = index.size
            starts = rng.integers(0, n, size=int(math.ceil(n / block_length)))
            picks = ((starts[:, None] + np.arange(block_length)[None, :]) % n).reshape(-1)[:n]
            ra, rb = a[index[picks]], b[index[picks]]
            gains = [
                (_np_cvar(rb, alpha) - _np_cvar(ra, alpha)) / scales['cvar'],
                (_np_sortino(ra) - _np_sortino(rb)) / scales['sortino'],
                (_np_max_drawdown(rb) - _np_max_drawdown(ra)) / scales['max_drawdown'],
            ]
            composite.append(sum(gain for gain in gains if math.isfinite(gain)))
        total = sum(composite) / len(composite)
        wins += 1.0 if total > 0.0 else (0.5 if total == 0.0 else 0.0)
    return wins / samples
