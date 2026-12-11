"""Forecast-comparison statistics for overlapping multi-step forecasts.

Each test window's target is a 5-day return and windows advance by one day, so
forecast errors (and loss differentials) of consecutive windows share up to
`h - 1 = 4` days and are MA(h-1) under the null of optimal h-step forecasts.

- `diebold_mariano`: DM (1995) test of equal expected loss with the
  h-step long-run variance (autocovariances up to lag h-1, rectangular
  kernel; Newey-West/Bartlett fallback if the rectangular estimate is not
  positive) and the Harvey-Leybourne-Newbold (1997) small-sample correction,
  compared with Student-t(n-1).
- `moving_block_indices` / `block_bootstrap`: Kunsch (1989) moving-block
  bootstrap (non-circular, overlapping blocks of `block_length` consecutive
  windows, `block_length >= h`), resampling the *same* indices for both
  methods so every comparison is paired.
- `tranche_block_bootstrap`: the same idea for the non-overlapping-tranche
  financial metrics: blocks of consecutive holding periods are resampled
  within each of the `h` tranches, the metric is averaged over tranches.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import stats


def _autocovariance(x: np.ndarray, lag: int) -> float:
    n = x.size
    centered = x - x.mean()
    return float(np.dot(centered[lag:], centered[: n - lag]) / n)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int) -> dict[str, float]:
    """DM-HLN test of E[loss_a - loss_b] = 0; negative statistic = `a` has lower loss."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    h = int(horizon)
    result = {'n': n, 'mean_diff': float(d.mean()) if n else math.nan, 'dm_stat': math.nan, 'p_value': math.nan, 'lrv_kernel': ''}
    if n < 2 * h + 2:
        return result
    gammas = [_autocovariance(d, k) for k in range(h)]
    lrv = gammas[0] + 2.0 * sum(gammas[1:])
    kernel = 'rectangular'
    if not lrv > 0.0:
        lrv = gammas[0] + 2.0 * sum((1.0 - k / h) * gammas[k] for k in range(1, h))
        kernel = 'bartlett'
    if not lrv > 0.0:
        if gammas[0] == 0.0:  # identical forecasts
            result.update({'dm_stat': 0.0, 'p_value': 1.0, 'lrv_kernel': 'degenerate'})
        return result
    dm = d.mean() / math.sqrt(lrv / n)
    correction = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    statistic = dm * correction
    result.update({
        'dm_stat': float(statistic),
        'p_value': float(2.0 * stats.t.sf(abs(statistic), df=n - 1)),
        'lrv_kernel': kernel,
    })
    return result


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """One moving-block bootstrap resample of `range(n)` (length n)."""
    block_length = max(1, min(int(block_length), n))
    count = int(math.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=count)
    return (starts[:, None] + np.arange(block_length)[None, :]).reshape(-1)[:n]


def block_bootstrap(
    statistic: Callable[[np.ndarray], float],
    n: int,
    block_length: int,
    samples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Percentile CI and two-sided sign p-value of `statistic(indices)` under MBB.

    `statistic` receives resampled window indices; the point estimate is
    `statistic(arange(n))`. The p-value is `2 * min(P*(theta <= 0), P*(theta >= 0))`.
    """
    rng = np.random.default_rng(seed)
    estimate = statistic(np.arange(n))
    draws = np.array([statistic(moving_block_indices(n, block_length, rng)) for _ in range(samples)])
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return {'estimate': estimate, 'ci_low': math.nan, 'ci_high': math.nan, 'boot_p': math.nan, 'boot_se': math.nan}
    tail = (1.0 - level) / 2.0
    p = 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0)))
    return {
        'estimate': float(estimate),
        'ci_low': float(np.quantile(draws, tail)),
        'ci_high': float(np.quantile(draws, 1.0 - tail)),
        'boot_p': min(1.0, p),
        'boot_se': float(draws.std(ddof=1)) if draws.size > 1 else math.nan,
    }


def tranche_block_bootstrap(
    metric: Callable[[np.ndarray], float],
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    horizon: int,
    block_length: int,
    samples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float]:
    """CI of tranche-mean `metric(a) - metric(b)` with paired within-tranche block resampling."""
    a, b = np.asarray(returns_a, dtype=float), np.asarray(returns_b, dtype=float)
    tranches = [np.arange(offset, a.size, horizon) for offset in range(horizon)]

    def difference(picks: list[np.ndarray]) -> float:
        values = [metric(a[t[p]]) - metric(b[t[p]]) for t, p in zip(tranches, picks)]
        values = [v for v in values if math.isfinite(v)]
        return float(np.mean(values)) if values else math.nan

    rng = np.random.default_rng(seed)
    estimate = difference([np.arange(t.size) for t in tranches])
    draws = np.array([difference([moving_block_indices(t.size, block_length, rng) for t in tranches]) for _ in range(samples)])
    draws = draws[np.isfinite(draws)]
    tail = (1.0 - level) / 2.0
    if draws.size == 0:
        return {'estimate': estimate, 'ci_low': math.nan, 'ci_high': math.nan, 'boot_p': math.nan}
    return {
        'estimate': estimate,
        'ci_low': float(np.quantile(draws, tail)),
        'ci_high': float(np.quantile(draws, 1.0 - tail)),
        'boot_p': min(1.0, 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0)))),
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaNs stay NaN and are not counted)."""
    finite = [(p, i) for i, p in enumerate(p_values) if math.isfinite(p)]
    adjusted = [math.nan] * len(p_values)
    m, running = len(finite), 0.0
    for rank, (p, i) in enumerate(sorted(finite)):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


# ---- vectorized helpers (rows = bootstrap draws) -------------------------------

def block_index_matrix(n: int, block_length: int, samples: int, seed: int) -> np.ndarray:
    """`samples x n` moving-block resamples; row 0 is the identity (point estimate)."""
    rng = np.random.default_rng(seed)
    rows = [np.arange(n)] + [moving_block_indices(n, block_length, rng) for _ in range(samples)]
    return np.stack(rows)


def sortino_rows(returns: np.ndarray) -> np.ndarray:
    """Row-wise mean / sqrt(mean(min(r, 0)^2)) (as `riskaware_pruning.training.metrics.sortino_ratio`)."""
    deviation = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2, axis=-1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(deviation > 0.0, returns.mean(axis=-1) / deviation, np.nan)


def cvar_rows(returns: np.ndarray, alpha: float) -> np.ndarray:
    """Row-wise expected loss of the worst ceil(alpha * n) returns (positive = loss)."""
    k = max(1, int(math.ceil(alpha * returns.shape[-1])))
    return -np.sort(returns, axis=-1)[..., :k].mean(axis=-1)


def mdd_rows(returns: np.ndarray) -> np.ndarray:
    """Row-wise max drawdown of exp(cumsum(log returns)) (as `max_drawdown`)."""
    zeros = np.zeros(returns.shape[:-1] + (1,))
    equity = np.exp(np.concatenate([zeros, np.cumsum(returns, axis=-1)], axis=-1))
    return np.max(1.0 - equity / np.maximum.accumulate(equity, axis=-1), axis=-1)


def summarize_draws(draws: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Point estimate (row 0), percentile CI and sign p-value from bootstrap draws."""
    estimate, rest = float(draws[0]), draws[1:]
    rest = rest[np.isfinite(rest)]
    if rest.size == 0:
        return {'estimate': estimate, 'ci_low': math.nan, 'ci_high': math.nan, 'boot_p': math.nan, 'boot_se': math.nan}
    tail = (1.0 - level) / 2.0
    return {
        'estimate': estimate,
        'ci_low': float(np.quantile(rest, tail)),
        'ci_high': float(np.quantile(rest, 1.0 - tail)),
        'boot_p': min(1.0, 2.0 * min(float(np.mean(rest <= 0.0)), float(np.mean(rest >= 0.0)))),
        'boot_se': float(rest.std(ddof=1)) if rest.size > 1 else math.nan,
    }
