"""Validation-derived evaluation regimes and forecast-origin alignment (IJF protocol).

Two regimes condition the test-period evaluation. Both thresholds are fixed on
the validation split, so no test-period quantile enters the conditioning:

- high volatility: trailing 20-observation standard deviation of *observed
  one-step* log returns at the forecast origin, at or above the 80th percentile
  of the same quantity over the validation forecast origins;
- downside tail: realized five-step log return at or below the 20th percentile
  of the raw five-step returns of the validation windows.

A validation forecast origin is a date whose whole five-step target lies inside
the validation split (the loaders' rule). The last training day is therefore
the first validation origin. The origins depend only on the processed file, so
every architecture shares the same thresholds.

This evaluation volatility differs from the volatility used by the pruner,
which is computed on the overlapping five-step calibration targets (see
`riskaware_pruning.pruning.risk_aware_taylor._stress_mask`).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

HORIZON = 5
LOOKBACK = 60
VOL_WINDOW = 20
VOL_COLUMN = f'rolling_volatility_{VOL_WINDOW}'
TARGET_COLUMN = f'target_log_return_h{HORIZON}'
HIGH_VOL_PERCENTILE = 80.0
DOWNSIDE_PERCENTILE = 20.0
#: Names stored next to the predictions (npz keys).
VOL_THRESHOLD_KEY = 'val_vol_threshold'
DOWNSIDE_THRESHOLD_KEY = 'val_downside_threshold'


def split_origin_mask(frame: pd.DataFrame, split: str, horizon: int = HORIZON, lookback: int = LOOKBACK) -> np.ndarray:
    """Rows that are forecast origins of `split`: all `horizon` target days in it, full look-back available."""
    if 'ticker' in frame.columns and frame['ticker'].nunique() > 1:
        raise ValueError('Expected a single-ticker processed file.')
    inside = (frame['split'].astype(str) == split).to_numpy()
    n = len(inside)
    mask = np.zeros(n, dtype=bool)
    for i in range(lookback - 1, n - horizon):
        mask[i] = inside[i + 1:i + 1 + horizon].all()
    return mask


def validation_thresholds(frame: pd.DataFrame) -> dict[str, Any]:
    """Fixed high-volatility and downside thresholds of one processed single-ticker frame."""
    frame = frame.sort_values('date').reset_index(drop=True)
    origins = frame.loc[split_origin_mask(frame, 'val')]
    if origins.empty:
        raise ValueError('The processed frame has no validation forecast origins.')
    volatility = origins[VOL_COLUMN].to_numpy(dtype=float)
    returns = origins[TARGET_COLUMN].to_numpy(dtype=float)
    if not (np.isfinite(volatility).all() and np.isfinite(returns).all()):
        raise ValueError('Non-finite trailing volatility or five-step return at a validation origin.')
    return {
        VOL_THRESHOLD_KEY: float(np.percentile(volatility, HIGH_VOL_PERCENTILE)),
        DOWNSIDE_THRESHOLD_KEY: float(np.percentile(returns, DOWNSIDE_PERCENTILE)),
        'validation_origins': int(len(origins)),
        'validation_first_origin': str(pd.to_datetime(origins['date'].iloc[0]).date()),
        'validation_last_origin': str(pd.to_datetime(origins['date'].iloc[-1]).date()),
    }


def regime_masks(
    origin_volatility: np.ndarray, realized_return: np.ndarray, vol_threshold: float, downside_threshold: float
) -> dict[str, np.ndarray]:
    """Boolean test-origin masks: full test, high volatility, downside tail."""
    if not (np.isfinite(vol_threshold) and np.isfinite(downside_threshold)):
        raise ValueError('Regime thresholds must be finite.')
    return {
        'full': np.ones(len(realized_return), dtype=bool),
        'high_volatility': np.asarray(origin_volatility) >= vol_threshold,
        'downside_tail': np.asarray(realized_return) <= downside_threshold,
    }


def common_origins(origin_sets: Iterable[Iterable[str]]) -> list[str]:
    """Sorted intersection of ISO-dated forecast origins."""
    sets = [set(map(str, origins)) for origins in origin_sets]
    return sorted(set.intersection(*sets)) if sets else []


def align_runs(runs: Mapping[Any, dict[str, np.ndarray]], origins: list[str]) -> dict[Any, dict[str, np.ndarray]]:
    """Restrict every run's per-origin arrays to `origins`, in that order; scalars are kept."""
    aligned = {}
    for key, run in runs.items():
        dates = np.asarray(run['origin_date']).astype(str)
        if len(set(dates)) != len(dates):
            raise ValueError(f'{key}: duplicated forecast origins.')
        position = {date: i for i, date in enumerate(dates)}
        index = np.array([position[date] for date in origins], dtype=int)
        aligned[key] = {name: (value[index] if np.ndim(value) else value) for name, value in run.items()}
    return aligned
