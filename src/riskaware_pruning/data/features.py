"""Feature engineering for daily market time series."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from riskaware_pruning.data.schema import (
    DATE_COLUMN,
    LOG_PRICE_COLUMN,
    LOG_RETURN_COLUMN,
    PRICE_COLUMN,
    ROLLING_VOL_PREFIX,
    TARGET_PREFIX,
    TICKER_COLUMN,
    VOLUME_COLUMN,
    target_column_for_horizon,
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configurable feature windows and target horizon."""

    price_column: str = 'auto'
    short_return_windows: Sequence[int] = field(default_factory=lambda: (5, 10))
    medium_return_windows: Sequence[int] = field(default_factory=lambda: (20, 60))
    rolling_volatility_window: int = 20
    horizon: int = 5


def feature_config_from_dict(config: dict[str, Any]) -> FeatureConfig:
    """Create a FeatureConfig from nested data config dictionaries."""
    features = config.get('features', {}) if config else {}
    target = config.get('target', {}) if config else {}
    return FeatureConfig(
        price_column=str(features.get('price_column', 'auto')),
        short_return_windows=tuple(int(v) for v in features.get('short_return_windows', [5, 10])),
        medium_return_windows=tuple(int(v) for v in features.get('medium_return_windows', [20, 60])),
        rolling_volatility_window=int(features.get('rolling_volatility_window', 20)),
        horizon=int(target.get('horizon', config.get('horizon', 5) if config else 5)),
    )


def _find_price_column(frame: pd.DataFrame, requested: str) -> str:
    columns = {col.lower(): col for col in frame.columns}
    if requested != 'auto':
        if requested not in frame.columns:
            raise ValueError(f'Requested price column not found: {requested}')
        return requested
    for candidate in ('adj_close', 'adjusted_close', 'close'):
        if candidate in columns:
            return columns[candidate]
    raise ValueError('No adjusted close or close price column found.')


def generate_features(
    frame: pd.DataFrame,
    ticker: str | None = None,
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate model-ready features and the cumulative log-return target.

    The manuscript currently has a small ambiguity around "two series" vs
    "three assets". This function is intentionally ticker-generic and does not
    assume a fixed number of assets.
    """
    cfg = config or FeatureConfig()
    data = frame.copy()
    data.columns = [str(col).strip().lower().replace(' ', '_') for col in data.columns]
    if DATE_COLUMN not in data.columns:
        raise ValueError(f'Missing required date column: {DATE_COLUMN}')
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    if TICKER_COLUMN not in data.columns:
        if ticker is None:
            raise ValueError('Ticker must be provided when the raw frame lacks a ticker column.')
        data[TICKER_COLUMN] = ticker
    data = data.sort_values([TICKER_COLUMN, DATE_COLUMN]).reset_index(drop=True)

    price_source = _find_price_column(data, cfg.price_column)
    data[PRICE_COLUMN] = pd.to_numeric(data[price_source], errors='coerce')
    data.loc[data[PRICE_COLUMN] <= 0, PRICE_COLUMN] = np.nan
    data[LOG_PRICE_COLUMN] = np.log(data[PRICE_COLUMN])
    data[LOG_RETURN_COLUMN] = data.groupby(TICKER_COLUMN)[LOG_PRICE_COLUMN].diff()

    if VOLUME_COLUMN in data.columns:
        data[VOLUME_COLUMN] = pd.to_numeric(data[VOLUME_COLUMN], errors='coerce')
    else:
        data[VOLUME_COLUMN] = 0.0

    feature_columns = [PRICE_COLUMN, LOG_PRICE_COLUMN, LOG_RETURN_COLUMN, VOLUME_COLUMN]
    for window in cfg.short_return_windows:
        column = f'return_ma_short_{window}'
        data[column] = data.groupby(TICKER_COLUMN)[LOG_RETURN_COLUMN].transform(
            lambda series: series.rolling(window=window, min_periods=window).mean()
        )
        feature_columns.append(column)
    for window in cfg.medium_return_windows:
        column = f'return_ma_medium_{window}'
        data[column] = data.groupby(TICKER_COLUMN)[LOG_RETURN_COLUMN].transform(
            lambda series: series.rolling(window=window, min_periods=window).mean()
        )
        feature_columns.append(column)

    volatility_column = f'{ROLLING_VOL_PREFIX}_{cfg.rolling_volatility_window}'
    data[volatility_column] = data.groupby(TICKER_COLUMN)[LOG_RETURN_COLUMN].transform(
        lambda series: series.rolling(
            window=cfg.rolling_volatility_window,
            min_periods=cfg.rolling_volatility_window,
        ).std()
    )
    feature_columns.append(volatility_column)

    target_column = target_column_for_horizon(cfg.horizon)
    data[target_column] = data.groupby(TICKER_COLUMN)[LOG_PRICE_COLUMN].shift(-cfg.horizon) - data[LOG_PRICE_COLUMN]

    keep_columns = [DATE_COLUMN, TICKER_COLUMN, *feature_columns, target_column]
    processed = data[keep_columns].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    metadata: dict[str, Any] = {
        'price_source_column': price_source,
        'features_generated': feature_columns,
        'target_column': target_column,
        'target_definition': f'{cfg.horizon}-day cumulative future log return',
        'horizon': cfg.horizon,
        'rolling_volatility_window': cfg.rolling_volatility_window,
        'short_return_windows': list(cfg.short_return_windows),
        'medium_return_windows': list(cfg.medium_return_windows),
        'assumption_note': 'Ticker-generic pipeline because the manuscript currently has a two-series vs three-assets ambiguity.',
    }
    return processed, metadata


def infer_feature_columns(frame: pd.DataFrame, target_column: str) -> list[str]:
    """Infer numeric feature columns from a processed frame."""
    excluded = {DATE_COLUMN, TICKER_COLUMN, target_column, 'split'}
    excluded_prefixes = (TARGET_PREFIX,)
    columns: list[str] = []
    for column in frame.columns:
        if column in excluded or column.startswith(excluded_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(column)
    if not columns:
        raise ValueError('No numeric feature columns found in processed data.')
    return columns
