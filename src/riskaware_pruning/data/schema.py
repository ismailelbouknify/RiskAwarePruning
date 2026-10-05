"""Shared data schema constants for the financial forecasting pipeline."""

from __future__ import annotations

from dataclasses import dataclass

DATE_COLUMN = 'date'
TICKER_COLUMN = 'ticker'
SPLIT_COLUMN = 'split'
PRICE_COLUMN = 'price'
LOG_PRICE_COLUMN = 'log_price'
LOG_RETURN_COLUMN = 'log_return'
VOLUME_COLUMN = 'volume'
ROLLING_VOL_PREFIX = 'rolling_volatility'
TARGET_PREFIX = 'target_log_return_h'
DEFAULT_TARGET_COLUMN = 'target_log_return_h5'
DEFAULT_TICKERS = ['^GSPC', 'BTC-USD']


@dataclass(frozen=True)
class SplitRange:
    """Inclusive chronological split bounds."""

    start: str
    end: str


DEFAULT_SPLITS: dict[str, SplitRange] = {
    'train': SplitRange('2015-01-01', '2018-12-31'),
    'val': SplitRange('2019-01-01', '2021-12-31'),
    'test': SplitRange('2022-01-01', '2025-12-31'),
}


def ticker_to_filename(ticker: str) -> str:
    """Map a ticker to the raw CSV filename while preserving readable names."""
    return f'{ticker.replace("/", "_")}.csv'


def target_column_for_horizon(horizon: int) -> str:
    """Return the target column name for a cumulative log-return horizon."""
    return f'{TARGET_PREFIX}{horizon}'


def target_horizon_from_column(target_column: str) -> int | None:
    """Parse the forecast horizon from a target column name when present."""
    normalized = str(target_column)
    if not normalized.startswith(TARGET_PREFIX):
        return None
    suffix = normalized.removeprefix(TARGET_PREFIX)
    if not suffix.isdigit():
        return None
    horizon = int(suffix)
    return horizon if horizon > 0 else None
