"""CSV loading helpers for raw and processed financial data."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from riskaware_pruning.data.schema import DATE_COLUMN, TICKER_COLUMN, ticker_to_filename


def load_raw_ticker(ticker: str, raw_dir: str | Path = 'data/raw') -> pd.DataFrame:
    """Load one raw ticker CSV saved by the Yahoo downloader."""
    path = Path(raw_dir) / ticker_to_filename(ticker)
    if not path.exists():
        raise FileNotFoundError(f'Raw ticker file not found: {path}')
    frame = pd.read_csv(path)
    if DATE_COLUMN in frame.columns:
        frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN])
    if TICKER_COLUMN not in frame.columns:
        frame[TICKER_COLUMN] = ticker
    return frame


def load_raw_tickers(tickers: Iterable[str], raw_dir: str | Path = 'data/raw') -> dict[str, pd.DataFrame]:
    """Load multiple raw ticker CSVs."""
    return {ticker: load_raw_ticker(ticker, raw_dir) for ticker in tickers}


def load_processed(path: str | Path) -> pd.DataFrame:
    """Load a processed CSV and parse dates."""
    frame = pd.read_csv(path)
    if DATE_COLUMN in frame.columns:
        frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN])
    return frame
