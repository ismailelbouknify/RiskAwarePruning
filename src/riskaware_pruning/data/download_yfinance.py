"""Yahoo Finance daily market data download utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from riskaware_pruning.data.schema import DEFAULT_TICKERS, ticker_to_filename
from riskaware_pruning.utils.io import ensure_dir, write_json


@dataclass(frozen=True)
class DownloadSummary:
    """Summary for one downloaded ticker."""

    ticker: str
    path: str
    rows: int
    start_date: str | None
    end_date: str | None
    interval: str


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten possible yfinance MultiIndex columns for single-ticker files."""
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        flat_columns: list[str] = []
        for column in frame.columns:
            parts = [str(part) for part in column if part not in ('', None)]
            flat_columns.append(parts[0] if parts else 'value')
        frame.columns = flat_columns
    return frame


def _normalize_columns(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize yfinance columns into portable lowercase CSV columns."""
    frame = _flatten_columns(frame).reset_index()
    frame.columns = [str(col).strip().lower().replace(' ', '_') for col in frame.columns]
    if 'datetime' in frame.columns and 'date' not in frame.columns:
        frame = frame.rename(columns={'datetime': 'date'})
    if 'date' not in frame.columns:
        raise ValueError(f'Downloaded data for {ticker} has no date column.')

    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    frame['date'] = pd.to_datetime(frame['date']).dt.date.astype(str)
    frame['ticker'] = ticker
    columns = ['date', 'ticker'] + [col for col in frame.columns if col not in {'date', 'ticker'}]
    return frame[columns].sort_values('date').reset_index(drop=True)


def download_ticker(
    ticker: str,
    start: str,
    end: str,
    interval: str,
    out_dir: str | Path,
) -> DownloadSummary:
    """Download one ticker from Yahoo Finance and save it as a raw CSV."""
    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError('Install yfinance to download market data.') from exc

    out_path = ensure_dir(out_dir) / ticker_to_filename(ticker)
    frame = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if frame.empty:
        raise ValueError(f'Yahoo Finance returned no rows for ticker {ticker}.')

    normalized = _normalize_columns(frame, ticker)
    normalized.to_csv(out_path, index=False)

    summary = DownloadSummary(
        ticker=ticker,
        path=str(out_path),
        rows=int(len(normalized)),
        start_date=str(normalized['date'].min()) if not normalized.empty else None,
        end_date=str(normalized['date'].max()) if not normalized.empty else None,
        interval=interval,
    )
    write_json(out_path.with_suffix('.metadata.json'), {'source': 'yahoo_finance', **asdict(summary)})
    return summary


def download_yfinance_data(
    tickers: Iterable[str] = DEFAULT_TICKERS,
    start: str = '2015-01-01',
    end: str = '2025-12-31',
    interval: str = '1d',
    out_dir: str | Path = 'data/raw',
) -> list[DownloadSummary]:
    """Download multiple tickers and return per-ticker summaries."""
    return [download_ticker(ticker, start, end, interval, out_dir) for ticker in tickers]
