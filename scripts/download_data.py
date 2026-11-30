#!/usr/bin/env python
"""Download Yahoo Finance daily market data."""

from __future__ import annotations

import argparse
from dataclasses import asdict


from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))


DEFAULT_TICKERS = ['^GSPC', 'BTC-USD']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tickers', nargs='+', default=DEFAULT_TICKERS)
    parser.add_argument('--start', default='2015-01-01')
    parser.add_argument('--end', default='2025-12-31')
    parser.add_argument('--interval', default='1d')
    parser.add_argument('--out_dir', default='data/raw')
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from riskaware_pruning.data.download_yfinance import download_yfinance_data
    summaries = download_yfinance_data(
        tickers=args.tickers,
        start=args.start,
        end=args.end,
        interval=args.interval,
        out_dir=args.out_dir,
    )
    for summary in summaries:
        item = asdict(summary)
        print(
            f"{item['ticker']}: {item['rows']} rows, "
            f"{item['start_date']} to {item['end_date']}, saved to {item['path']}"
        )


if __name__ == '__main__':
    main()
