#!/usr/bin/env python
"""Preprocess raw Yahoo Finance CSV files into feature/target datasets."""

from __future__ import annotations

import argparse
from typing import Any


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
    parser.add_argument('--config', default='configs/data/yfinance.yaml')
    parser.add_argument('--tickers', nargs='+', default=None)
    parser.add_argument('--raw_dir', default=None)
    parser.add_argument('--out_dir', default=None)
    parser.add_argument('--dataset_name', default=None)
    parser.add_argument('--lookback', type=int, default=None)
    parser.add_argument('--horizon', type=int, default=None)
    parser.add_argument('--save_per_ticker', action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _merge_args(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    merged = dict(config)
    if args.tickers is not None:
        merged['tickers'] = args.tickers
    if args.raw_dir is not None:
        merged['raw_dir'] = args.raw_dir
    if args.out_dir is not None:
        merged['processed_dir'] = args.out_dir
    if args.dataset_name is not None:
        merged['dataset_name'] = args.dataset_name
    if args.lookback is not None:
        merged['lookback'] = args.lookback
    if args.horizon is not None:
        merged.setdefault('target', {})['horizon'] = args.horizon
    return merged


def main() -> None:
    args = parse_args()

    import pandas as pd

    from riskaware_pruning.data.features import feature_config_from_dict, generate_features
    from riskaware_pruning.data.loaders import load_raw_ticker
    from riskaware_pruning.data.schema import target_column_for_horizon
    from riskaware_pruning.data.splits import assign_chronological_splits, split_ranges_from_config
    from riskaware_pruning.utils.config import load_yaml
    from riskaware_pruning.utils.io import ensure_dir, write_json

    config = _merge_args(load_yaml(args.config), args)
    tickers = list(config.get('tickers', DEFAULT_TICKERS))
    raw_dir = Path(config.get('raw_dir', 'data/raw'))
    out_dir = ensure_dir(config.get('processed_dir', 'data/processed'))
    dataset_name = str(config.get('dataset_name', 'yahoo_finance_daily'))
    feature_config = feature_config_from_dict(config)
    split_ranges = split_ranges_from_config(config.get('splits'))
    target_column = target_column_for_horizon(feature_config.horizon)

    processed_frames: list[pd.DataFrame] = []
    metadata: dict[str, Any] = {
        'source': config.get('source', 'yahoo_finance'),
        'dataset_name': dataset_name,
        'tickers': tickers,
        'raw_dir': str(raw_dir),
        'processed_dir': str(out_dir),
        'lookback': int(config.get('lookback', 60)),
        'target_column': target_column,
        'target_definition': f'{feature_config.horizon}-day cumulative future log return',
        'assumption_note': 'Pipeline is ticker-generic because the manuscript currently has a two-series vs three-assets ambiguity.',
        'per_ticker': {},
    }

    for ticker in tickers:
        raw = load_raw_ticker(ticker, raw_dir)
        processed, ticker_metadata = generate_features(raw, ticker=ticker, config=feature_config)
        processed = assign_chronological_splits(processed, split_ranges)
        processed_frames.append(processed)
        metadata['per_ticker'][ticker] = {
            **ticker_metadata,
            'rows': int(len(processed)),
            'start_date': str(processed['date'].min().date()) if not processed.empty else None,
            'end_date': str(processed['date'].max().date()) if not processed.empty else None,
        }
        if args.save_per_ticker:
            safe_ticker = ticker.replace('/', '_')
            per_ticker_path = out_dir / f'{dataset_name}_{safe_ticker}_processed.csv'
            processed.to_csv(per_ticker_path, index=False)
            metadata['per_ticker'][ticker]['processed_path'] = str(per_ticker_path)

    merged = pd.concat(processed_frames, ignore_index=True).sort_values(['ticker', 'date']).reset_index(drop=True)
    merged_path = out_dir / f'{dataset_name}_processed.csv'
    merged.to_csv(merged_path, index=False)
    metadata['processed_path'] = str(merged_path)
    metadata['features_generated'] = next(iter(metadata['per_ticker'].values()))['features_generated'] if metadata['per_ticker'] else []
    write_json(out_dir / f'{dataset_name}_metadata.json', metadata)

    print(f'Saved merged processed data to {merged_path} ({len(merged)} rows).')
    for split_name, split_frame in merged.groupby('split'):
        print(f'{split_name}: {len(split_frame)} rows')


if __name__ == '__main__':
    main()
