"""Dataset name resolution for model/dataset experiment entrypoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any


DATASET_CATALOG: dict[str, dict[str, Any]] = {
    'sp500': {
        'processed_path': 'data/processed/yahoo_finance_daily_^GSPC_processed.csv',
        'metadata_path': 'data/processed/yahoo_finance_daily_metadata.json',
        'source_tickers': ['^GSPC'],
    },
    'bitcoin': {
        'processed_path': 'data/processed/yahoo_finance_daily_BTC-USD_processed.csv',
        'metadata_path': 'data/processed/yahoo_finance_daily_metadata.json',
        'source_tickers': ['BTC-USD'],
    },
    'btc': {
        'processed_path': 'data/processed/yahoo_finance_daily_BTC-USD_processed.csv',
        'metadata_path': 'data/processed/yahoo_finance_daily_metadata.json',
        'source_tickers': ['BTC-USD'],
    },
    'yahoo_finance_daily': {
        'processed_path': 'data/processed/yahoo_finance_daily_processed.csv',
        'metadata_path': 'data/processed/yahoo_finance_daily_metadata.json',
        'source_tickers': ['^GSPC', 'BTC-USD'],
    },
}


def resolve_dataset_paths(
    dataset: str,
    data_config: dict[str, Any] | None = None,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve a dataset name to the processed CSV and optional metadata path."""
    config = dict(data_config or {})
    requested = str(dataset)
    catalog_entry = DATASET_CATALOG.get(requested.lower(), {})
    configured_dataset = str(config.get('dataset_name', '')) if config.get('dataset_name') else None

    if data_path is not None:
        processed_path = Path(data_path)
    elif configured_dataset == requested and config.get('processed_path'):
        processed_path = Path(config['processed_path'])
    elif catalog_entry.get('processed_path'):
        processed_path = Path(catalog_entry['processed_path'])
    elif config.get('processed_path') and not configured_dataset:
        processed_path = Path(config['processed_path'])
    else:
        processed_path = Path('data/processed') / f'{requested}_processed.csv'

    metadata_value = catalog_entry.get('metadata_path') or config.get('metadata_path')
    metadata_path = Path(metadata_value) if metadata_value else processed_path.with_name(f'{requested}_metadata.json')

    return {
        'dataset_name': requested,
        'processed_path': processed_path,
        'metadata_path': metadata_path,
        'catalog_entry': catalog_entry,
    }
