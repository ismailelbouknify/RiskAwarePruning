"""Smoke tests for Yahoo Finance download, feature generation, and splits."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

PANDAS_AVAILABLE = importlib.util.find_spec('pandas') is not None
NUMPY_AVAILABLE = importlib.util.find_spec('numpy') is not None


@unittest.skipUnless(PANDAS_AVAILABLE and NUMPY_AVAILABLE, 'pandas and numpy are required')
class DataPipelineSmokeTest(unittest.TestCase):
    def test_mocked_yfinance_download_writes_csv_and_metadata(self) -> None:
        import pandas as pd

        from riskaware_pruning.data.download_yfinance import download_ticker

        frame = pd.DataFrame(
            {
                'Open': [99.0, 100.0, 101.0],
                'High': [101.0, 102.0, 103.0],
                'Low': [98.0, 99.0, 100.0],
                'Close': [100.0, 101.0, 102.0],
                'Adj Close': [100.0, 101.0, 102.0],
                'Volume': [1000, 1100, 1200],
            },
            index=pd.DatetimeIndex(['2020-01-01', '2020-01-02', '2020-01-03'], name='Date'),
        )
        fake_yfinance = types.SimpleNamespace(download=lambda *args, **kwargs: frame)
        with TemporaryDirectory() as tmp_dir, patch.dict(sys.modules, {'yfinance': fake_yfinance}):
            summary = download_ticker('TEST', '2020-01-01', '2020-01-04', '1d', tmp_dir)
            self.assertEqual(summary.rows, 3)
            self.assertTrue(Path(summary.path).exists())
            self.assertTrue(Path(summary.path).with_suffix('.metadata.json').exists())

    def test_feature_generation_and_split_assignment(self) -> None:
        import pandas as pd

        from riskaware_pruning.data.features import FeatureConfig, generate_features
        from riskaware_pruning.data.schema import DEFAULT_TARGET_COLUMN
        from riskaware_pruning.data.splits import assign_chronological_splits

        dates = pd.date_range('2015-01-01', periods=90, freq='D')
        frame = pd.DataFrame(
            {
                'date': dates,
                'ticker': 'TEST',
                'close': [100.0 + index for index in range(len(dates))],
                'volume': [1000.0 + index for index in range(len(dates))],
            }
        )
        config = FeatureConfig(
            short_return_windows=(2,),
            medium_return_windows=(3,),
            rolling_volatility_window=5,
            horizon=5,
        )
        processed, metadata = generate_features(frame, config=config)
        split = assign_chronological_splits(processed)
        self.assertIn(DEFAULT_TARGET_COLUMN, split.columns)
        self.assertIn('rolling_volatility_5', metadata['features_generated'])
        self.assertTrue({'train'}.issuperset(set(split['split'].dropna().unique())))

    def test_window_dataset_keeps_ticker_boundaries(self) -> None:
        import pandas as pd

        from riskaware_pruning.data.datasets import ForecastWindowDataset

        dates = pd.date_range('2015-01-01', periods=5, freq='D')
        frame = pd.DataFrame(
            {
                'date': list(dates) + list(dates),
                'ticker': ['A'] * 5 + ['B'] * 5,
                'feature': list(range(5)) + list(range(10, 15)),
                'target_log_return_h5': [0.1] * 10,
            }
        )
        dataset = ForecastWindowDataset(frame, ['feature'], 'target_log_return_h5', lookback=3)
        self.assertEqual(len(dataset), 6)
        self.assertEqual(dataset[0]['ticker'], 'A')
        self.assertEqual(dataset[3]['ticker'], 'B')

    def test_tslib_compat_windows_build_leakage_safe_future_target_series(self) -> None:
        import pandas as pd

        from riskaware_pruning.data.datasets import build_split_datasets

        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        frame = pd.DataFrame(
            {
                'date': dates,
                'ticker': 'TEST',
                'feature': range(len(dates)),
                'target_log_return_h2': [float(index) for index in range(len(dates))],
                'split': ['train'] * 6 + ['val'] * 2 + ['test'] * 2,
            }
        )
        split_datasets, spec = build_split_datasets(
            frame,
            target_column='target_log_return_h2',
            lookback=3,
            feature_columns=['feature'],
            label_len=0,
            pred_len=1,
            features_mode='MS',
            tslib_compat=True,
        )
        self.assertEqual(spec.feature_columns[-1], 'observed_target_log_return_h2')
        self.assertIsNotNone(spec.target_feature_index)
        sample = split_datasets['train'][0]
        self.assertEqual(tuple(sample['x'].shape), (3, 2))
        self.assertEqual(tuple(sample['y'].shape), (1, 2))
        self.assertNotEqual(float(sample['x'][-1, -1]), float(sample['y'][-1, -1]))

    def test_tslib_compat_future_target_rejects_decoder_history(self) -> None:
        import pandas as pd

        from riskaware_pruning.data.datasets import build_split_datasets

        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        frame = pd.DataFrame(
            {
                'date': dates,
                'ticker': 'TEST',
                'feature': range(len(dates)),
                'target_log_return_h2': [float(index) for index in range(len(dates))],
                'split': ['train'] * len(dates),
            }
        )
        with self.assertRaisesRegex(ValueError, 'label_len=0'):
            build_split_datasets(
                frame,
                target_column='target_log_return_h2',
                lookback=3,
                feature_columns=['feature'],
                label_len=1,
                pred_len=1,
                features_mode='MS',
                tslib_compat=True,
            )


if __name__ == '__main__':
    unittest.main()
