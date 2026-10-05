"""Regression tests for the dense-training result store (`scripts/train_dense.py`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import importlib.util
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _load_train_dense():
    spec = importlib.util.spec_from_file_location('train_dense', ROOT / 'scripts' / 'train_dense.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['train_dense'] = module
    spec.loader.exec_module(module)
    return module


class ReportingPipelineTest(unittest.TestCase):
    def _write_json(self, path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload), encoding='utf-8')
        return path

    def _write_csv_rows(self, path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return path

    def test_experiment_result_store_writes_new_models_without_flops_or_zero_baseline(self) -> None:
        ExperimentResultStore = _load_train_dense().ExperimentResultStore
        from riskaware_pruning.study import RESULT_FIELDNAMES

        with tempfile.TemporaryDirectory() as tmpdir:
            store = ExperimentResultStore(Path(tmpdir))
            row = {field: '' for field in RESULT_FIELDNAMES}
            row.update(
                {
                    'dataset': 'SP500',
                    'model': 'StockMixer',
                    'method': 'Dense',
                    'pruning_rate': 0.0,
                    'seed': 42,
                    'split': 'test',
                    'epochs': 1,
                    'best_epoch': 1,
                    'best_val_mse': 0.1,
                    'metric_scale': 'real_return',
                    'parameters': 100,
                    'sparsity': 0.0,
                    'latency_ms_per_batch': 1.0,
                    'latency_ms_per_example': 0.1,
                    'energy_kwh': 0.0,
                    'co2_kg': 0.0,
                    'mse': 0.2,
                    'mae': 0.3,
                    'directional_accuracy': 0.6,
                    'sortino_ratio': 0.4,
                    'max_drawdown': 0.5,
                }
            )
            lstm_row = dict(row, model='LSTM')
            baseline_row = dict(
                row,
                model='NaiveLastReturn',
                method='Baseline',
                epochs=0,
                best_epoch=0,
                best_val_mse=float('nan'),
                parameters=0,
                sparsity=0.0,
                latency_ms_per_batch=0.0,
                latency_ms_per_example=0.0,
            )
            _, global_csv = store.save_experiment_results(row, extra_global_rows=[lstm_row, baseline_row])

            with global_csv.open('r', encoding='utf-8', newline='') as fh:
                rows = list(csv.DictReader(fh))
                fieldnames = list(rows[0].keys()) if rows else []

            self.assertEqual(fieldnames, RESULT_FIELDNAMES)
            self.assertNotIn('flops', fieldnames)
            self.assertNotIn('macs_total', fieldnames)
            self.assertEqual({record['model'] for record in rows}, {'StockMixer', 'LSTM', 'NaiveLastReturn'})
            self.assertNotIn('NaiveZeroReturn', {record['model'] for record in rows})

if __name__ == '__main__':
    unittest.main()
