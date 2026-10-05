"""Tests for the row-based pruning results schema and comparison reports."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest


def _detail_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        'dataset': 'SP500',
        'model': 'TimeMixer',
        'method': 'Magnitude',
        'seed': 42,
        'pruning_rate': 0.2,
        'target_sparsity': 0.2,
        'mode': 'masking',
        'device': 'cpu',
        'eval_split': 'test',
        'status': 'completed',
        'dense_consistency': 'ok',
        'dense_mse': 0.001,
        'dense_mae': 0.02,
        'pruned_mse': 0.002,
        'pruned_mae': 0.03,
        'pruned_directional_accuracy': 0.55,
        'pruned_sortino_ratio': 0.1,
        'pruned_max_drawdown': 0.8,
        'latency_ms_dense': 10.0,
        'latency_ms_pruned': 9.5,
        'achieved_parameter_sparsity': 0.19,
        'achieved_group_sparsity': 0.25,
        'structural_pruning_applied': False,
        'parameter_reduction': 0,
        'parameters_before': 1000,
        'parameters_after': 1000,
        'energy_kwh_pruned': 1.5e-4,
        'co2_kg_pruned': 2.5e-5,
    }
    row.update(overrides)
    return row


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open('r', encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


class PruningResultsFormatTest(unittest.TestCase):
    def test_main_csv_uses_common_schema_with_dense_as_row(self) -> None:
        from riskaware_pruning.pruning.results import MAIN_RESULT_FIELDNAMES, PruningResultStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PruningResultStore(tmpdir)
            store.save_main(
                {
                    'dataset': 'SP500',
                    'model': 'TimeMixer',
                    'method': 'Dense',
                    'seed': 42,
                    'pruning_rate': 0,
                    'device': 'cpu',
                    'params': 1000,
                    'mse': 0.001,
                    'achieved_group_sparsity': 0.0,
                    'achieved_parameter_sparsity': 0.0,
                    'structural_pruning_applied': False,
                    'parameter_reduction': 0,
                    'status': 'completed',
                }
            )
            store.save(_detail_row())

            fieldnames, rows = _read_csv(store.pruning_csv)
            self.assertEqual(fieldnames, MAIN_RESULT_FIELDNAMES)
            self.assertNotIn('dense_mse', fieldnames)
            self.assertNotIn('latency_ms_dense', fieldnames)
            self.assertEqual([row['method'] for row in rows], ['Dense', 'Magnitude'])

            dense, magnitude = rows
            self.assertEqual(dense['pruning_rate'], '0')
            self.assertEqual(dense['achieved_parameter_sparsity'], '0')
            self.assertEqual(dense['structural_pruning_applied'], 'false')
            self.assertEqual(dense['status'], 'completed')
            # The pruned row's metrics come from the pruned_* detail fields.
            self.assertEqual(magnitude['mse'], '0.002')
            self.assertEqual(magnitude['latency_ms'], '9.5')
            self.assertEqual(magnitude['params'], '1000')
            self.assertEqual(magnitude['energy_kwh'], '0.00015')

    def test_details_csv_keeps_full_dense_vs_pruned_schema(self) -> None:
        from riskaware_pruning.pruning.results import DETAIL_RESULT_FIELDNAMES, PruningResultStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PruningResultStore(tmpdir)
            store.save(_detail_row())
            fieldnames, rows = _read_csv(store.details_csv)
            self.assertEqual(fieldnames, DETAIL_RESULT_FIELDNAMES)
            self.assertEqual(rows[0]['dense_mse'], '0.001')
            self.assertEqual(rows[0]['latency_ms_dense'], '10')

    def test_rerun_upserts_row_in_place(self) -> None:
        from riskaware_pruning.pruning.results import PruningResultStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PruningResultStore(tmpdir)
            store.save(_detail_row(pruned_mse=0.002))
            store.save(_detail_row(pruned_mse=0.004))
            _, rows = _read_csv(store.pruning_csv)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['mse'], '0.004')

    def test_reports_group_models_with_dense_first(self) -> None:
        from riskaware_pruning.pruning.pipeline import expected_pending_row  # noqa: F401 - import check only
        from riskaware_pruning.pruning.report import generate_pruning_reports
        from riskaware_pruning.pruning.results import PruningResultStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = PruningResultStore(tmpdir)
            # Saved out of order: method row before its Dense baseline.
            store.save(_detail_row())
            store.save(_detail_row(method='Random', pruned_mse=0.003))
            store.save_main(
                {
                    'dataset': 'SP500',
                    'model': 'TimeMixer',
                    'method': 'Dense',
                    'seed': 42,
                    'pruning_rate': 0,
                    'device': 'cpu',
                    'params': 1000,
                    'mse': 0.001,
                    'latency_ms': 10.0,
                    'achieved_group_sparsity': 0.0,
                    'achieved_parameter_sparsity': 0.0,
                    'structural_pruning_applied': False,
                    'parameter_reduction': 0,
                    'status': 'completed',
                }
            )
            paths = generate_pruning_reports(tmpdir)

            _, comparison = _read_csv(paths['comparison'])
            self.assertEqual([row['method'] for row in comparison], ['Dense', 'Random', 'Magnitude'])

            markdown = paths['comparison_md'].read_text(encoding='utf-8')
            self.assertIn('| TimeMixer | Dense |', markdown)
            # Model name appears once per block; method rows leave it blank.
            self.assertIn('|  | Random |', markdown)

            latex = paths['comparison_tex'].read_text(encoding='utf-8')
            self.assertIn('\\toprule', latex)
            self.assertIn('TimeMixer & Dense', latex)

            _, summary = _read_csv(paths['summary'])
            by_method = {row['method']: row for row in summary}
            # mse ratio vs the Dense row of the same (dataset, model, seed).
            self.assertAlmostEqual(float(by_method['Magnitude']['mean_mse_ratio_vs_dense']), 2.0)
            self.assertAlmostEqual(float(by_method['Random']['mean_mse_ratio_vs_dense']), 3.0)
            self.assertAlmostEqual(float(by_method['Dense']['mean_mse_ratio_vs_dense']), 1.0)


if __name__ == '__main__':
    unittest.main()
