"""Tests of the evaluation protocol: regimes, bootstrap, benchmarks, builder, equivalence, diagnostics."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from riskaware_pruning.evaluation.block_bootstrap import circular_block_counts, normalized_weights, romano_wolf
from riskaware_pruning.evaluation.regimes import (
    align_runs, common_origins, regime_masks, split_origin_mask, validation_thresholds,
)


def _frame(n_train: int = 100, n_val: int = 60, n_test: int = 60) -> pd.DataFrame:
    n = n_train + n_val + n_test
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        'date': pd.date_range('2020-01-01', periods=n).strftime('%Y-%m-%d'),
        'split': ['train'] * n_train + ['val'] * n_val + ['test'] * n_test,
        'rolling_volatility_20': rng.uniform(0.01, 0.03, n),
        'target_log_return_h5': rng.normal(0, 0.02, n),
    })


class RegimeTest(unittest.TestCase):
    def test_validation_origins_and_thresholds(self) -> None:
        frame = _frame()
        origins = np.flatnonzero(split_origin_mask(frame, 'val'))
        self.assertEqual((origins[0], origins[-1], len(origins)), (99, 154, 56))
        got = validation_thresholds(frame)
        val = frame.iloc[origins]
        self.assertAlmostEqual(got['val_vol_threshold'], np.percentile(val['rolling_volatility_20'], 80))
        self.assertAlmostEqual(got['val_downside_threshold'], np.percentile(val['target_log_return_h5'], 20))

    def test_thresholds_ignore_train_and_test(self) -> None:
        frame, changed = _frame(), _frame()
        outside = ~split_origin_mask(frame, 'val')
        changed.loc[outside, ['rolling_volatility_20', 'target_log_return_h5']] *= 100
        self.assertEqual(validation_thresholds(frame), validation_thresholds(changed))

    def test_masks_and_alignment(self) -> None:
        masks = regime_masks(np.array([1.0, 2.0]), np.array([-1.0, 0.5]), 2.0, -1.0)
        self.assertEqual(masks['high_volatility'].tolist(), [False, True])
        self.assertEqual(masks['downside_tail'].tolist(), [True, False])
        self.assertEqual(common_origins([['1', '2', '3'], ['3', '2']]), ['2', '3'])
        runs = {'a': {'origin_date': np.array(['1', '2', '3']), 'x': np.arange(3)},
                'b': {'origin_date': np.array(['2', '3']), 'x': np.arange(2), 't': np.float64(7)}}
        aligned = align_runs(runs, common_origins(run['origin_date'] for run in runs.values()))
        self.assertEqual(aligned['a']['x'].tolist(), [1, 2])
        self.assertEqual(float(aligned['b']['t']), 7.0)


class BootstrapTest(unittest.TestCase):
    def test_circular_blocks(self) -> None:
        counts = circular_block_counts(10, 10, 5, np.random.default_rng(0))
        self.assertTrue((counts == 1).all())  # a full-length circular block is a rotation
        counts = circular_block_counts(11, 4, 50, np.random.default_rng(0))
        self.assertTrue((counts.sum(axis=1) == 11).all())
        self.assertTrue(np.allclose(normalized_weights(counts).sum(axis=1), 1))

    def test_monte_carlo_p_value_and_step_down(self) -> None:
        rng = np.random.default_rng(0)
        replicates = rng.normal(size=(499, 3)) + np.array([50.0, 3.0, 0.0])
        se, p, adjusted = romano_wolf(np.array([50.0, 3.0, 0.0]), replicates)
        self.assertEqual(p[0], 1 / 500)
        self.assertEqual(adjusted[0], 1 / 500)
        self.assertTrue((adjusted >= p).all())
        self.assertTrue(adjusted[0] <= adjusted[1] <= adjusted[2])

    def test_empty_regime_replication_is_ignored(self) -> None:
        replicates = np.random.default_rng(0).normal(size=(99, 2)) + 1.0
        replicates[0, 1] = np.nan
        _, p, adjusted = romano_wolf(np.ones(2), replicates)
        self.assertTrue(np.isfinite(p).all() and np.isfinite(adjusted).all())


class FamilyTest(unittest.TestCase):
    def setUp(self) -> None:
        from scripts.inference_common import MODEL_NAMES, SEEDS

        rng = np.random.default_rng(1)
        n = 120
        self.y = rng.normal(0, 0.02, n)
        self.shape = (len(MODEL_NAMES), len(SEEDS), n)
        self.rng = rng
        self.masks = {'full': np.ones(n, bool), 'high_volatility': np.arange(n) < 5, 'downside_tail': self.y < -0.01}

    def test_prediction_loss_family_has_18_hypotheses(self) -> None:
        from scripts.prediction_loss_inference import bootstrap

        yhat = self.rng.normal(0, 0.01, (4, *self.shape))
        frame = bootstrap({'y': self.y, 'yhat': yhat, 'masks': self.masks}, 20, 200, 0)
        self.assertEqual(int(frame.p_romano_wolf.notna().sum()), 18)
        self.assertEqual(int((frame.unit == 'excl_LSTM').sum()), 18)
        row = frame[(frame.level == 'pooled') & (frame.comparator == 'Taylor') & (frame.loss == 'squared') & (frame.subset == 'full')]
        loss = (yhat - self.y) ** 2
        self.assertAlmostEqual(row.mean_diff.item(), (loss[0] - loss[2]).mean())
        # Rare 5-observation regime: some resamples contain none of it.
        self.assertLess(frame[frame.subset == 'high_volatility'].n_valid_replications.min(), 200)

    def test_financial_family_has_60_hypotheses(self) -> None:
        from scripts.financial_diagnostic_inference import ALWAYS_LONG, FAMILY_SIZE, METHODS, bootstrap

        n = len(self.y)
        returns = {m: (np.sign(self.rng.normal(size=self.shape)) * self.y).reshape(-1, n) for m in METHODS}
        returns[ALWAYS_LONG] = np.tile(self.y, (returns['Dense'].shape[0], 1))
        frame = bootstrap(returns, self.masks, 5, 200, 0)
        self.assertEqual(FAMILY_SIZE, 60)
        self.assertEqual(int(frame.p_romano_wolf.notna().sum()), 60)
        self.assertEqual(int((frame.pool == 'excl_LSTM').sum()), 60)


class BenchmarkTest(unittest.TestCase):
    def test_expanding_mean_has_no_look_ahead(self) -> None:
        from scripts.forecast_benchmarks import expanding_mean

        returns = np.array([np.nan, 1.0, 3.0, 100.0])
        self.assertEqual(expanding_mean(returns, np.array([1, 2])).tolist(), [5.0, 10.0])

    def test_ridge_shrinks_to_training_mean_and_selects_on_validation(self) -> None:
        from scripts.forecast_benchmarks import ridge_fit, select_ridge

        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 2, 2))
        y = x.reshape(200, -1) @ np.array([1.0, -1.0, 0.5, 0.0])
        beta, intercept = ridge_fit(x.reshape(200, -1), y, 1e12)
        self.assertTrue(np.allclose(beta, 0, atol=1e-8))
        self.assertAlmostEqual(intercept, y.mean(), places=6)
        alpha, beta, _ = select_ridge({'x': x[:150], 'y': y[:150]}, {'x': x[150:], 'y': y[150:]}, np.array([1e-6, 1e6]))
        self.assertEqual(alpha, 1e-6)
        self.assertTrue(np.allclose(beta, [1, -1, 0.5, 0], atol=1e-4))


class EquivalenceTest(unittest.TestCase):
    def test_rejects_non_finite_and_above_tolerance(self) -> None:
        from scripts.physical_realization import EQUIVALENCE_ATOL, equivalence_failure

        self.assertIsNone(equivalence_failure(1e-5, EQUIVALENCE_ATOL))
        self.assertEqual(equivalence_failure(1.1e-5, EQUIVALENCE_ATOL)[0], 'not_equivalent')
        for value in (math.nan, math.inf):
            self.assertEqual(equivalence_failure(value, EQUIVALENCE_ATOL)[0], 'non_finite_output')

    def test_late_batch_violation_is_detected(self) -> None:
        from riskaware_pruning.pruning.physical import max_output_difference

        class Scaled(torch.nn.Module):
            def __init__(self, factor: float) -> None:
                super().__init__()
                self.factor = factor

            def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
                return batch['x'] * self.factor

        batches = [{'x': torch.zeros(2)}, {'x': torch.ones(2)}]
        self.assertEqual(max_output_difference(Scaled(1.0), Scaled(1.1), batches[:1], 0), 0.0)
        self.assertGreater(max_output_difference(Scaled(1.0), Scaled(1.1), batches, 0), 1e-5)


class ProtectedGroupDiagnosticTest(unittest.TestCase):
    def test_lambda_enters_protected_count_without_changing_selection(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3
        from tests.test_risk_aware_taylor_v3 import _context, _TinyModel

        counts = []
        for lam in (0.0, 1.0):
            outcome = prune_risk_aware_taylor_v3(
                _TinyModel(), 0.3, _context(method_config={'min_groups_per_module': 2, 'lambda_unique_risk': lam}))
            counts.append(outcome.details['reporting']['risk_protected_group_count'])
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1], 0)


class ArchitectureWideTest(unittest.TestCase):
    def test_grid_has_three_methods_and_reads_fallback_roots(self) -> None:
        from scripts import calibration_matched_comparison as builder

        self.assertEqual(list(builder.METHODS.values()), ['PredictiveOnly', 'Weighted-risk', 'RiskAwareTaylor'])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'SP500' / 'LSTM' / 'seed_42'
            (base / 'RiskAwareTaylor_lambda_0').mkdir(parents=True)
            metrics = {key: 1.0 for key, *_ in builder.METRICS}
            (base / 'dense.json').write_text(json.dumps({'status': 'ok', **metrics}))
            (base / 'RiskAwareTaylor_lambda_0' / 'result.json').write_text(json.dumps({'status': 'completed', **metrics}))
            check, rows = builder.completeness_and_rows([Path(tmp) / 'absent', Path(tmp)])
        self.assertEqual(len(check), 126)
        self.assertEqual(int((check.Result_available == 'yes').sum()), 1)
        self.assertEqual(rows.Method.tolist(), ['PredictiveOnly'])


class CalibrationBudgetTest(unittest.TestCase):
    def test_taylor_and_riskaware_share_the_validation_budget(self) -> None:
        from riskaware_pruning.pruning.registry import load_method_config

        config_dir = Path(__file__).resolve().parents[1] / 'configs' / 'pruning'
        for method in ('Taylor', 'RiskAwareTaylor'):
            config = load_method_config(method, config_dir)
            self.assertEqual(config['calibration_batches'], 32)
            self.assertEqual(config['calibration_split'], 'val')

    def test_archived_results_are_not_current(self) -> None:
        from riskaware_pruning.study import EXPERIMENT_PROTOCOL, is_current_protocol

        self.assertFalse(is_current_protocol(None))
        self.assertFalse(is_current_protocol({'status': 'completed', 'pruning_device': 'cpu'}))
        row = {'experiment_protocol': EXPERIMENT_PROTOCOL, 'pruning_device': 'cuda'}
        self.assertTrue(is_current_protocol(row, 'cuda'))
        self.assertFalse(is_current_protocol(row, 'cpu'))


class RobustnessAnalysisTest(unittest.TestCase):
    def test_uses_stored_thresholds(self) -> None:
        from scripts.robustness_analysis import subset_masks

        run = {'target': np.array([-0.03, 0.0, 0.1]), 'origin_rolling_vol_20': np.array([0.1, 0.5, 0.2]),
               'val_vol_threshold': np.float64(0.4), 'val_downside_threshold': np.float64(-0.02)}
        masks = subset_masks(run)
        self.assertEqual(masks['high_vol'].tolist(), [False, True, False])
        self.assertEqual(masks['downside_tail'].tolist(), [True, False, False])
        with self.assertRaisesRegex(ValueError, 'collect_predictions'):
            subset_masks({k: v for k, v in run.items() if k != 'val_vol_threshold'})


class PruningDeviceTest(unittest.TestCase):
    def test_pruning_follows_the_run_device_except_depgraph(self) -> None:
        from riskaware_pruning.pruning.pipeline import PipelineOptions, _pruning_device

        cuda, cpu = torch.device('cuda'), torch.device('cpu')
        self.assertEqual(_pruning_device('Taylor', PipelineOptions(device=cuda)), cuda)
        self.assertEqual(_pruning_device('DepGraph', PipelineOptions(device=cuda)), cpu)
        self.assertEqual(_pruning_device('Taylor', PipelineOptions(device=cuda, pruning_device=cpu)), cpu)


if __name__ == '__main__':
    unittest.main()
