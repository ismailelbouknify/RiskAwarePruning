"""Tests for the DM / moving-block bootstrap utilities."""

from __future__ import annotations

import unittest

import numpy as np


class ForecastTestsTest(unittest.TestCase):
    def test_dm_size_under_ma4_null(self) -> None:
        from riskaware_pruning.evaluation.forecast_tests import diebold_mariano

        rng = np.random.default_rng(0)
        rejections = 0
        for _ in range(400):
            shocks = rng.standard_normal(1004)
            d = np.convolve(shocks, np.ones(5), mode='valid')  # MA(4), mean 0
            rejections += diebold_mariano(d, np.zeros_like(d), 5)['p_value'] < 0.05
        self.assertLess(rejections / 400, 0.10)  # nominal 5%; i.i.d. variance would give ~35%

    def test_dm_detects_shift_and_handles_identical(self) -> None:
        from riskaware_pruning.evaluation.forecast_tests import diebold_mariano

        rng = np.random.default_rng(1)
        a = rng.standard_normal(800) ** 2
        result = diebold_mariano(a, a + 0.5, 5)
        self.assertLess(result['dm_stat'], 0)
        self.assertLess(result['p_value'], 1e-6)
        self.assertEqual(diebold_mariano(a, a, 5)['p_value'], 1.0)

    def test_moving_blocks_and_bootstrap(self) -> None:
        from riskaware_pruning.evaluation.forecast_tests import block_bootstrap, moving_block_indices

        rng = np.random.default_rng(2)
        idx = moving_block_indices(103, 10, rng)
        self.assertEqual(idx.size, 103)
        self.assertTrue(np.all((idx >= 0) & (idx < 103)))
        self.assertTrue(np.all(np.diff(idx[:10]) == 1))
        x = rng.standard_normal(500) + 1.0
        ci = block_bootstrap(lambda i: float(x[i].mean()), 500, 10, 300, 0)
        self.assertLess(ci['ci_low'], 1.0)
        self.assertGreater(ci['ci_high'], 1.0)
        self.assertLess(ci['boot_p'], 0.01)

    def test_holm(self) -> None:
        from riskaware_pruning.evaluation.forecast_tests import holm

        adjusted = holm([0.01, 0.04, float('nan'), 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[3], 0.06)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertTrue(np.isnan(adjusted[2]))


if __name__ == '__main__':
    unittest.main()
