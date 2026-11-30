"""Tests for the IJF-revision pruners: Taylor-Matched and the RiskAwareTaylor robustness variants."""

from __future__ import annotations

import unittest

import torch

from tests.test_risk_aware_taylor_v3 import _context, _TinyModel


def _zero_mask(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: (value == 0) for name, value in model.state_dict().items()}


class TaylorMatchedTest(unittest.TestCase):
    def test_registered_with_risk_aware_taylor_config(self) -> None:
        from riskaware_pruning.pruning.registry import CALIBRATION_METHODS, MASKING_METHODS, method_config_filename

        self.assertIn('Taylor-Matched', MASKING_METHODS)
        self.assertIn('Taylor-Matched', CALIBRATION_METHODS)
        self.assertEqual(method_config_filename('Taylor-Matched'), 'risk_aware_taylor.yaml')

    def test_equals_risk_aware_taylor_with_zero_lambda(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3
        from riskaware_pruning.pruning.taylor_matched import prune_taylor_matched

        config = {'min_groups_per_module': 2, 'lambda_unique_risk': 0.0}
        matched = prune_taylor_matched(_TinyModel(), 0.3, _context(method_config=config))
        reference = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context(method_config=config))
        a, b = _zero_mask(matched.model), _zero_mask(reference.model)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertGreater(matched.budget.selected_parameter_budget, 0)


class RobustnessVariantTest(unittest.TestCase):
    def test_variants_registered_and_override_config(self) -> None:
        from riskaware_pruning.pruning.registry import FINANCIAL_SELECTION_METHODS, MASKING_METHODS, method_config_filename
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import ROBUSTNESS_OVERRIDES, prune_risk_aware_taylor_v3

        for name in ROBUSTNESS_OVERRIDES:
            self.assertIn(name, MASKING_METHODS)
            self.assertEqual(method_config_filename(name), 'risk_aware_taylor.yaml')
        self.assertIn('RiskAwareTaylor-RawPnL', FINANCIAL_SELECTION_METHODS)
        outcome = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context(), variant='RiskAwareTaylor-K5')
        self.assertEqual(outcome.details['reporting']['k_position'], 5.0)
        outcome = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context(), variant='RiskAwareTaylor-DQ0.10')
        self.assertEqual(outcome.details['reporting']['downside_quantile'], 0.10)

    def test_raw_pnl_requires_transform_and_uses_raw_scale(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v2 import _pnl_downside_loss
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import _original_scale_pnl_loss, prune_risk_aware_taylor_v3

        with self.assertRaisesRegex(ValueError, 'target_inverse_transform'):
            prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context(), variant='RiskAwareTaylor-RawPnL')
        transform = {'applied': True, 'std': 0.02, 'mean': 0.001, 'mean_multiplier': 5}
        outcome = prune_risk_aware_taylor_v3(
            _TinyModel(), 0.3, _context(target_inverse_transform=transform), variant='RiskAwareTaylor-RawPnL'
        )
        self.assertEqual(outcome.details['reporting']['pnl_return_scale'], 'original')
        p, y = torch.tensor([0.5, -1.0]), torch.tensor([-1.0, 2.0])
        expected = _pnl_downside_loss(p * 0.02 + 0.005, y * 0.02 + 0.005, 25.0)
        self.assertTrue(torch.allclose(_original_scale_pnl_loss(p, y, 25.0, 0.02, 0.005), expected))


if __name__ == '__main__':
    unittest.main()
