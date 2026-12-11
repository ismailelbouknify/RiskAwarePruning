"""Tests for RiskAwareTaylor, the final unique-risk protective masking pruner
(implemented in src/riskaware_pruning/pruning/risk_aware_taylor_v3.py)."""

from __future__ import annotations

import unittest

import torch
from torch import nn


class _TinyModel(nn.Module):
    """Batch-dict model matching the pipeline's forward convention."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.hidden = nn.Linear(4, 6)
        self.head = nn.Linear(6, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(torch.relu(self.hidden(batch['x'].flatten(1))))


def _batches(num: int = 3) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    batches = []
    for _ in range(num):
        x = torch.randn(16, 4, generator=generator)
        # Targets have both signs, so downside tail and PnL losses are non-trivial.
        batches.append({'x': x, 'y': x.sum(dim=1, keepdim=True)})
    return batches


def _context(**overrides: object):
    from riskaware_pruning.pruning.methods import PruningContext

    kwargs: dict[str, object] = {
        'dataset': 'SP500',
        'model_display': 'Tiny',
        'model_key': 'tiny',
        'seed': 42,
        'device': torch.device('cpu'),
        'method_config': {'min_groups_per_module': 2},
        'calibration_batches': _batches(),
    }
    kwargs.update(overrides)
    return PruningContext(**kwargs)


class RiskAwareTaylorFinalPruningTest(unittest.TestCase):
    def test_registered_as_masking_calibration_method_with_variants(self) -> None:
        from riskaware_pruning.pruning.registry import (
            CALIBRATION_METHODS,
            MASKING_METHODS,
            canonical_method_name,
            method_config_filename,
        )

        variants = [
            'RiskAwareTaylor',
            'RiskAwareTaylor-Full',
            'RiskAwareTaylor-StressOnly',
            'RiskAwareTaylor-DownsideOnly',
            'RiskAwareTaylor-PnLOnly',
        ]
        for variant in variants:
            self.assertEqual(canonical_method_name(variant.lower()), variant)
            self.assertIn(variant, MASKING_METHODS)
            self.assertIn(variant, CALIBRATION_METHODS)
            self.assertEqual(method_config_filename(variant), 'risk_aware_taylor.yaml')

    def test_requires_calibration_batches(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        with self.assertRaisesRegex(ValueError, 'calibration batches'):
            prune_risk_aware_taylor_v3(_TinyModel(), 0.2, _context(calibration_batches=None))

    def test_rejects_unknown_orthogonalization(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        with self.assertRaisesRegex(ValueError, 'orthogonalization'):
            prune_risk_aware_taylor_v3(_TinyModel(), 0.2, _context(method_config={'orthogonalization': 'pca'}))

    def test_rejects_all_components_disabled(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        config = {'use_stress': False, 'use_downside_tail': False, 'use_pnl_downside': False}
        with self.assertRaisesRegex(ValueError, 'risk component'):
            prune_risk_aware_taylor_v3(_TinyModel(), 0.2, _context(method_config=config))

    def test_prunes_under_parameter_matched_budget(self) -> None:
        from riskaware_pruning.pruning.methods import MASKING_NOTE
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        model = _TinyModel()
        outcome = prune_risk_aware_taylor_v3(model, 0.3, _context())
        self.assertEqual(outcome.method, 'RiskAwareTaylor')
        self.assertEqual(outcome.mode, 'masking')
        self.assertFalse(outcome.structural_pruning_applied)
        self.assertEqual(outcome.parameters_before, outcome.parameters_after)
        self.assertEqual(outcome.parameter_reduction, 0)
        self.assertEqual(outcome.note, MASKING_NOTE)
        self.assertEqual(outcome.details['selection_budget'], 'parameter_matched')
        self.assertGreater(outcome.budget.selected_group_count, 0)
        self.assertGreater(outcome.budget.achieved_parameter_sparsity, 0.0)
        self.assertLessEqual(outcome.budget.selected_parameter_budget, outcome.budget.target_parameter_budget)
        # Gradients must be cleared after scoring so the saved checkpoint is clean.
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_difference_orthogonalization_is_default(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import DEFAULTS, prune_risk_aware_taylor_v3

        self.assertEqual(DEFAULTS['orthogonalization'], 'difference')
        self.assertEqual(DEFAULTS['aggregation'], 'protective_unique_risk_max')
        outcome = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context())
        reporting = outcome.details['reporting']
        self.assertEqual(reporting['orthogonalization'], 'difference')
        self.assertEqual(reporting['aggregation'], 'protective_unique_risk_max')
        self.assertEqual(outcome.details['risk_components'], ['downside', 'pnl_downside', 'stress'])

    def test_residual_orthogonalization_supported(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        config = {'min_groups_per_module': 2, 'orthogonalization': 'residual'}
        outcome = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context(method_config=config))
        self.assertEqual(outcome.details['reporting']['orthogonalization'], 'residual')

    def test_reporting_metadata_and_diagnostics_present(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        outcome = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context())
        reporting = outcome.details['reporting']
        self.assertEqual(reporting['calibration_batches'], 3)
        self.assertEqual(reporting['volatility_window'], 20)
        self.assertEqual(reporting['stress_percentile'], 80)
        self.assertEqual(reporting['downside_quantile'], 0.20)
        self.assertEqual(reporting['lambda_stress'], 2.0)
        self.assertEqual(reporting['lambda_downside'], 2.0)
        self.assertEqual(reporting['lambda_unique_risk'], 1.0)
        self.assertEqual(reporting['k_position'], 25.0)
        self.assertTrue(reporting['use_stress'])
        self.assertTrue(reporting['use_downside_tail'])
        self.assertTrue(reporting['use_pnl_downside'])
        self.assertEqual(reporting['score_normalization'], 'rank')
        self.assertGreater(reporting['downside_fraction'], 0.1)
        self.assertLess(reporting['downside_fraction'], 0.35)
        self.assertGreaterEqual(reporting['stress_fraction'], 0.0)
        self.assertTrue(-1.0 <= reporting['pred_risk_spearman'] <= 1.0)
        self.assertTrue(-1.0 <= reporting['pred_unique_risk_spearman'] <= 1.0)
        self.assertTrue(0.0 <= reporting['taylor_riskaware_jaccard'] <= 1.0)
        total = outcome.budget.total_group_count
        self.assertEqual(
            reporting['risk_protected_group_count'] + reporting['predictive_protected_group_count'], total
        )

    def test_unique_risk_decorrelates_from_pred(self) -> None:
        """pred_unique_risk_spearman must not exceed pred_risk_spearman: the
        positive rank excess removes the predictive component from the risk score."""
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        reporting = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context()).details['reporting']
        self.assertLessEqual(reporting['pred_unique_risk_spearman'], reporting['pred_risk_spearman'])

    def test_scores_are_deterministic(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import prune_risk_aware_taylor_v3

        first = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context())
        second = prune_risk_aware_taylor_v3(_TinyModel(), 0.3, _context())
        self.assertEqual(first.budget.as_dict(), second.budget.as_dict())
        self.assertEqual(first.details['reporting'], second.details['reporting'])
        self.assertTrue(torch.equal(first.model.hidden.weight, second.model.hidden.weight))

    def test_variant_flags_are_forced(self) -> None:
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import RISK_AWARE_TAYLOR_METHODS

        outcome = RISK_AWARE_TAYLOR_METHODS['RiskAwareTaylor-StressOnly'](_TinyModel(), 0.3, _context())
        self.assertEqual(outcome.method, 'RiskAwareTaylor-StressOnly')
        reporting = outcome.details['reporting']
        self.assertTrue(reporting['use_stress'])
        self.assertFalse(reporting['use_downside_tail'])
        self.assertFalse(reporting['use_pnl_downside'])
        self.assertEqual(outcome.details['risk_components'], ['stress'])

    def test_difference_unique_risk_formula(self) -> None:
        """S_unique_risk = max(0, S_risk_raw - S_pred): only risk importance in
        excess of predictive importance survives."""
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import _difference_unique_risk

        pred = {('m', 0): 1.0, ('m', 1): 0.0, ('m', 2): 0.5}
        risk = {('m', 0): 0.5, ('m', 1): 1.0, ('m', 2): 0.5}
        unique = _difference_unique_risk(pred, risk)
        self.assertEqual(unique[('m', 0)], 0.0)  # risk not above pred -> no unique risk
        self.assertEqual(unique[('m', 1)], 1.0)  # high risk, no pred -> fully unique
        self.assertEqual(unique[('m', 2)], 0.0)

    def test_residual_unique_risk_removes_linear_dependence(self) -> None:
        """When S_risk_raw is an exact affine function of S_pred, every
        residual is zero: no unique risk signal exists."""
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import _residual_unique_risk

        pred = {('m', index): index / 4.0 for index in range(5)}
        risk = {key: 0.5 * value + 0.2 for key, value in pred.items()}
        unique = _residual_unique_risk(pred, risk)
        for value in unique.values():
            self.assertAlmostEqual(value, 0.0, places=12)

    def test_zero_floor_rank_normalize_keeps_zero_block_at_zero(self) -> None:
        """Groups with exactly zero unique risk must stay at 0 instead of
        inheriting the tied block's mean rank, so they get no spurious protection."""
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import _zero_floor_rank_normalize

        scores = {('m', 0): 0.0, ('m', 1): 0.0, ('m', 2): 0.0, ('m', 3): 0.4, ('m', 4): 0.9}
        normalized = _zero_floor_rank_normalize(scores)
        self.assertEqual(normalized[('m', 0)], 0.0)
        self.assertEqual(normalized[('m', 1)], 0.0)
        self.assertEqual(normalized[('m', 2)], 0.0)
        self.assertGreater(normalized[('m', 3)], 0.0)
        self.assertEqual(normalized[('m', 4)], 1.0)

    def test_protective_rule_protects_unique_risk_specialists(self) -> None:
        """A group with high unique risk and low predictive importance must be
        protected, while a group low in both is pruned first."""
        pred = {('m', 0): 1.0, ('m', 1): 0.05, ('m', 2): 0.1}
        unique = {('m', 0): 0.0, ('m', 1): 0.95, ('m', 2): 0.0}
        final = {key: max(pred[key], 1.0 * unique[key]) for key in pred}
        self.assertEqual(min(final, key=final.get), ('m', 2))
        self.assertGreater(final[('m', 1)], final[('m', 2)])


if __name__ == '__main__':
    unittest.main()
