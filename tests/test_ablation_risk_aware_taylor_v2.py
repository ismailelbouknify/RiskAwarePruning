"""Tests for the RiskAwareTaylorV2 protective masking pruner."""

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


class RiskAwareTaylorV2PruningTest(unittest.TestCase):
    def test_registered_as_masking_calibration_method_with_variants(self) -> None:
        from riskaware_pruning.pruning.registry import (
            CALIBRATION_METHODS,
            MASKING_METHODS,
            canonical_method_name,
            method_config_filename,
        )

        variants = [
            'RiskAwareTaylorV2',
            'RiskAwareTaylorV2-Full',
            'RiskAwareTaylorV2-StressOnly',
            'RiskAwareTaylorV2-DownsideOnly',
            'RiskAwareTaylorV2-PnLOnly',
        ]
        for variant in variants:
            self.assertEqual(canonical_method_name(variant.lower()), variant)
            self.assertIn(variant, MASKING_METHODS)
            self.assertIn(variant, CALIBRATION_METHODS)
            self.assertEqual(method_config_filename(variant), 'ablations/risk_aware_taylor_v2.yaml')

    def test_requires_calibration_batches(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        with self.assertRaisesRegex(ValueError, 'calibration batches'):
            prune_risk_aware_taylor_v2(_TinyModel(), 0.2, _context(calibration_batches=None))

    def test_rejects_unknown_aggregation(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        with self.assertRaisesRegex(ValueError, 'aggregation'):
            prune_risk_aware_taylor_v2(_TinyModel(), 0.2, _context(method_config={'aggregation': 'mean'}))

    def test_rejects_all_components_disabled(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        config = {'use_stress': False, 'use_downside_tail': False, 'use_pnl_downside': False}
        with self.assertRaisesRegex(ValueError, 'risk component'):
            prune_risk_aware_taylor_v2(_TinyModel(), 0.2, _context(method_config=config))

    def test_prunes_under_parameter_matched_budget(self) -> None:
        from riskaware_pruning.pruning.methods import MASKING_NOTE
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        model = _TinyModel()
        outcome = prune_risk_aware_taylor_v2(model, 0.3, _context())
        self.assertEqual(outcome.method, 'RiskAwareTaylorV2')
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

    def test_protective_max_is_default_and_formula_holds(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import DEFAULTS, prune_risk_aware_taylor_v2

        self.assertEqual(DEFAULTS['aggregation'], 'protective_max')
        outcome = prune_risk_aware_taylor_v2(_TinyModel(), 0.3, _context())
        reporting = outcome.details['reporting']
        self.assertEqual(reporting['aggregation'], 'protective_max')
        self.assertTrue(reporting['use_stress'])
        self.assertTrue(reporting['use_downside_tail'])
        self.assertTrue(reporting['use_pnl_downside'])
        self.assertEqual(outcome.details['risk_components'], ['downside', 'pnl_downside', 'stress'])

    def test_reporting_metadata_and_diagnostics_present(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        outcome = prune_risk_aware_taylor_v2(_TinyModel(), 0.3, _context())
        reporting = outcome.details['reporting']
        self.assertEqual(reporting['calibration_batches'], 3)
        self.assertEqual(reporting['volatility_window'], 20)
        self.assertEqual(reporting['stress_percentile'], 80)
        self.assertEqual(reporting['lambda_stress'], 2.0)
        self.assertEqual(reporting['downside_quantile'], 0.20)
        self.assertEqual(reporting['lambda_downside'], 2.0)
        self.assertEqual(reporting['lambda_risk'], 1.0)
        self.assertEqual(reporting['k_position'], 25.0)
        self.assertEqual(reporting['score_normalization'], 'rank')
        # The downside tail must cover ~20% of the 48 calibration targets.
        self.assertGreater(reporting['downside_fraction'], 0.1)
        self.assertLess(reporting['downside_fraction'], 0.35)
        self.assertGreaterEqual(reporting['stress_fraction'], 0.0)
        self.assertLess(reporting['stress_fraction'], 1.0)
        self.assertTrue(0.0 <= reporting['taylor_jaccard_overlap'] <= 1.0)
        self.assertTrue(-1.0 <= reporting['taylor_score_spearman'] <= 1.0)
        self.assertTrue(-1.0 <= reporting['pred_risk_spearman'] <= 1.0)
        kept = outcome.budget.total_group_count - outcome.budget.selected_group_count
        self.assertEqual(reporting['protected_mainly_by_risk'] + reporting['protected_mainly_by_pred'], kept)

    def test_scores_are_deterministic(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import prune_risk_aware_taylor_v2

        first = prune_risk_aware_taylor_v2(_TinyModel(), 0.3, _context())
        second = prune_risk_aware_taylor_v2(_TinyModel(), 0.3, _context())
        self.assertEqual(first.budget.as_dict(), second.budget.as_dict())
        self.assertEqual(first.details['reporting'], second.details['reporting'])
        self.assertTrue(torch.equal(first.model.hidden.weight, second.model.hidden.weight))

    def test_variant_flags_are_forced(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import RISK_AWARE_TAYLOR_V2_METHODS

        outcome = RISK_AWARE_TAYLOR_V2_METHODS['RiskAwareTaylorV2-StressOnly'](_TinyModel(), 0.3, _context())
        self.assertEqual(outcome.method, 'RiskAwareTaylorV2-StressOnly')
        reporting = outcome.details['reporting']
        self.assertTrue(reporting['use_stress'])
        self.assertFalse(reporting['use_downside_tail'])
        self.assertFalse(reporting['use_pnl_downside'])
        self.assertEqual(outcome.details['risk_components'], ['stress'])

    def test_downside_tail_mask_uses_quantile(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import _downside_tail_mask

        series = torch.arange(100, dtype=torch.float32)
        mask, threshold = _downside_tail_mask(series, 0.20)
        self.assertAlmostEqual(float(mask.mean()), 0.20, places=2)
        # The tail must be the WORST returns, not just any negatives.
        self.assertTrue(torch.all(mask[:20] == 1.0))
        self.assertTrue(torch.all(mask[21:] == 0.0))
        self.assertLessEqual(threshold, float(series[20]))

    def test_pnl_downside_loss_is_differentiable_and_penalizes_losses(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import _pnl_downside_loss

        prediction = torch.tensor([0.5, -0.5], requires_grad=True)
        target = torch.tensor([-1.0, 1.0])  # both positions lose money
        loss = _pnl_downside_loss(prediction, target, k_position=25.0)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(prediction.grad)
        winning = _pnl_downside_loss(torch.tensor([0.5, -0.5]), torch.tensor([1.0, -1.0]), 25.0)
        self.assertEqual(float(winning), 0.0)  # winning positions carry no downside penalty

    def test_protective_max_differs_from_weighted_average_selection(self) -> None:
        """A group ranked high by exactly one component must be protected under
        protective_max even when a weighted average would prune it."""
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v2 import _rank_normalize

        pred_specialist, risk_specialist, generalist, weak = ('m', 0), ('m', 1), ('m', 2), ('m', 3)
        pred = {pred_specialist: 0.9, risk_specialist: 0.05, generalist: 0.5, weak: 0.2}
        risk = {pred_specialist: 0.05, risk_specialist: 0.9, generalist: 0.5, weak: 0.2}
        pred_rank = _rank_normalize(pred)
        risk_rank = _rank_normalize(risk)
        protective = {key: max(pred_rank[key], risk_rank[key]) for key in pred_rank}
        weighted = {key: 0.5 * pred_rank[key] + 0.5 * risk_rank[key] for key in pred_rank}
        # Both prune the weak group first...
        self.assertEqual(min(protective, key=protective.get), weak)
        self.assertEqual(min(weighted, key=weighted.get), weak)
        # ... but the weighted average dilutes the specialists below the
        # generalist, while protective_max fully protects them.
        self.assertLess(weighted[pred_specialist], weighted[generalist])
        self.assertLess(weighted[risk_specialist], weighted[generalist])
        self.assertEqual(protective[pred_specialist], 1.0)
        self.assertEqual(protective[risk_specialist], 1.0)
        self.assertGreater(protective[pred_specialist], protective[generalist])


if __name__ == '__main__':
    unittest.main()
