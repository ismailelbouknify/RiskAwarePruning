"""Tests for the RiskAwareTaylor masking pruner."""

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
        # Targets have both signs, so the downside mask is non-trivial.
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


class RiskAwareTaylorPruningTest(unittest.TestCase):
    def test_registered_as_masking_calibration_method(self) -> None:
        from riskaware_pruning.pruning.registry import (
            CALIBRATION_METHODS,
            MASKING_METHODS,
            canonical_method_name,
            method_config_filename,
        )

        # V1 is an ablation now: the plain 'RiskAwareTaylor' name belongs to
        # the final unique-risk method (see test_risk_aware_taylor_v3.py).
        self.assertEqual(canonical_method_name('riskawaretaylorv1'), 'RiskAwareTaylorV1')
        self.assertIn('RiskAwareTaylorV1', MASKING_METHODS)
        self.assertIn('RiskAwareTaylorV1', CALIBRATION_METHODS)
        self.assertEqual(method_config_filename('RiskAwareTaylorV1'), 'ablations/risk_aware_taylor_v1.yaml')

    def test_requires_calibration_batches(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import prune_risk_aware_taylor_v1

        with self.assertRaisesRegex(ValueError, 'calibration batches'):
            prune_risk_aware_taylor_v1(_TinyModel(), 0.2, _context(calibration_batches=None))

    def test_rejects_weights_not_summing_to_one(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import prune_risk_aware_taylor_v1

        context = _context(method_config={'alpha': 0.5, 'beta': 0.5, 'gamma': 0.5})
        with self.assertRaisesRegex(ValueError, 'alpha \\+ beta \\+ gamma'):
            prune_risk_aware_taylor_v1(_TinyModel(), 0.2, context)

    def test_prunes_under_parameter_matched_budget(self) -> None:
        from riskaware_pruning.pruning.methods import MASKING_NOTE
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import prune_risk_aware_taylor_v1

        model = _TinyModel()
        outcome = prune_risk_aware_taylor_v1(model, 0.3, _context())
        self.assertEqual(outcome.method, 'RiskAwareTaylorV1')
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

    def test_reporting_metadata_present(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import prune_risk_aware_taylor_v1

        outcome = prune_risk_aware_taylor_v1(_TinyModel(), 0.3, _context())
        reporting = outcome.details['reporting']
        self.assertEqual(reporting['alpha'], 0.5)
        self.assertEqual(reporting['beta'], 0.3)
        self.assertEqual(reporting['gamma'], 0.2)
        self.assertEqual(reporting['volatility_window'], 20)
        self.assertEqual(reporting['stress_percentile'], 80)
        self.assertEqual(reporting['lambda_stress'], 2.0)
        self.assertEqual(reporting['lambda_downside'], 1.5)
        self.assertEqual(reporting['calibration_batches'], 3)
        self.assertEqual(reporting['score_type'], 'risk_aware_abs_weight_times_gradient')
        self.assertEqual(reporting['score_normalization'], 'rank')
        # 3 batches x 16 samples = 48 targets; downside is non-trivial, stress
        # covers ~20% of the post-warmup rolling-volatility positions.
        self.assertGreater(reporting['downside_fraction'], 0.0)
        self.assertLess(reporting['downside_fraction'], 1.0)
        self.assertGreaterEqual(reporting['stress_fraction'], 0.0)
        self.assertLess(reporting['stress_fraction'], 1.0)

    def test_scores_are_deterministic(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import prune_risk_aware_taylor_v1

        first = prune_risk_aware_taylor_v1(_TinyModel(), 0.3, _context())
        second = prune_risk_aware_taylor_v1(_TinyModel(), 0.3, _context())
        self.assertEqual(first.budget.as_dict(), second.budget.as_dict())
        self.assertEqual(first.details['reporting'], second.details['reporting'])
        self.assertTrue(torch.equal(first.model.hidden.weight, second.model.hidden.weight))

    def test_stress_mask_warmup_and_percentile(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import _stress_mask

        generator = torch.Generator().manual_seed(3)
        calm = torch.randn(50, generator=generator) * 0.01
        wild = torch.randn(50, generator=generator) * 1.0
        series = torch.cat([calm, wild])
        mask, threshold = _stress_mask(series, window=20, percentile=80)
        self.assertEqual(mask.numel(), 100)
        self.assertTrue(torch.all(mask[:19] == 0))  # warm-up positions never stress
        self.assertTrue(float(threshold) > 0)
        # Stress must concentrate in the high-volatility second half.
        self.assertGreater(float(mask[50:].sum()), float(mask[:50].sum()))

    def test_rank_normalize_handles_ties(self) -> None:
        from riskaware_pruning.pruning.ablations.risk_aware_taylor_v1 import _rank_normalize

        scores = {('m', 0): 1.0, ('m', 1): 1.0, ('m', 2): 5.0, ('m', 3): 0.5}
        ranks = _rank_normalize(scores)
        self.assertEqual(ranks[('m', 3)], 0.0)
        self.assertEqual(ranks[('m', 2)], 1.0)
        self.assertEqual(ranks[('m', 0)], ranks[('m', 1)])
        self.assertTrue(0.0 < ranks[('m', 0)] < 1.0)

    def test_baseline_taylor_scores_unchanged_by_refactor(self) -> None:
        """The shared scorer with defaults must reproduce baseline Taylor."""
        from riskaware_pruning.pruning.groups import discover_prunable_groups
        from riskaware_pruning.pruning.methods import _taylor_scores, taylor_group_scores

        model = _TinyModel()
        groups = discover_prunable_groups(model, min_groups_per_module=2)
        self.assertEqual(
            _taylor_scores(model, groups, _context()),
            taylor_group_scores(model, groups, _context()),
        )


if __name__ == '__main__':
    unittest.main()
