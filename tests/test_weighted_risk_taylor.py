"""Tests for the WeightedRiskTaylor baseline and for RiskAwareTaylor staying unchanged."""

from __future__ import annotations

import unittest

import torch
from torch import nn


class _ToyModel(nn.Module):
    """Batch-dict model with 28 prunable groups (16 + 12 hidden units)."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.a = nn.Linear(8, 16)
        self.b = nn.Linear(16, 12)
        self.head = nn.Linear(12, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(torch.relu(self.b(torch.relu(self.a(batch['x'])))))


def _batches() -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    batches = []
    for _ in range(4):
        x = torch.randn(32, 8, generator=generator)
        batches.append({'x': x, 'y': x[:, :3].sum(dim=1, keepdim=True) - 0.5 * x[:, 5:6]})
    return batches


def _context(**config: object):
    from riskaware_pruning.pruning.methods import PruningContext

    return PruningContext(
        dataset='SP500',
        model_display='Toy',
        model_key='toy',
        seed=42,
        device=torch.device('cpu'),
        method_config={'min_groups_per_module': 2, **config},
        calibration_batches=_batches(),
    )


def _masked_keys(model: nn.Module) -> list[tuple[str, int]]:
    from riskaware_pruning.pruning.groups import discover_prunable_groups, group_parameter_tensor

    return sorted(
        (group.module_name, group.group_index)
        for group in discover_prunable_groups(model)
        if bool((group_parameter_tensor(model, group) == 0).all())
    )


def _prune(method: str, rate: float = 0.3, **config: object) -> list[tuple[str, int]]:
    from riskaware_pruning.pruning.registry import get_pruning_method

    model = _ToyModel()
    get_pruning_method(method)(model, rate, _context(**config))
    return _masked_keys(model)


#: RiskAwareTaylor selections on the toy model, recorded before
#: WeightedRiskTaylor was added. Any change here means the final method changed.
RISK_AWARE_TAYLOR_GOLDEN = {
    0.5: [('a', 0), ('a', 3), ('a', 4), ('a', 5), ('a', 6), ('a', 7), ('a', 8), ('a', 9), ('a', 13), ('b', 4)],
    1.0: [('a', 0), ('a', 3), ('a', 4), ('a', 5), ('a', 7), ('a', 8), ('a', 11), ('b', 4), ('b', 8)],
    2.0: [('a', 2), ('a', 4), ('a', 5), ('a', 8), ('a', 10), ('a', 11), ('a', 14), ('b', 4), ('b', 9)],
}


class WeightedRiskTaylorTest(unittest.TestCase):
    def test_registered_as_ablation_masking_calibration_method(self) -> None:
        from riskaware_pruning.pruning.registry import (
            ABLATION_METHODS,
            CALIBRATION_METHODS,
            MAIN_METHODS,
            MASKING_METHODS,
            canonical_method_name,
            method_config_filename,
        )

        self.assertEqual(canonical_method_name('weightedrisktaylor'), 'WeightedRiskTaylor')
        self.assertIn('WeightedRiskTaylor', MASKING_METHODS)
        self.assertIn('WeightedRiskTaylor', CALIBRATION_METHODS)
        self.assertIn('WeightedRiskTaylor', ABLATION_METHODS)
        self.assertNotIn('WeightedRiskTaylor', MAIN_METHODS)
        # Same config file as RiskAwareTaylor -> identical risk signals and calibration.
        self.assertEqual(method_config_filename('WeightedRiskTaylor'), method_config_filename('RiskAwareTaylor'))

    def test_risk_aware_taylor_outputs_unchanged(self) -> None:
        for lambda_unique_risk, expected in RISK_AWARE_TAYLOR_GOLDEN.items():
            self.assertEqual(_prune('RiskAwareTaylor', lambda_unique_risk=lambda_unique_risk), expected)

    def test_components_match_risk_aware_taylor(self) -> None:
        """Rebuilding RiskAwareTaylor's final score from the shared component
        ranks reproduces its selection exactly, so both methods see the same
        S_pred and S_risk_raw."""
        from riskaware_pruning.pruning.groups import select_groups_parameter_matched
        from riskaware_pruning.pruning.methods import _discover
        from riskaware_pruning.pruning.risk_aware_taylor import _difference_unique_risk, _zero_floor_rank_normalize
        from riskaware_pruning.pruning.ablations.weighted_risk_taylor import DEFAULTS, risk_aware_component_ranks

        model = _ToyModel()
        context = _context()
        groups = _discover(model, context)
        components = risk_aware_component_ranks(model, groups, context, {**DEFAULTS})
        pred_rank, risk_raw = components['pred_rank'], components['risk_raw']
        unique_norm = _zero_floor_rank_normalize(_difference_unique_risk(pred_rank, risk_raw))
        for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
            scores = {key: max(pred_rank[key], lam * unique_norm[key]) for key in pred_rank}
            selected, _ = select_groups_parameter_matched(groups, scores, 0.3)
            rebuilt = sorted((group.module_name, group.group_index) for group in selected)
            self.assertEqual(rebuilt, _prune('RiskAwareTaylor', lambda_unique_risk=lam), f'lambda={lam}')

    def test_weighted_score_is_pred_plus_lambda_risk(self) -> None:
        from riskaware_pruning.pruning.groups import select_groups_parameter_matched
        from riskaware_pruning.pruning.methods import _discover
        from riskaware_pruning.pruning.ablations.weighted_risk_taylor import DEFAULTS, risk_aware_component_ranks

        model = _ToyModel()
        context = _context()
        groups = _discover(model, context)
        components = risk_aware_component_ranks(model, groups, context, {**DEFAULTS})
        for lam in (0.25, 1.0, 4.0):
            scores = {key: components['pred_rank'][key] + lam * components['risk_raw'][key] for key in components['pred_rank']}
            selected, _ = select_groups_parameter_matched(groups, scores, 0.3)
            expected = sorted((group.module_name, group.group_index) for group in selected)
            self.assertEqual(_prune('WeightedRiskTaylor', lambda_risk=lam), expected, f'lambda={lam}')

    def test_lambda_zero_reduces_both_formulations_to_predictive_rank(self) -> None:
        weighted = _prune('WeightedRiskTaylor', lambda_risk=0.0)
        risk_aware = _prune('RiskAwareTaylor', lambda_unique_risk=0.0)
        self.assertEqual(weighted, risk_aware)

    def test_parameter_matched_budget_and_clean_gradients(self) -> None:
        from riskaware_pruning.pruning.methods import MASKING_NOTE
        from riskaware_pruning.pruning.ablations.weighted_risk_taylor import prune_weighted_risk_taylor

        model = _ToyModel()
        outcome = prune_weighted_risk_taylor(model, 0.3, _context())
        self.assertEqual(outcome.method, 'WeightedRiskTaylor')
        self.assertEqual(outcome.note, MASKING_NOTE)
        self.assertEqual(outcome.details['selection_budget'], 'parameter_matched')
        self.assertEqual(outcome.details['risk_components'], ['downside', 'pnl_downside', 'stress'])
        self.assertEqual(outcome.details['reporting']['lambda_risk'], 1.0)
        self.assertLessEqual(outcome.budget.selected_parameter_budget, outcome.budget.target_parameter_budget)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_rejects_negative_lambda(self) -> None:
        from riskaware_pruning.pruning.ablations.weighted_risk_taylor import prune_weighted_risk_taylor

        with self.assertRaisesRegex(ValueError, 'lambda_risk'):
            prune_weighted_risk_taylor(_ToyModel(), 0.3, _context(lambda_risk=-1.0))


if __name__ == '__main__':
    unittest.main()
