"""Tests for the first-order Taylor masking pruner."""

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


class TaylorPruningTest(unittest.TestCase):
    def test_registered_as_masking_method(self) -> None:
        from riskaware_pruning.pruning.registry import CALIBRATION_METHODS, MASKING_METHODS, canonical_method_name

        self.assertEqual(canonical_method_name('taylor'), 'Taylor')
        self.assertIn('Taylor', MASKING_METHODS)
        self.assertIn('Taylor', CALIBRATION_METHODS)

    def test_requires_calibration_batches(self) -> None:
        from riskaware_pruning.pruning.methods import prune_taylor

        with self.assertRaisesRegex(ValueError, 'calibration batches'):
            prune_taylor(_TinyModel(), 0.2, _context(calibration_batches=None))

    def test_prunes_zero_gradient_groups_first(self) -> None:
        from riskaware_pruning.pruning.methods import prune_taylor

        model = _TinyModel()
        # Rows 1 and 4 of the hidden layer are dead (zero weight and bias):
        # their activations and weight*grad products are exactly zero, so
        # Taylor must select them before any live group.
        with torch.no_grad():
            for row in (1, 4):
                model.hidden.weight[row] = 0.0
                model.hidden.bias[row] = 0.0

        from riskaware_pruning.pruning.groups import discover_prunable_groups
        from riskaware_pruning.pruning.methods import _taylor_scores

        groups = discover_prunable_groups(model, min_groups_per_module=2)
        scores = _taylor_scores(model, groups, _context())
        hidden_scores = {index: scores[('hidden', index)] for index in range(6)}
        self.assertEqual(hidden_scores[1], 0.0)
        self.assertEqual(hidden_scores[4], 0.0)
        self.assertTrue(all(hidden_scores[index] > 0 for index in (0, 2, 3, 5)))

        outcome = prune_taylor(model, 0.3, _context())
        self.assertEqual(outcome.method, 'Taylor')
        self.assertEqual(outcome.mode, 'masking')
        self.assertFalse(outcome.structural_pruning_applied)
        self.assertEqual(outcome.parameters_before, outcome.parameters_after)
        self.assertEqual(outcome.details['selection_budget'], 'parameter_matched')
        self.assertIn('hidden', outcome.details['selected_modules'])
        self.assertGreater(outcome.budget.selected_group_count, 0)
        self.assertGreater(outcome.budget.achieved_parameter_sparsity, 0.0)
        # Gradients must be cleared after scoring so the saved checkpoint is clean.
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_scores_are_deterministic(self) -> None:
        from riskaware_pruning.pruning.groups import discover_prunable_groups
        from riskaware_pruning.pruning.methods import _taylor_scores

        model = _TinyModel()
        groups = discover_prunable_groups(model, min_groups_per_module=2)
        first = _taylor_scores(model, groups, _context())
        second = _taylor_scores(model, groups, _context())
        self.assertEqual(first, second)
        # Dead groups score exactly zero; at least one live group does not.
        self.assertTrue(any(score > 0 for score in first.values()))


if __name__ == '__main__':
    unittest.main()
