"""Tests for physical realization of masking selections (src/riskaware_pruning/pruning/physical.py)."""

from __future__ import annotations

import copy
import random
import unittest

import torch
from torch import nn

from riskaware_pruning.pruning.groups import apply_group_masks, discover_prunable_groups, select_groups_parameter_matched
from riskaware_pruning.pruning.physical import (
    PhysicalRealizationUnsupportedError,
    max_output_difference,
    realize_physical,
    selected_groups_from_mask,
)


class _ResidualMLP(nn.Module):
    """Linear/Conv producers feeding a residual add, a LayerNorm and a shared block."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Conv1d(3, 8, kernel_size=3, padding=1)
        self.up = nn.Linear(8, 16)
        self.down = nn.Linear(16, 8)
        self.norm = nn.LayerNorm(8)
        self.shared = nn.Linear(8, 8)
        self.alias = self.shared  # same module under two names
        self.head = nn.Linear(8, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.embed(batch['x'].transpose(1, 2)).transpose(1, 2)
        h = self.norm(h + self.down(torch.nn.functional.gelu(self.up(h))))
        h = self.alias(self.shared(h))
        return self.head(h[:, -1])


class _TinyLSTM(nn.Module):
    def __init__(self, pass_state: bool = False) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.first = nn.LSTM(3, 6, num_layers=2, batch_first=True)
        self.second = nn.LSTM(6, 6, batch_first=True)
        self.head = nn.Linear(6, 1)
        self.pass_state = pass_state

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        out, (h, c) = self.first(batch['x'])
        state = (h[-1:].contiguous(), c[-1:].contiguous()) if self.pass_state else None
        out, _ = self.second(out, state)
        return self.head(out[:, -1])


def _batches() -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(1)
    return [{'x': torch.randn(4, 5, 3, generator=generator)} for _ in range(2)]


def _mask(model: nn.Module, rate: float = 0.4, seed: int = 0):
    groups = discover_prunable_groups(model, min_groups_per_module=2)
    rng = random.Random(seed)
    scores = {(g.module_name, g.group_index): rng.random() for g in groups}
    selected, _ = select_groups_parameter_matched(groups, scores, rate)
    masked = copy.deepcopy(model)
    apply_group_masks(masked, selected)
    return groups, selected, masked


class PhysicalRealizationTest(unittest.TestCase):
    def test_linear_conv_realization_is_exact_and_removes_selected_parameters(self) -> None:
        dense = _ResidualMLP().eval()
        groups, selected, masked = _mask(dense)
        physical = realize_physical(masked, groups, selected)
        self.assertLessEqual(max_output_difference(masked, physical, _batches(), seed=0), 1e-6)
        removed = sum(p.numel() for p in dense.parameters()) - sum(p.numel() for p in physical.parameters())
        self.assertEqual(removed, sum(g.parameter_count for g in selected))

    def test_shared_module_is_replaced_under_every_name(self) -> None:
        dense = _ResidualMLP().eval()
        groups, selected, masked = _mask(dense, rate=0.6)
        self.assertIn('shared', {g.module_name for g in selected})
        physical = realize_physical(masked, groups, selected)
        self.assertIs(physical.shared, physical.alias)
        self.assertLessEqual(max_output_difference(masked, physical, _batches(), seed=0), 1e-6)

    def test_selection_is_recovered_from_the_stored_mask(self) -> None:
        dense = _ResidualMLP().eval()
        groups, selected, masked = _mask(dense)
        recovered = selected_groups_from_mask(dense, masked, groups)
        self.assertEqual({(g.module_name, g.group_index) for g in recovered},
                         {(g.module_name, g.group_index) for g in selected})

    def test_lstm_unit_removal_is_exact_and_also_removes_coupled_columns(self) -> None:
        dense = _TinyLSTM().eval()
        groups, selected, masked = _mask(dense)
        self.assertTrue(any(g.module_type == 'LSTM' for g in selected))
        physical = realize_physical(masked, groups, selected)
        self.assertLessEqual(max_output_difference(masked, physical, _batches(), seed=0), 1e-6)
        removed = sum(p.numel() for p in dense.parameters()) - sum(p.numel() for p in physical.parameters())
        self.assertGreater(removed, sum(g.parameter_count for g in selected))

    def test_removed_lstm_unit_with_nonzero_initial_state_is_unsupported(self) -> None:
        dense = _TinyLSTM(pass_state=True).eval()
        groups = discover_prunable_groups(dense, min_groups_per_module=2)
        # Remove unit 0 of `second` only; `first` still hands it a non-zero state.
        selected = [g for g in groups if g.module_name == 'second' and g.group_index == 0]
        masked = copy.deepcopy(dense)
        apply_group_masks(masked, selected)
        physical = realize_physical(masked, groups, selected)
        with self.assertRaises(PhysicalRealizationUnsupportedError):
            max_output_difference(masked, physical, _batches(), seed=0)

    def test_lstm_layer_losing_every_unit_is_unsupported(self) -> None:
        dense = _TinyLSTM().eval()
        groups = discover_prunable_groups(dense, min_groups_per_module=2)
        selected = [g for g in groups if g.module_name == 'first' and g.group_index < 6]
        with self.assertRaises(PhysicalRealizationUnsupportedError):
            realize_physical(dense, groups, selected)


if __name__ == '__main__':
    unittest.main()
