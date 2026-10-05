"""Shared structured-group system for masking pruners.

Every masking method (Random, Magnitude, LAMP) operates on the exact same
group definitions and the exact same parameter-matched selection routine, so
their pruning budgets are directly comparable (`selection_budget =
parameter_matched`).

A group is one structured unit of a module:
- `nn.Linear`: one output row (weight row + bias element).
- `nn.Conv1d` / `nn.Conv2d`: one output channel (weight channel + bias element).
- `nn.LSTM` / `nn.GRU`: one hidden unit per layer/direction (its gate rows in
  `weight_ih_*` and `weight_hh_*` plus the matching bias elements).

Masking zeroes a group's parameters in place; it never changes tensor shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GroupSlice:
    """Row indices of one fully-qualified parameter belonging to a group."""

    parameter_name: str
    row_indices: tuple[int, ...]


@dataclass(frozen=True)
class PrunableGroup:
    """One structured prunable unit (neuron / channel / hidden unit)."""

    module_name: str
    module_type: str
    group_index: int
    parameter_count: int
    slices: tuple[GroupSlice, ...]


@dataclass(frozen=True)
class BudgetReport:
    """Fairness accounting shared by every pruning method."""

    total_prunable_parameters: int
    target_parameter_budget: int
    selected_parameter_budget: int
    achieved_parameter_sparsity: float
    achieved_group_sparsity: float
    budget_error: int
    budget_error_fraction: float
    selected_group_count: int
    total_group_count: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            'total_prunable_parameters': self.total_prunable_parameters,
            'target_parameter_budget': self.target_parameter_budget,
            'selected_parameter_budget': self.selected_parameter_budget,
            'achieved_parameter_sparsity': self.achieved_parameter_sparsity,
            'achieved_group_sparsity': self.achieved_group_sparsity,
            'budget_error': self.budget_error,
            'budget_error_fraction': self.budget_error_fraction,
            'selected_group_count': self.selected_group_count,
            'total_group_count': self.total_group_count,
        }


def _param_name(module_name: str, local_name: str) -> str:
    return f'{module_name}.{local_name}' if module_name else local_name


def _linear_groups(module_name: str, module: nn.Linear) -> list[PrunableGroup]:
    groups: list[PrunableGroup] = []
    in_features = module.in_features
    has_bias = module.bias is not None
    for row in range(module.out_features):
        slices = [GroupSlice(_param_name(module_name, 'weight'), (row,))]
        if has_bias:
            slices.append(GroupSlice(_param_name(module_name, 'bias'), (row,)))
        groups.append(
            PrunableGroup(
                module_name=module_name,
                module_type='Linear',
                group_index=row,
                parameter_count=in_features + (1 if has_bias else 0),
                slices=tuple(slices),
            )
        )
    return groups


def _conv_groups(module_name: str, module: nn.Conv1d | nn.Conv2d) -> list[PrunableGroup]:
    groups: list[PrunableGroup] = []
    per_channel = int(module.weight.shape[1:].numel())
    has_bias = module.bias is not None
    for channel in range(module.out_channels):
        slices = [GroupSlice(_param_name(module_name, 'weight'), (channel,))]
        if has_bias:
            slices.append(GroupSlice(_param_name(module_name, 'bias'), (channel,)))
        groups.append(
            PrunableGroup(
                module_name=module_name,
                module_type=type(module).__name__,
                group_index=channel,
                parameter_count=per_channel + (1 if has_bias else 0),
                slices=tuple(slices),
            )
        )
    return groups


def _recurrent_groups(module_name: str, module: nn.LSTM | nn.GRU) -> list[PrunableGroup]:
    """One group per hidden unit per layer/direction, spanning all gate rows."""
    gates = 4 if isinstance(module, nn.LSTM) else 3
    hidden = module.hidden_size
    groups: list[PrunableGroup] = []
    group_index = 0
    directions = 2 if module.bidirectional else 1
    for layer in range(module.num_layers):
        for direction in range(directions):
            suffix = f'l{layer}{"_reverse" if direction else ""}'
            weight_ih = getattr(module, f'weight_ih_{suffix}')
            weight_hh = getattr(module, f'weight_hh_{suffix}')
            has_bias = module.bias
            for unit in range(hidden):
                rows = tuple(gate * hidden + unit for gate in range(gates))
                slices = [
                    GroupSlice(_param_name(module_name, f'weight_ih_{suffix}'), rows),
                    GroupSlice(_param_name(module_name, f'weight_hh_{suffix}'), rows),
                ]
                count = gates * (weight_ih.shape[1] + weight_hh.shape[1])
                if has_bias:
                    slices.append(GroupSlice(_param_name(module_name, f'bias_ih_{suffix}'), rows))
                    slices.append(GroupSlice(_param_name(module_name, f'bias_hh_{suffix}'), rows))
                    count += 2 * gates
                groups.append(
                    PrunableGroup(
                        module_name=module_name,
                        module_type=type(module).__name__,
                        group_index=group_index,
                        parameter_count=count,
                        slices=tuple(slices),
                    )
                )
                group_index += 1
    return groups


def discover_prunable_groups(model: nn.Module, min_groups_per_module: int = 2) -> list[PrunableGroup]:
    """Enumerate structured groups over all supported modules.

    Modules with fewer than `min_groups_per_module` groups are excluded; with
    the default this protects single-output prediction heads, which cannot be
    pruned without destroying the model output.
    """
    groups: list[PrunableGroup] = []
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module_groups = _linear_groups(module_name, module)
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            module_groups = _conv_groups(module_name, module)
        elif isinstance(module, (nn.LSTM, nn.GRU)):
            module_groups = _recurrent_groups(module_name, module)
        else:
            continue
        if len(module_groups) >= min_groups_per_module:
            groups.extend(module_groups)
    return groups


def group_parameter_tensor(model: nn.Module, group: PrunableGroup) -> torch.Tensor:
    """Concatenate a group's parameter values into one flat tensor."""
    parameters = dict(model.named_parameters())
    parts = []
    for group_slice in group.slices:
        tensor = parameters[group_slice.parameter_name]
        parts.append(tensor[list(group_slice.row_indices)].detach().reshape(-1))
    return torch.cat(parts)


def select_groups_parameter_matched(
    groups: list[PrunableGroup],
    scores: dict[tuple[str, int], float],
    pruning_rate: float,
    keep_one_group_per_module: bool = True,
) -> tuple[list[PrunableGroup], BudgetReport]:
    """Select lowest-score groups under a shared parameter-matched budget.

    Groups are visited in ascending score order (deterministic tie-break on
    module name and group index) and greedily selected while their cumulative
    parameter count stays within `round(pruning_rate * total_prunable)`.
    Groups too large for the remaining budget are skipped so smaller groups
    can still fill it, which keeps `budget_error` small.
    """
    total_prunable = sum(group.parameter_count for group in groups)
    target_budget = int(round(pruning_rate * total_prunable))

    remaining_per_module: dict[str, int] = {}
    for group in groups:
        remaining_per_module[group.module_name] = remaining_per_module.get(group.module_name, 0) + 1

    ordered = sorted(groups, key=lambda g: (scores[(g.module_name, g.group_index)], g.module_name, g.group_index))
    selected: list[PrunableGroup] = []
    selected_budget = 0
    for group in ordered:
        if keep_one_group_per_module and remaining_per_module[group.module_name] <= 1:
            continue
        if selected_budget + group.parameter_count > target_budget:
            continue
        selected.append(group)
        selected_budget += group.parameter_count
        remaining_per_module[group.module_name] -= 1

    budget_error = target_budget - selected_budget
    report = BudgetReport(
        total_prunable_parameters=total_prunable,
        target_parameter_budget=target_budget,
        selected_parameter_budget=selected_budget,
        achieved_parameter_sparsity=selected_budget / total_prunable if total_prunable else math.nan,
        achieved_group_sparsity=len(selected) / len(groups) if groups else math.nan,
        budget_error=budget_error,
        budget_error_fraction=budget_error / target_budget if target_budget else math.nan,
        selected_group_count=len(selected),
        total_group_count=len(groups),
    )
    return selected, report


@torch.no_grad()
def apply_group_masks(model: nn.Module, selected: list[PrunableGroup]) -> int:
    """Zero the selected groups' parameters in place; returns zeroed count."""
    parameters = dict(model.named_parameters())
    zeroed = 0
    for group in selected:
        for group_slice in group.slices:
            tensor = parameters[group_slice.parameter_name]
            rows = list(group_slice.row_indices)
            zeroed += int(tensor[rows].numel())
            tensor[rows] = 0.0
    # nn.LSTM/GRU keep flattened copies of their weights for cuDNN; refresh them
    # so the zeroed values are what the fused kernels actually use.
    for module in model.modules():
        if isinstance(module, nn.RNNBase):
            module.flatten_parameters()
    return zeroed
