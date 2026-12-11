"""Masking pruning methods: Random, Magnitude, LAMP, and Taylor.

All of them share the group system and parameter-matched budget selection from
`riskaware_pruning.pruning.groups`, so for a given model and pruning rate they prune the
same parameter budget and differ only in how groups are scored. Taylor is the
only one that needs data: its scores are gradient-based and are computed from
calibration batches provided via `PruningContext.calibration_batches`.
"""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch
from torch import nn

from riskaware_pruning.pruning.groups import (
    BudgetReport,
    PrunableGroup,
    apply_group_masks,
    discover_prunable_groups,
    group_parameter_tensor,
    select_groups_parameter_matched,
)
from riskaware_pruning.training.metrics import count_parameters

MASKING_NOTE = 'weights_masked_or_zeroed_without_physical_parameter_removal'


@dataclass
class PruningContext:
    """Per-experiment context shared with every pruning method."""

    dataset: str
    model_display: str
    model_key: str
    seed: int
    device: torch.device
    method_config: dict[str, Any] = field(default_factory=dict)
    example_batch: dict[str, Any] | None = None
    calibration_batches: list[dict[str, Any]] | None = None
    # Model-space -> raw-return target mapping (riskaware_pruning.evaluation.evaluate._target_inverse_transform);
    # only methods that select on financial metrics need it.
    target_inverse_transform: dict[str, Any] | None = None


@dataclass
class PruningOutcome:
    """Result of applying one pruning method to one dense model."""

    model: nn.Module
    method: str
    mode: str  # 'masking' or 'structural'
    structural_pruning_applied: bool
    parameters_before: int
    parameters_after: int
    budget: BudgetReport
    note: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def parameter_reduction(self) -> int:
        return self.parameters_before - self.parameters_after


def _group_key(group: PrunableGroup) -> tuple[str, int]:
    return (group.module_name, group.group_index)


@contextlib.contextmanager
def _rnn_backward_in_eval(model: nn.Module, device: torch.device) -> Iterator[None]:
    """Allow RNN gradients in eval mode on CUDA.

    cuDNN RNNs only support backward in training mode, which would re-enable
    dropout, so recurrent models are scored with PyTorch's native kernels.
    """
    if torch.device(device).type == 'cuda' and any(isinstance(m, nn.RNNBase) for m in model.modules()):
        with torch.backends.cudnn.flags(enabled=False):
            yield
    else:
        yield


def _random_scores(groups: list[PrunableGroup], context: PruningContext, pruning_rate: float) -> dict[tuple[str, int], float]:
    """Reproducible per-group random scores, distinct per experiment."""
    rng = random.Random(f'{context.seed}:{context.dataset}:{context.model_key}:random:{pruning_rate}')
    return {_group_key(group): rng.random() for group in groups}


def _magnitude_scores(model: nn.Module, groups: list[PrunableGroup]) -> dict[tuple[str, int], float]:
    """Group L2 magnitude: lowest-norm groups are pruned first."""
    return {
        _group_key(group): float(group_parameter_tensor(model, group).pow(2).sum().sqrt())
        for group in groups
    }


def _lamp_scores(model: nn.Module, groups: list[PrunableGroup]) -> dict[tuple[str, int], float]:
    """Layer-adaptive magnitude (LAMP) scores at group granularity.

    Within each module, groups are sorted by squared L2 norm ascending and
    scored as `||g_i||^2 / sum_{j >= i} ||g_j||^2` (Lee et al., 2021, adapted
    from single weights to structured groups). Scores are then compared
    globally, which is what makes the ranking layer-adaptive: each layer's
    surviving mass normalizes its own scores.
    """
    by_module: dict[str, list[PrunableGroup]] = {}
    for group in groups:
        by_module.setdefault(group.module_name, []).append(group)

    scores: dict[tuple[str, int], float] = {}
    for module_groups in by_module.values():
        squared = {
            _group_key(group): float(group_parameter_tensor(model, group).pow(2).sum())
            for group in module_groups
        }
        ordered = sorted(module_groups, key=lambda g: (squared[_group_key(g)], g.group_index))
        suffix_sum = sum(squared[_group_key(group)] for group in ordered)
        for group in ordered:
            key = _group_key(group)
            scores[key] = squared[key] / suffix_sum if suffix_sum > 0 else 0.0
            suffix_sum -= squared[key]
    return scores


def taylor_group_scores(
    model: nn.Module,
    groups: list[PrunableGroup],
    context: PruningContext,
    sample_weights: list[torch.Tensor] | None = None,
    transform: str = 'square',
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    allow_all_zero: bool = False,
) -> dict[tuple[str, int], float]:
    """Gradient x weight group scores accumulated over calibration batches.

    The scoring loss is plain MSE, or a weighted MSE when `sample_weights`
    provides one per-sample weight tensor per calibration batch (this is how
    RiskAwareTaylor injects stress/downside emphasis), or an arbitrary
    differentiable `loss_fn(prediction, target)` (this is how
    RiskAwareTaylorV2 injects its PnL-downside proxy). `transform` selects the
    per-parameter aggregation of the first-order term `weight * grad`:
    'square' (baseline Taylor, Molchanov et al., 2019) or 'abs'. Low score =
    removing the group barely changes the loss.
    """
    if not context.calibration_batches:
        raise ValueError(
            'Taylor-based pruning requires calibration batches; the pipeline must pass '
            'PruningContext.calibration_batches (see configs/pruning/taylor.yaml).'
        )
    if transform not in {'square', 'abs'}:
        raise ValueError(f"Unknown Taylor score transform {transform!r}; expected 'square' or 'abs'.")
    if sample_weights is not None and len(sample_weights) != len(context.calibration_batches):
        raise ValueError('sample_weights must provide one weight tensor per calibration batch.')
    if loss_fn is not None and sample_weights is not None:
        raise ValueError('loss_fn and sample_weights are mutually exclusive.')
    from riskaware_pruning.training.losses import mse_loss, weighted_mse_loss
    from riskaware_pruning.training.trainer import _target_from_batch, move_batch_to_device

    model.eval()  # keep dropout/norm layers deterministic; gradients still flow
    for parameter in model.parameters():
        parameter.grad = None
    for index, batch in enumerate(context.calibration_batches):
        batch = move_batch_to_device(dict(batch), context.device)
        with _rnn_backward_in_eval(model, context.device):
            prediction = model(batch)
            target = _target_from_batch(model, batch)
            if loss_fn is not None:
                loss = loss_fn(prediction, target)
            elif sample_weights is None:
                loss = mse_loss(prediction, target)
            else:
                loss = weighted_mse_loss(prediction, target, sample_weights[index].to(prediction.device))
            (loss / len(context.calibration_batches)).backward()

    parameters = dict(model.named_parameters())
    scores: dict[tuple[str, int], float] = {}
    for group in groups:
        total = 0.0
        for group_slice in group.slices:
            tensor = parameters[group_slice.parameter_name]
            if tensor.grad is None:
                continue
            rows = list(group_slice.row_indices)
            first_order = tensor.detach()[rows] * tensor.grad[rows]
            total += float(first_order.pow(2).sum() if transform == 'square' else first_order.abs().sum())
        scores[_group_key(group)] = total
    for parameter in model.parameters():
        parameter.grad = None
    if not allow_all_zero and all(score == 0.0 for score in scores.values()):
        raise ValueError('Taylor scores are all zero: calibration gradients did not reach any prunable group.')
    return scores


def _taylor_scores(
    model: nn.Module,
    groups: list[PrunableGroup],
    context: PruningContext,
) -> dict[tuple[str, int], float]:
    """First-order Taylor importance (Molchanov et al., 2019): MSE-loss
    gradients, `sum((weight * grad)^2)` per group."""
    return taylor_group_scores(model, groups, context)


def _prune_by_scores(
    model: nn.Module,
    pruning_rate: float,
    context: PruningContext,
    method: str,
    scores: dict[tuple[str, int], float],
    groups: list[PrunableGroup],
) -> PruningOutcome:
    keep_one = bool(context.method_config.get('keep_at_least_one_group_per_module', True))
    selected, budget = select_groups_parameter_matched(groups, scores, pruning_rate, keep_one_group_per_module=keep_one)
    parameters_before = count_parameters(model)
    zeroed = apply_group_masks(model, selected)
    return PruningOutcome(
        model=model,
        method=method,
        mode='masking',
        structural_pruning_applied=False,
        parameters_before=parameters_before,
        parameters_after=count_parameters(model),
        budget=budget,
        note=MASKING_NOTE,
        details={
            'selection_budget': 'parameter_matched',
            'zeroed_parameter_count': zeroed,
            'keep_at_least_one_group_per_module': keep_one,
            'calibration_batches': len(context.calibration_batches or []),
            'selected_modules': sorted({group.module_name for group in selected}),
        },
    )


def _discover(model: nn.Module, context: PruningContext) -> list[PrunableGroup]:
    min_groups = int(context.method_config.get('min_groups_per_module', 2))
    groups = discover_prunable_groups(model, min_groups_per_module=min_groups)
    if not groups:
        raise ValueError(f'No prunable structured groups found for model {context.model_display!r}.')
    return groups


def prune_random(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Randomly select structured groups under the parameter-matched budget."""
    groups = _discover(model, context)
    scores = _random_scores(groups, context, pruning_rate)
    return _prune_by_scores(model, pruning_rate, context, 'Random', scores, groups)


def prune_magnitude(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Prune lowest-L2-magnitude groups under the parameter-matched budget."""
    groups = _discover(model, context)
    scores = _magnitude_scores(model, groups)
    return _prune_by_scores(model, pruning_rate, context, 'Magnitude', scores, groups)


def prune_lamp(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Layer-adaptive magnitude pruning under the parameter-matched budget."""
    groups = _discover(model, context)
    scores = _lamp_scores(model, groups)
    return _prune_by_scores(model, pruning_rate, context, 'LAMP', scores, groups)


def prune_taylor(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """First-order Taylor (gradient x weight) pruning under the parameter-matched budget."""
    groups = _discover(model, context)
    scores = _taylor_scores(model, groups, context)
    return _prune_by_scores(model, pruning_rate, context, 'Taylor', scores, groups)
