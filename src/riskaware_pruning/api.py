"""High-level, model-agnostic entry point for one-shot structured pruning.

`prune_model` applies any registered pruning method to any `nn.Module` that
follows the batch contract used throughout this package:

- the model is called as `model(batch)` with a dict batch holding at least
  `batch['x']` (and `batch['y']` for gradient-based methods);
- the loss target is `model.loss_target(batch)` when the model defines it,
  otherwise `batch['y']`;
- prediction and target have the same shape, with the batch on dimension 0.

The experiment pipeline (`riskaware_pruning.pruning.pipeline`) builds the same
`PruningContext` from a saved dense checkpoint and validation-split
calibration batches; this function is the same call without the
checkpoint/evaluation machinery around it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome
from riskaware_pruning.pruning.registry import (
    CALIBRATION_METHODS,
    canonical_method_name,
    get_pruning_method,
)


def prune_model(
    model: nn.Module,
    method: str,
    pruning_rate: float,
    *,
    calibration_batches: list[dict[str, Any]] | None = None,
    method_config: dict[str, Any] | None = None,
    seed: int = 42,
    device: str | torch.device = 'cpu',
    dataset: str = 'custom',
    model_name: str | None = None,
) -> PruningOutcome:
    """Prune `model` in place with one registered method under the parameter-matched budget.

    Args:
        model: Dense model to prune. Its selected structured groups are zeroed in
            place (masking); tensor shapes do not change.
        method: Case-insensitive registered method name, e.g. `RiskAwareTaylor`,
            `Taylor`, `LAMP`, `Magnitude`, `Random`.
        pruning_rate: Target fraction of prunable parameters to remove, in (0, 1).
        calibration_batches: Batches used for gradient-based scores. Required for
            Taylor and every risk-aware method; use validation data, never test data.
        method_config: Optional overrides of the method's defaults (see
            `configs/pruning/*.yaml` for the keys each method reads).
        seed: Seed recorded in the context; Random pruning derives its scores from it.
        device: Device the calibration batches are moved to.
        dataset: Free-form dataset label used in log lines and Random's seed string.
        model_name: Free-form model label; defaults to the model's class name.

    Returns:
        The method's `PruningOutcome` (model, budget report, diagnostics).
    """
    if not 0.0 < float(pruning_rate) < 1.0:
        raise ValueError(f'pruning_rate must be in (0, 1); got {pruning_rate}.')
    canonical = canonical_method_name(method)
    if canonical in CALIBRATION_METHODS and not calibration_batches:
        raise ValueError(f'{canonical} is gradient-based and requires calibration_batches.')
    name = model_name or type(model).__name__
    context = PruningContext(
        dataset=dataset,
        model_display=name,
        model_key=name.lower(),
        seed=int(seed),
        device=torch.device(device),
        method_config=dict(method_config or {}),
        calibration_batches=list(calibration_batches) if calibration_batches else None,
    )
    return get_pruning_method(canonical)(model, float(pruning_rate), context)
