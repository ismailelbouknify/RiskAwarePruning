"""Physical realization of an existing structured-group mask.

Turns the groups a masking pruner already selected into physically smaller
layers without re-scoring or re-selecting anything, so a masked model and its
physical counterpart differ only in how the same decision is stored:

- `nn.Linear` / `nn.Conv1d` / `nn.Conv2d`: the selected output rows are removed
  from the weight/bias tensors; a `ZeroFilledOutput` wrapper re-inserts them as
  exact zeros so every downstream shape (residual adds, norms, heads) is
  unchanged. This is exactly what the mask computes.
- `nn.LSTM`: rebuilt as one compact single-layer LSTM per layer. A removed unit
  is exactly zero only while its initial state is zero (a fully masked unit has
  i=f=o=sigmoid(0)=0.5 and g=0, so c_t = 0.5^t c_0); a non-zero initial state on
  a removed unit raises `PhysicalRealizationUnsupportedError`. Removing a unit
  also removes its columns in `weight_hh` and in the next layer's `weight_ih`,
  so the realized reduction exceeds the masked budget.

Consumer-side input columns fed by zero-filled channels are deliberately kept:
removing them is only exact on architecture-specific paths and is not needed to
realize the selected groups.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable

import torch
from torch import nn

from riskaware_pruning.pruning.groups import PrunableGroup

REALIZATION = 'compact_layers_with_exact_zero_fill'


class PhysicalRealizationUnsupportedError(RuntimeError):
    """The selected groups cannot be removed exactly from this model."""


class ZeroFilledOutput(nn.Module):
    """Compact Linear/Conv computing only kept output channels, zero-filling the rest."""

    def __init__(self, compact: nn.Module, kept: torch.Tensor, full_size: int) -> None:
        super().__init__()
        self.compact = compact
        self.full_size = full_size
        self.register_buffer('kept', kept)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.compact(x)
        if isinstance(self.compact, nn.Linear):
            dim = y.ndim - 1
        else:  # batched conv output is [B, C, ...]; unbatched is [C, ...]
            dim = 1 if y.ndim == self.compact.weight.ndim else 0
        shape = list(y.shape)
        shape[dim] = self.full_size
        return y.new_zeros(shape).index_copy(dim, self.kept, y)


class CompactLSTM(nn.Module):
    """Unidirectional batch-first `nn.LSTM` split into per-layer compact LSTMs.

    Returns `(output, (h_n, c_n))` at the original hidden size, with removed
    units zero-filled, so it is a drop-in replacement for the dense module.
    """

    def __init__(self, lstm: nn.LSTM, kept_per_layer: list[torch.Tensor]) -> None:
        super().__init__()
        if not lstm.batch_first or lstm.bidirectional or lstm.proj_size:
            raise PhysicalRealizationUnsupportedError(
                'only unidirectional, batch_first LSTMs without projections are supported'
            )
        if any(len(kept) == 0 for kept in kept_per_layer):
            raise PhysicalRealizationUnsupportedError('an LSTM layer would lose every hidden unit')
        self.hidden_size = lstm.hidden_size
        self.dropout = float(lstm.dropout)
        self.layers = nn.ModuleList()
        previous: torch.Tensor | None = None
        for layer, kept in enumerate(kept_per_layer):
            rows = torch.cat([gate * lstm.hidden_size + kept for gate in range(4)])
            weight_ih = getattr(lstm, f'weight_ih_l{layer}').detach()[rows]
            if previous is not None:
                weight_ih = weight_ih[:, previous]
            sub = nn.LSTM(weight_ih.shape[1], len(kept), batch_first=True, bias=lstm.bias)
            with torch.no_grad():
                sub.weight_ih_l0.copy_(weight_ih)
                sub.weight_hh_l0.copy_(getattr(lstm, f'weight_hh_l{layer}').detach()[rows][:, kept])
                if lstm.bias:
                    sub.bias_ih_l0.copy_(getattr(lstm, f'bias_ih_l{layer}').detach()[rows])
                    sub.bias_hh_l0.copy_(getattr(lstm, f'bias_hh_l{layer}').detach()[rows])
            sub.register_buffer('kept', kept)
            self.layers.append(sub)
            previous = kept

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        hs: list[torch.Tensor] = []
        cs: list[torch.Tensor] = []
        for index, sub in enumerate(self.layers):
            initial = None
            if state is not None:
                removed = torch.ones(self.hidden_size, dtype=torch.bool, device=x.device)
                removed[sub.kept] = False
                h0, c0 = state[0][index], state[1][index]
                if bool((h0[..., removed] != 0).any() or (c0[..., removed] != 0).any()):
                    raise PhysicalRealizationUnsupportedError(
                        'a removed LSTM unit receives a non-zero initial state (c_t = 0.5^t c_0 != 0), '
                        'so the masked unit is not identically zero'
                    )
                initial = (h0[None, :, sub.kept].contiguous(), c0[None, :, sub.kept].contiguous())
            x, (h, c) = sub(x, initial)
            if self.training and self.dropout and index < len(self.layers) - 1:
                x = nn.functional.dropout(x, self.dropout)
            hs.append(h.new_zeros(*h.shape[:2], self.hidden_size).index_copy(2, sub.kept, h))
            cs.append(c.new_zeros(*c.shape[:2], self.hidden_size).index_copy(2, sub.kept, c))
        output = x.new_zeros(*x.shape[:2], self.hidden_size).index_copy(2, self.layers[-1].kept, x)
        return output, (torch.cat(hs), torch.cat(cs))


def _compact_rows(module: nn.Linear | nn.Conv1d | nn.Conv2d, kept: torch.Tensor) -> ZeroFilledOutput:
    if isinstance(module, (nn.Conv1d, nn.Conv2d)) and module.groups != 1:
        raise PhysicalRealizationUnsupportedError(f'grouped convolution (groups={module.groups})')
    compact = copy.deepcopy(module)
    compact.weight = nn.Parameter(module.weight.detach()[kept].clone())
    if module.bias is not None:
        compact.bias = nn.Parameter(module.bias.detach()[kept].clone())
    if isinstance(module, nn.Linear):
        full_size = module.out_features
        compact.out_features = len(kept)
    else:
        full_size = module.out_channels
        compact.out_channels = len(kept)
    return ZeroFilledOutput(compact, kept, full_size)


def _replace_module(model: nn.Module, target: nn.Module, replacement: nn.Module) -> None:
    """Replace every reference to `target`, including shared/aliased submodules."""
    for _, parent in model.named_modules(remove_duplicate=False):
        for attr, child in list(parent._modules.items()):
            if child is target:
                parent._modules[attr] = replacement


def realize_physical(
    model: nn.Module,
    groups: list[PrunableGroup],
    selected: list[PrunableGroup],
) -> nn.Module:
    """Return a physically pruned copy of `model` with exactly `selected` removed."""
    physical = copy.deepcopy(model)
    modules = dict(physical.named_modules())
    all_indices: dict[str, list[int]] = {}
    for group in groups:
        all_indices.setdefault(group.module_name, []).append(group.group_index)
    removed: dict[str, set[int]] = {}
    for group in selected:
        removed.setdefault(group.module_name, set()).add(group.group_index)

    for name, indices in removed.items():
        module = modules[name]
        if isinstance(module, nn.LSTM):
            hidden = module.hidden_size
            kept = [
                torch.tensor([u for u in range(hidden) if layer * hidden + u not in indices], dtype=torch.long)
                for layer in range(module.num_layers)
            ]
            _replace_module(physical, module, CompactLSTM(module, kept))
        elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            kept = torch.tensor([i for i in all_indices[name] if i not in indices], dtype=torch.long)
            _replace_module(physical, module, _compact_rows(module, kept))
        else:
            raise PhysicalRealizationUnsupportedError(f'{type(module).__name__} groups ({name}) are not supported')
    # Index buffers and compact layers are built on CPU; follow the source model's device.
    return physical.to(next(model.parameters()).device).eval()


def selected_groups_from_mask(
    dense: nn.Module, masked: nn.Module, groups: list[PrunableGroup]
) -> list[PrunableGroup]:
    """Groups fully zero in `masked` but not in `dense` (the stored selection)."""
    masked_params = dict(masked.named_parameters())
    dense_params = dict(dense.named_parameters())

    def is_zero(params: dict[str, torch.Tensor], group: PrunableGroup) -> bool:
        return all(bool((params[s.parameter_name][list(s.row_indices)] == 0).all()) for s in group.slices)

    return [g for g in groups if is_zero(masked_params, g) and not is_zero(dense_params, g)]


@torch.no_grad()
def seeded_forward(model: nn.Module, batch: dict[str, Any], seed: int) -> torch.Tensor:
    """Forward pass under a fixed RNG state (Informer's ProbAttention samples keys)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return model(batch)


def max_output_difference(
    reference: nn.Module,
    candidate: nn.Module,
    batches: Iterable[dict[str, Any]],
    seed: int,
) -> float:
    """max |y_reference - y_candidate| over `batches`; NaN if any output is non-finite."""
    reference.eval()
    candidate.eval()
    worst = 0.0
    for batch in batches:
        y_ref = seeded_forward(reference, batch, seed)
        y_cand = seeded_forward(candidate, batch, seed)
        if y_ref.shape != y_cand.shape:
            return math.inf
        if not bool(torch.isfinite(y_ref).all() and torch.isfinite(y_cand).all()):
            return math.nan
        worst = max(worst, float((y_ref - y_cand).abs().max()))
    return worst
