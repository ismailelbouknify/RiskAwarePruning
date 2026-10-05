"""Shared helpers for local sequence models that forecast aggregated returns."""

from __future__ import annotations

from typing import Any

import torch

from riskaware_pruning.models.base import ForecastingModel


class SequenceForecastAdapter(ForecastingModel):
    """Base class for local models that predict multi-step returns then aggregate them."""

    adaptation_note: str | None = None

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.input_dim = int(config['input_dim'])
        self.lookback = int(config.get('lookback', 60))
        self.prediction_length = int(config.get('prediction_length', config.get('pred_len', 1)))
        self.output_dim = int(config.get('output_dim', 1))
        self.features_mode = str(config.get('features', config.get('tslib', {}).get('features', 'MS'))).upper()
        target_feature_index = config.get('target_feature_index')
        if target_feature_index is None:
            target_feature_index = self.input_dim - 1 if self.features_mode == 'MS' else 0
        self.target_feature_index = int(target_feature_index)
        aggregate_output = config.get('aggregate_output', 'sum')
        normalized = str(aggregate_output).strip().lower() if aggregate_output is not None else ''
        if normalized in {'', 'none', 'null', 'false'}:
            self.aggregate_output: str | None = None
        elif normalized == 'sum':
            self.aggregate_output = 'sum'
        else:
            raise ValueError(f'Unsupported aggregate_output={aggregate_output!r}; supported: sum')
        aggregate_steps = int(config.get('aggregate_steps', self.prediction_length))
        if aggregate_steps < 1 or aggregate_steps > self.prediction_length:
            raise ValueError(f'aggregate_steps must be in [1, {self.prediction_length}], got {aggregate_steps}')
        self.aggregate_steps = aggregate_steps

    def _as_sequence_input(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        if isinstance(batch, dict):
            tensor = batch['x']
        else:
            tensor = batch
        if not torch.is_tensor(tensor):
            tensor = torch.as_tensor(tensor)
        if tensor.ndim != 3:
            raise ValueError(f'Expected sequence input with shape [batch, lookback, features], got {tuple(tensor.shape)}')
        return tensor.float()

    def _aggregate_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3:
            raise ValueError(f'Expected prediction sequence with shape [batch, pred_len, output_dim], got {tuple(sequence.shape)}')
        if self.aggregate_output == 'sum':
            return sequence[:, :self.aggregate_steps, :].sum(dim=1)
        if sequence.shape[1] == 1:
            return sequence[:, -1, :]
        return sequence

    def finalize_output(self, sequence: torch.Tensor) -> torch.Tensor:
        """Map per-step predictions to the repository output convention."""
        return self._aggregate_sequence(sequence)

    def loss_target(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Extract the aggregated target from the TSLib-compatible decoder tensor."""
        y = batch['y']
        if not torch.is_tensor(y):
            y = torch.as_tensor(y)
        if y.ndim == 2:
            return y.float()
        if y.ndim != 3:
            raise ValueError(f'Expected target tensor with shape [batch, steps, features], got {tuple(y.shape)}')
        if y.shape[-1] <= self.target_feature_index:
            raise ValueError(
                f'Target feature index {self.target_feature_index} is out of range for y with shape {tuple(y.shape)}'
            )
        target_steps = y[:, -self.prediction_length:, self.target_feature_index:self.target_feature_index + 1].float()
        return self._aggregate_sequence(target_steps)

    def get_wrapper_diagnostics(self) -> dict[str, Any]:
        """Return resolved output-target aggregation details for metadata."""
        return {
            'wrapper_family': 'local_sequence_model',
            'resolved_input_dim': self.input_dim,
            'resolved_output_dim': self.output_dim,
            'resolved_lookback': self.lookback,
            'resolved_prediction_length': self.prediction_length,
            'target_feature_index': self.target_feature_index,
            'aggregate_output': self.aggregate_output,
            'aggregate_steps': self.aggregate_steps,
            'adaptation_note': self.adaptation_note,
        }
