"""Local LSTM baseline for 5-day cumulative return forecasting."""

from __future__ import annotations

from typing import Any

from torch import nn

from riskaware_pruning.models.sequence_adapter import SequenceForecastAdapter


class LSTMAdapter(SequenceForecastAdapter):
    """Classic neural sequence baseline with a multi-step return head."""

    model_name = 'lstm'

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.hidden_dim = int(config.get('hidden_dim', 64))
        self.num_layers = int(config.get('num_layers', 2))
        self.dropout = float(config.get('dropout', 0.1))
        recurrent_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.backbone = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.prediction_length * self.output_dim),
        )

    def forward(self, batch: dict[str, Any] | Any) -> Any:
        x = self._as_sequence_input(batch)
        _, (hidden_state, _) = self.backbone(x)
        final_hidden = hidden_state[-1]
        sequence = self.head(final_hidden).reshape(x.shape[0], self.prediction_length, self.output_dim)
        return self.finalize_output(sequence)

    def get_wrapper_diagnostics(self) -> dict[str, Any]:
        diagnostics = super().get_wrapper_diagnostics()
        diagnostics.update(
            {
                'backbone': 'nn.LSTM',
                'hidden_dim': self.hidden_dim,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
                'pruning_support': 'limited_to_conservative_linear_output_groups; recurrent core remains dense',
            }
        )
        return diagnostics
