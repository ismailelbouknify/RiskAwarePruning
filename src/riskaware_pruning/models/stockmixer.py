"""Single-series adapted StockMixer-style model for financial return forecasting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from riskaware_pruning.models.sequence_adapter import SequenceForecastAdapter


class _TemporalMixer(nn.Module):
    def __init__(self, lookback: int, hidden_dim: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(lookback, temporal_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(temporal_hidden_dim, lookback),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        mixed = self.norm(x).transpose(1, 2)
        mixed = self.net(mixed).transpose(1, 2)
        return residual + mixed


class _FeatureMixer(nn.Module):
    def __init__(self, hidden_dim: int, mixer_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mixer_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mixer_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class _StockMixerBlock(nn.Module):
    def __init__(self, lookback: int, hidden_dim: int, temporal_hidden_dim: int, mixer_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.temporal_mixer = _TemporalMixer(lookback, hidden_dim, temporal_hidden_dim, dropout)
        self.feature_mixer = _FeatureMixer(hidden_dim, mixer_hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_mixer(x)
        x = self.feature_mixer(x)
        return x


class StockMixerAdapter(SequenceForecastAdapter):
    """StockMixer-single-series-adapted local baseline.

    The original StockMixer family is designed for cross-stock panel data. This
    repository currently trains on single-series SP500 and BTCUSD datasets, so
    this adapter keeps temporal and feature mixing while omitting cross-stock
    mixing instead of fabricating a panel dimension.
    """

    model_name = 'stockmixer'
    adaptation_note = 'StockMixer-single-series-adapted'

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.hidden_dim = int(config.get('hidden_dim', 64))
        self.temporal_hidden_dim = int(config.get('temporal_hidden_dim', 128))
        self.mixer_hidden_dim = int(config.get('mixer_hidden_dim', 128))
        self.head_hidden_dim = int(config.get('head_hidden_dim', self.mixer_hidden_dim))
        self.num_blocks = int(config.get('num_blocks', 3))
        self.dropout = float(config.get('dropout', 0.1))
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.blocks = nn.ModuleList(
            _StockMixerBlock(
                lookback=self.lookback,
                hidden_dim=self.hidden_dim,
                temporal_hidden_dim=self.temporal_hidden_dim,
                mixer_hidden_dim=self.mixer_hidden_dim,
                dropout=self.dropout,
            )
            for _ in range(self.num_blocks)
        )
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.lookback * self.hidden_dim, self.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.head_hidden_dim, self.prediction_length * self.output_dim),
        )

    def forward(self, batch: dict[str, Any] | Any) -> Any:
        x = self._as_sequence_input(batch)
        hidden = self.input_projection(x)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.output_norm(hidden)
        sequence = self.head(hidden).reshape(x.shape[0], self.prediction_length, self.output_dim)
        return self.finalize_output(sequence)

    def get_wrapper_diagnostics(self) -> dict[str, Any]:
        diagnostics = super().get_wrapper_diagnostics()
        diagnostics.update(
            {
                'backbone': 'StockMixer-single-series-adapted',
                'hidden_dim': self.hidden_dim,
                'temporal_hidden_dim': self.temporal_hidden_dim,
                'mixer_hidden_dim': self.mixer_hidden_dim,
                'head_hidden_dim': self.head_hidden_dim,
                'num_blocks': self.num_blocks,
                'dropout': self.dropout,
                'cross_stock_mixing_enabled': False,
                'pruning_support': 'conservative linear output groups only',
            }
        )
        return diagnostics
