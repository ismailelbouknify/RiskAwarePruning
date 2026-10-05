"""Base model interface for local forecasting adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import torch
from torch import nn

ModelT = TypeVar('ModelT', bound='ForecastingModel')


class ForecastingModel(nn.Module):
    """Unified interface exposed by all local forecasting model adapters."""

    model_name: str = 'forecasting_model'

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = dict(config)

    @classmethod
    def build_model(cls: type[ModelT], config: dict[str, Any]) -> ModelT:
        """Build a model from a repository-local config dictionary."""
        return cls(config)

    @classmethod
    def load_from_checkpoint(
        cls: type[ModelT],
        checkpoint_path: str | Path,
        config: dict[str, Any] | None = None,
        map_location: str | torch.device = 'cpu',
    ) -> ModelT:
        """Load a model state from a dense checkpoint."""
        payload = torch.load(checkpoint_path, map_location=map_location)
        model_config = config or payload.get('model_config') or payload.get('config', {}).get('model', {})
        if not model_config:
            raise ValueError('A model config is required to load this checkpoint.')
        model = cls.build_model(model_config)
        model.load_state_dict(payload['model_state_dict'])
        return model
