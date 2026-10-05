"""Local model registry for forecasting adapters."""

from __future__ import annotations

from typing import Any

from riskaware_pruning.models.base import ForecastingModel
from riskaware_pruning.models.informer import InformerAdapter
from riskaware_pruning.models.lstm import LSTMAdapter
from riskaware_pruning.models.multipatchformer import MultiPatchFormerAdapter
from riskaware_pruning.models.stockmixer import StockMixerAdapter
from riskaware_pruning.models.tft import TFTAdapter
from riskaware_pruning.models.timemixer import TimeMixerAdapter
from riskaware_pruning.models.timesnet import TimesNetAdapter

MODEL_REGISTRY: dict[str, type[ForecastingModel]] = {
    'timemixer': TimeMixerAdapter,
    'timesnet': TimesNetAdapter,
    'informer': InformerAdapter,
    'multipatchformer': MultiPatchFormerAdapter,
    'tft': TFTAdapter,
    'stockmixer': StockMixerAdapter,
    'lstm': LSTMAdapter,
}


def available_models() -> list[str]:
    """Return registered local model names."""
    return sorted(MODEL_REGISTRY)


def get_model_class(name: str) -> type[ForecastingModel]:
    """Resolve a local model adapter class by name."""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise KeyError(f'Unknown model {name!r}. Available models: {available_models()}')
    return MODEL_REGISTRY[key]


def build_model(name: str, config: dict[str, Any]) -> ForecastingModel:
    """Build a model adapter from the registry."""
    return get_model_class(name).build_model(config)
