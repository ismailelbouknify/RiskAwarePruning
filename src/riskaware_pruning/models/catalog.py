"""Shared model catalog for study-wide and TSLib-specific entrypoints."""

from __future__ import annotations

from typing import Final

TSLIB_MODEL_KEYS: Final[tuple[str, ...]] = (
    'timemixer',
    'timesnet',
    'informer',
    'multipatchformer',
    'tft',
)

LOCAL_MODEL_KEYS: Final[tuple[str, ...]] = (
    'stockmixer',
    'lstm',
)

STUDY_MODEL_KEYS: Final[tuple[str, ...]] = (*TSLIB_MODEL_KEYS, *LOCAL_MODEL_KEYS)

MODEL_DISPLAY_NAMES: Final[dict[str, str]] = {
    'timemixer': 'TimeMixer',
    'timesnet': 'TimesNet',
    'informer': 'Informer',
    'multipatchformer': 'MultiPatchFormer',
    'tft': 'TFT',
    'stockmixer': 'StockMixer',
    'lstm': 'LSTM',
}


def available_study_models() -> list[str]:
    """Return the full dense/pruning study model list."""
    return list(STUDY_MODEL_KEYS)


def available_tslib_models() -> list[str]:
    """Return the models that use the direct TSLib path."""
    return list(TSLIB_MODEL_KEYS)


def is_tslib_model(model_name: str) -> bool:
    """Return whether a model uses the direct TSLib training/eval workflow."""
    return str(model_name).lower() in TSLIB_MODEL_KEYS


def model_display_name(model_name: str) -> str:
    """Return the paper-facing display name for a model key."""
    key = str(model_name).lower()
    return MODEL_DISPLAY_NAMES.get(key, model_name)
