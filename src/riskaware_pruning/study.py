"""Study-wide catalog shared by the dense trainer, the pruning pipeline and the analysis scripts:
the model/dataset grid and the result-row schema (moved verbatim from `train_all_models.py`)."""

from __future__ import annotations

import math
from typing import Any

MODELS = [
    ('TimeMixer', 'timemixer'),
    ('TimesNet', 'timesnet'),
    ('Informer', 'informer'),
    ('MultiPatchFormer', 'multipatchformer'),
    ('TFT', 'tft'),
    ('StockMixer', 'stockmixer'),
    ('LSTM', 'lstm'),
]
DATASETS = [
    ('SP500', 'sp500'),
    ('BTCUSD', 'btc'),
]
RESULT_FIELDNAMES = [
    'dataset',
    'model',
    'method',
    'pruning_rate',
    'seed',
    'split',
    'epochs',
    'best_epoch',
    'best_val_mse',
    'metric_scale',
    'parameters',
    'sparsity',
    'latency_ms_per_batch',
    'latency_ms_per_example',
    'energy_kwh',
    'co2_kg',
    'mse',
    'mae',
    'directional_accuracy',
    'sortino_ratio',
    'max_drawdown',
]


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return 'NaN'
        if value.is_integer():
            return str(int(value))
        return format(value, '.12g')
    if value is None:
        return 'NaN'
    return str(value)
