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
#: Tag stored with every new pruning result. Archived results (Taylor on 8 batches, pruning on
#: CPU) carry no tag, so resume and reuse logic never mistakes them for current ones.
EXPERIMENT_PROTOCOL = 'calibration32_v2'


def is_current_protocol(record: Any, pruning_device: str | None = None) -> bool:
    """True if a stored result was produced under the current protocol (and pruning device, if given)."""
    if not record or record.get('experiment_protocol') != EXPERIMENT_PROTOCOL:
        return False
    return pruning_device is None or record.get('pruning_device') == pruning_device


def warn_if_archived(frame: Any, source: Any) -> None:
    """Warn when a pruning-result table contains rows from the archived protocol."""
    pruned = frame[frame['method'] != 'Dense']
    tags = pruned['experiment_protocol'] if 'experiment_protocol' in pruned else None
    stale = len(pruned) if tags is None else int((tags != EXPERIMENT_PROTOCOL).sum())
    if stale:
        print(f'WARNING: {source}: {stale}/{len(pruned)} pruning rows predate the current protocol '
              f'({EXPERIMENT_PROTOCOL}); see "Archived results" in REPRODUCIBILITY.md.')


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
