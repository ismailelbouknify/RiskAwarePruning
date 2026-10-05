"""Study-wide catalog: the model/dataset grid and the shared result-row schema.

These definitions were shared by the dense trainer (`scripts/train_dense.py`),
the pruning runners (`scripts/run_pruning.py`, `scripts/prune.py`) and the
experiment orchestrators, so they live in the package instead of in a script.
"""

from __future__ import annotations

import math
from typing import Any

#: (display name, model key) for every architecture in the study.
MODELS: list[tuple[str, str]] = [
    ('TimeMixer', 'timemixer'),
    ('TimesNet', 'timesnet'),
    ('Informer', 'informer'),
    ('MultiPatchFormer', 'multipatchformer'),
    ('TFT', 'tft'),
    ('StockMixer', 'stockmixer'),
    ('LSTM', 'lstm'),
]

#: (display name, dataset key) for every dataset in the study.
DATASETS: list[tuple[str, str]] = [
    ('SP500', 'sp500'),
    ('BTCUSD', 'btc'),
]

#: Column schema of the legacy dense/pruned raw-result CSVs.
RESULT_FIELDNAMES: list[str] = [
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

CUDA_DETERMINISM_WARNING = (
    'CUDA pruning requires CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic dense consistency.'
)


def format_value(value: Any) -> str:
    """Format one CSV cell: booleans as true/false, non-finite/None as NaN, floats with 12 significant digits."""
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


def resolve_selection(requested: list[str], available: list[tuple[str, str]], kind: str) -> list[tuple[str, str]]:
    """Map case-insensitive display or key names onto (display, key) pairs, in request order."""
    by_alias = {}
    for display, key in available:
        by_alias[display.lower()] = (display, key)
        by_alias[key.lower()] = (display, key)
    selected: list[tuple[str, str]] = []
    for name in requested:
        alias = name.strip().lower()
        if alias not in by_alias:
            raise SystemExit(f'Unknown {kind} {name!r}. Available: {sorted({d for d, _ in available})}')
        if by_alias[alias] not in selected:
            selected.append(by_alias[alias])
    return selected
