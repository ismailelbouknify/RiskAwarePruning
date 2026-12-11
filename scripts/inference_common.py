"""Shared inputs of the inference scripts: processed data, regimes and aligned predictions.

Predictions are read from `{root}/{dataset}/{model}/{method}/seed_{seed}.npz`
(written by `collect_predictions.py`) or from the archived per-run CSV
files of the same layout (columns `origin_date`, `predicted_cum_return`).
Realized returns, trailing volatility and both validation thresholds are always
taken from the processed data file. Nothing is trained or pruned here, and a
missing prediction set is an error, never a silent gap.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / 'src'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from riskaware_pruning.data.catalog import DATASET_CATALOG  # noqa: E402
from riskaware_pruning.evaluation.regimes import (  # noqa: E402
    DOWNSIDE_THRESHOLD_KEY,
    TARGET_COLUMN,
    VOL_COLUMN,
    VOL_THRESHOLD_KEY,
    common_origins,
    regime_masks,
    validation_thresholds,
)
from riskaware_pruning.study import DATASETS as _DATASETS, MODELS as _MODELS  # noqa: E402

DATASET_KEYS = dict(_DATASETS)
DATASETS = tuple(DATASET_KEYS)
MODEL_NAMES = tuple(name for name, _ in _MODELS)
SEEDS = (42, 123, 2026)
ANALYSIS_ROOT = PROJECT_ROOT / 'outputs' / 'statistical_analysis'
DEFAULT_PREDICTIONS = ANALYSIS_ROOT / 'predictions' / 'cuda'
INFERENCE_DIR = ANALYSIS_ROOT / 'inference'
#: Expected counts for the study data snapshot; a discrepancy is reported, never corrected.
EXPECTED_COUNTS = {
    'SP500': {'full': 990, 'high_volatility': 194, 'downside_tail': 257},
    'BTCUSD': {'full': 1448, 'high_volatility': 66, 'downside_tail': 267},
}


def processed_frame(dataset: str) -> pd.DataFrame:
    """Chronological processed data of one dataset, with ISO date strings."""
    path = PROJECT_ROOT / DATASET_CATALOG[DATASET_KEYS[dataset]]['processed_path']
    frame = pd.read_csv(path)
    frame['date'] = pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d')
    if frame['date'].duplicated().any():
        raise ValueError(f'{path}: duplicated dates.')
    return frame.sort_values('date').reset_index(drop=True)


def _read_run(root: Path, dataset: str, model: str, method: str, seed: int) -> pd.Series | None:
    base = root / dataset / model / method / f'seed_{seed}'
    if base.with_suffix('.npz').exists():
        with np.load(base.with_suffix('.npz')) as data:
            series = pd.Series(data['prediction'], index=data['origin_date'].astype(str))
    elif base.with_suffix('.csv').exists():
        frame = pd.read_csv(base.with_suffix('.csv'), usecols=['origin_date', 'predicted_cum_return'])
        series = frame.set_index('origin_date')['predicted_cum_return']
    else:
        return None
    if series.index.duplicated().any() or not np.isfinite(series.to_numpy()).all():
        raise ValueError(f'{base}: duplicated origins or non-finite predictions.')
    return series


def load_dataset(root: Path, dataset: str, methods: Sequence[str]) -> dict[str, Any]:
    """Aligned arrays on the origins common to every method, architecture and seed.

    Returns `origins`, `y` (T,), `yhat` (method, architecture, seed, T), `masks`,
    `thresholds` and `counts`.
    """
    runs: dict[tuple[str, str, int], pd.Series] = {}
    missing = []
    for method in methods:
        for model in MODEL_NAMES:
            for seed in SEEDS:
                series = _read_run(Path(root), dataset, model, method, seed)
                if series is None:
                    missing.append(f'{model}/{method}/seed_{seed}')
                else:
                    runs[(method, model, seed)] = series
    if missing:
        raise SystemExit(f'{dataset}: {len(missing)} prediction sets missing under {root}, e.g. {missing[:5]}. '
                         'Run scripts/collect_predictions.py first.')
    origins = common_origins(series.index for series in runs.values())
    frame = processed_frame(dataset)
    thresholds = validation_thresholds(frame)
    test = frame.set_index('date').loc[origins]
    y = test[TARGET_COLUMN].to_numpy(dtype=float)
    masks = regime_masks(test[VOL_COLUMN].to_numpy(dtype=float), y,
                         thresholds[VOL_THRESHOLD_KEY], thresholds[DOWNSIDE_THRESHOLD_KEY])
    yhat = np.stack([np.stack([np.stack([runs[(method, model, seed)].loc[origins].to_numpy(dtype=float)
                                         for seed in SEEDS]) for model in MODEL_NAMES]) for method in methods])
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    report_counts(dataset, counts)
    return {'origins': origins, 'y': y, 'yhat': yhat, 'masks': masks, 'thresholds': thresholds, 'counts': counts}


def report_counts(dataset: str, counts: dict[str, int]) -> bool:
    """Compare computed origin counts with the expected ones; returns whether they agree."""
    expected = EXPECTED_COUNTS.get(dataset)
    agrees = expected is None or all(counts[name] == value for name, value in expected.items())
    print(f'{dataset}: origin counts {counts}' + ('' if agrees else f'  WARNING: expected {expected}'), flush=True)
    return agrees


def add_common_arguments(parser: Any, output_name: str, default_seed: int) -> None:
    from riskaware_pruning.evaluation.block_bootstrap import BLOCK_LENGTHS, REPLICATIONS

    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS,
                        help='Prediction root ({dataset}/{model}/{method}/seed_{seed}.npz or .csv).')
    parser.add_argument('--output_dir', type=Path, default=INFERENCE_DIR / output_name)
    parser.add_argument('--replications', type=int, default=REPLICATIONS)
    parser.add_argument('--blocks', type=int, nargs='+', default=list(BLOCK_LENGTHS), help='First = primary.')
    parser.add_argument('--seed', type=int, default=default_seed)
