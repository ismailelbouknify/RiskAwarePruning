#!/usr/bin/env python
"""Save aligned per-window test predictions of every study run.

One `.npz` per (dataset, model, method, seed) under
`outputs/statistical_analysis/predictions/{device}/{dataset}/{model}/{method}/seed_{seed}.npz`
with raw-scale (original 5-day log return) `prediction` and `target`, the
forecast-origin and target dates, and ex-ante conditioning variables taken
from the processed CSV at the forecast origin (the last observed day of the
input window): `origin_rolling_vol_20` (trailing 20-day volatility of one-step
returns, known at the origin) plus the two fixed validation thresholds
`val_vol_threshold` (80th percentile of that volatility over the validation
forecast origins) and `val_downside_threshold` (20th percentile of the raw
five-step validation returns). Everything downstream (stress-conditional metrics, Diebold-Mariano,
block bootstrap) reads only these files, so every method is scored by the
same code on the same windows.

Alignment is checked, not assumed: the inverse-transformed model target must
equal the CSV `target_log_return_h5` at the origin date for every window.

Checkpoints (nothing is pruned or trained here):
    Dense / Magnitude / Taylor / RiskAwareTaylor   paper (seed 42) / multi-seed roots
    PredictiveOnly (RiskAwareTaylor, lambda = 0)    outputs/weighted_risk_sensitivity/runs/ (or --predictive_only_roots)
    Taylor-Matched                                  outputs/statistical_analysis/pruning/matched/seed_*/
    RiskAwareTaylor-{DQ*,K*,RawPnL}                 outputs/statistical_analysis/pruning/robustness/seed_*/
    Small-Dense                                     outputs/statistical_analysis/train_small/{dataset}/seed_*/

Usage:
    python scripts/collect_predictions.py --device cuda
    python scripts/collect_predictions.py --device cpu --seeds 42 --datasets SP500 --models LSTM --methods Dense RiskAwareTaylor
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / 'src', PROJECT_ROOT / 'external' / 'Time-Series-Library'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from scripts.run_multiseed_robustness import seed_output_root as source_root  # noqa: E402
from riskaware_pruning.evaluation.regimes import (  # noqa: E402
    DOWNSIDE_PERCENTILE,
    DOWNSIDE_THRESHOLD_KEY,
    HIGH_VOL_PERCENTILE,
    VOL_THRESHOLD_KEY,
    validation_thresholds,
)
from riskaware_pruning.pruning.risk_aware_taylor_v3 import ROBUSTNESS_OVERRIDES  # noqa: E402
from train_all_models import DATASETS, MODELS  # noqa: E402

ANALYSIS_ROOT = PROJECT_ROOT / 'outputs' / 'statistical_analysis'
PREDICTIONS_DIR = ANALYSIS_ROOT / 'predictions'
MATCHED_BASE = ANALYSIS_ROOT / 'pruning' / 'matched'
ROBUSTNESS_BASE = ANALYSIS_ROOT / 'pruning' / 'robustness'
SMALL_BASE = ANALYSIS_ROOT / 'train_small'
#: Run trees of `run_weighted_risk_sensitivity.py` searched for PredictiveOnly checkpoints.
PREDICTIVE_ONLY_ROOTS = [PROJECT_ROOT / 'outputs' / 'weighted_risk_sensitivity' / 'runs']
SEEDS = (42, 123, 2026)
RATE = 0.2
SMALL_MODELS = ('TimeMixer', 'Informer', 'LSTM')
STORED_METHODS = ('Dense', 'Magnitude', 'Taylor', 'RiskAwareTaylor')
METHODS = (*STORED_METHODS, 'PredictiveOnly', 'Taylor-Matched', *ROBUSTNESS_OVERRIDES, 'Small-Dense')


def checkpoint_path(method: str, dataset: str, model: str, seed: int) -> Path:
    if method == 'Dense':
        return source_root(seed) / 'checkpoints' / f'{dataset}_{model}_dense.pt'
    if method == 'Small-Dense':
        return SMALL_BASE / dataset / f'seed_{seed}' / 'checkpoints' / f'{dataset}_{model}_dense.pt'
    if method == 'PredictiveOnly':
        relative = Path(dataset) / model / f'seed_{seed}' / 'RiskAwareTaylor_lambda_0' / 'model.pt'
        candidates = [Path(root) / relative for root in PREDICTIVE_ONLY_ROOTS]
        return next((path for path in candidates if path.exists()), candidates[0])
    root = {'Taylor-Matched': MATCHED_BASE / f'seed_{seed}'}.get(method)
    if method in ROBUSTNESS_OVERRIDES:
        root = ROBUSTNESS_BASE / f'seed_{seed}'
    root = root or source_root(seed)
    return root / 'pruned_checkpoints' / dataset / model / method / f'rate_{RATE:g}_seed_{seed}' / 'model.pt'


def is_current(path: Path, checkpoint: Path | None = None) -> bool:
    """False for missing files and files older than the validation thresholds or than their checkpoint."""
    if not path.exists():
        return False
    if checkpoint is not None and checkpoint.exists() and checkpoint.stat().st_mtime > path.stat().st_mtime:
        return False  # the checkpoint was regenerated
    with np.load(path) as data:
        return VOL_THRESHOLD_KEY in data.files and DOWNSIDE_THRESHOLD_KEY in data.files


def prediction_path(device: str, dataset: str, model: str, method: str, seed: int) -> Path:
    """Device-specific: CPU smoke predictions are never reused for CUDA results."""
    return PREDICTIONS_DIR / device / dataset / model / method / f'seed_{seed}.npz'


def predict(path: Path, model_key: str, device: torch.device, batch_size: int) -> dict[str, Any]:
    """Raw-scale test predictions with origin-aligned conditioning variables."""
    from riskaware_pruning.evaluation.evaluate import (
        _inverse_transform_target,
        _target_inverse_transform,
        build_evaluation_loader,
        load_model_from_checkpoint,
        resolve_checkpoint_evaluation_settings,
    )
    from riskaware_pruning.training.metrics import count_parameters
    from riskaware_pruning.training.trainer import evaluate_outputs
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    configure_deterministic_evaluation()
    model, payload = load_model_from_checkpoint(path, model_name=model_key, device=device, use_model_object=True)
    settings = resolve_checkpoint_evaluation_settings(payload, require_data_path=True)
    data = settings['data_settings']
    loader, spec = build_evaluation_loader(
        data['data_path'], target_column=data['target_column'], lookback=data['lookback'], split='test',
        batch_size=batch_size, feature_columns=settings['feature_columns'], window_config=settings['window_config'],
    )
    outputs = evaluate_outputs(model, loader, device)
    transform = _target_inverse_transform(payload, spec)
    if not transform.get('applied'):
        raise ValueError(f'{path}: raw-return inverse transform unavailable ({transform.get("reason")}).')
    prediction = _inverse_transform_target(outputs['predictions'], transform).double().numpy().reshape(-1)
    target = _inverse_transform_target(outputs['targets'], transform).double().numpy().reshape(-1)

    window_dataset = loader.dataset
    origin_rows = [x_end - 1 for _, x_end, _, _, _ in window_dataset.window_index]
    origin_dates = pd.to_datetime(window_dataset.frame['date'].iloc[origin_rows]).dt.strftime('%Y-%m-%d').to_numpy()
    raw = pd.read_csv(PROJECT_ROOT / data['data_path'] if not Path(data['data_path']).is_absolute() else data['data_path'])
    raw['date'] = pd.to_datetime(raw['date']).dt.strftime('%Y-%m-%d')
    thresholds = validation_thresholds(raw)
    raw = raw.set_index('date')
    if len(origin_dates) != prediction.size:
        raise ValueError(f'{path}: {len(origin_dates)} windows vs {prediction.size} predictions.')
    csv_target = raw.loc[origin_dates, 'target_log_return_h5'].to_numpy(dtype=float)
    misalignment = float(np.max(np.abs(csv_target - target)))
    if not misalignment < 1e-5:
        raise ValueError(f'{path}: model targets do not match CSV target_log_return_h5 at origin (max |diff|={misalignment:.3g}).')
    pruning = payload.get('pruning_metadata') or {}
    return {
        'prediction': prediction,
        'target': target,
        'realized_return': csv_target,
        'origin_date': origin_dates.astype(str),
        'origin_rolling_vol_20': raw.loc[origin_dates, 'rolling_volatility_20'].to_numpy(dtype=float),
        VOL_THRESHOLD_KEY: np.float64(thresholds[VOL_THRESHOLD_KEY]),
        DOWNSIDE_THRESHOLD_KEY: np.float64(thresholds[DOWNSIDE_THRESHOLD_KEY]),
        'meta': {
            'checkpoint_path': str(path),
            'parameter_count': count_parameters(model),
            'nonzero_parameters': int(sum(int(torch.count_nonzero(p)) for p in model.parameters())),
            'achieved_parameter_sparsity': float(payload.get('achieved_sparsity') or 0.0),
            'pruning_method': pruning.get('pruning_method'),
            'reporting': (pruning.get('details') or {}).get('reporting'),
            'horizon': int(transform.get('horizon') or 5),
            'max_target_misalignment': misalignment,
            'high_vol_percentile_of_validation': HIGH_VOL_PERCENTILE,
            'downside_percentile_of_validation': DOWNSIDE_PERCENTILE,
            'validation_thresholds': thresholds,
            'device': device.type,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--datasets', nargs='+', default=[d for d, _ in DATASETS])
    parser.add_argument('--models', nargs='+', default=[m for m, _ in MODELS])
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--allow_missing', action='store_true', help='Record missing checkpoints as missing instead of failing the job.')
    parser.add_argument('--predictive_only_roots', nargs='+', type=Path, default=None,
                        help='Run trees searched in order for PredictiveOnly checkpoints.')
    args = parser.parse_args()
    if args.predictive_only_roots:
        PREDICTIVE_ONLY_ROOTS[:] = args.predictive_only_roots

    from riskaware_pruning.evaluation.financial_protocol import protocol_financial_metrics
    from riskaware_pruning.utils.device import resolve_device

    device = resolve_device(args.device)
    keys = dict(MODELS)
    rows, failures = [], 0
    for seed in args.seeds:
        for dataset in args.datasets:
            for model in args.models:
                for method in args.methods:
                    if method == 'Small-Dense' and model not in SMALL_MODELS:
                        continue
                    row: dict[str, Any] = {'dataset': dataset, 'model': model, 'method': method, 'seed': seed}
                    out = prediction_path(device.type, dataset, model, method, seed)
                    path = checkpoint_path(method, dataset, model, seed)
                    try:
                        if is_current(out, path) and not args.overwrite:
                            row['status'] = 'cached'
                        elif not path.exists():
                            row['status'] = 'missing'
                            row['failure_reason'] = f'no checkpoint {path}'
                            failures += 0 if args.allow_missing else 1
                        else:
                            result = predict(path, keys[model], device, args.batch_size)
                            out.parent.mkdir(parents=True, exist_ok=True)
                            meta = result.pop('meta')
                            np.savez(out, **result)
                            out.with_suffix('.json').write_text(json.dumps(meta, indent=2, default=str))
                            row['status'] = 'completed'
                        if is_current(out, path):
                            data = np.load(out)
                            meta = json.loads(out.with_suffix('.json').read_text())
                            row.update(protocol_financial_metrics(torch.from_numpy(data['prediction']), torch.from_numpy(data['target']), meta['horizon']))
                            row.update({k: meta[k] for k in ('parameter_count', 'nonzero_parameters', 'achieved_parameter_sparsity', 'checkpoint_path')})
                    except Exception as exc:  # noqa: BLE001 - record and continue
                        traceback.print_exc()
                        failures += 1
                        row.update({'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
                    print(f'[{dataset}/{model}/{method}/seed {seed}] {row["status"]} mse={row.get("mse", math.nan):.6g} da={row.get("directional_accuracy", math.nan):.4f}', flush=True)
                    rows.append(row)
    (PREDICTIONS_DIR / device.type).mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    index_path = PREDICTIONS_DIR / device.type / 'index.csv'
    if index_path.exists():  # upsert: keep rows of runs not requested this time
        previous = pd.read_csv(index_path)
        key = ['dataset', 'model', 'method', 'seed']
        previous = previous[~previous.set_index(key).index.isin(frame.set_index(key).index)]
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.to_csv(index_path, index=False)
    print(f'Wrote {index_path} ({len(frame)} rows); failures this run: {failures}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
