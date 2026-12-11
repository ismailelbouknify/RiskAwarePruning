#!/usr/bin/env python
"""Statistical benchmarks for the five-step cumulative log return, and their comparison with the networks.

Zero          0 in original (unstandardized) return space
HM-train      mean five-step return of the training windows (fixed)
HM-expanding  5 x mean of all daily log returns observed up to the origin
LastReturn    5 x last observed daily log return
Ridge         flattened standardized 60 x 9 input window; penalty chosen on validation MSE,
              coefficients fitted on training windows only, intercept unpenalized

Windows come from the pipeline's own dataset builder (train-split
standardization), so inputs and origins are those of the networks. Relative
losses versus Zero and HM-train use the circular block bootstrap of
`prediction_loss_inference.py`; the Romano-Wolf family is every forecast x reference x
loss of a dataset.

Example:
    python scripts/forecast_benchmarks.py --benchmarks_only        # no neural predictions needed
    python scripts/forecast_benchmarks.py --predictions outputs/statistical_analysis/predictions/cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.inference_common import DATASETS, MODEL_NAMES, add_common_arguments, load_dataset, processed_frame  # noqa: E402
from riskaware_pruning.data.datasets import build_split_datasets  # noqa: E402
from riskaware_pruning.evaluation.block_bootstrap import (  # noqa: E402
    circular_block_counts,
    normalized_weights,
    percentile_interval,
    romano_wolf,
)
from riskaware_pruning.evaluation.regimes import HORIZON, LOOKBACK, TARGET_COLUMN  # noqa: E402

BENCHMARKS = ('Zero', 'HM-train', 'HM-expanding', 'LastReturn', 'Ridge')
REFERENCES = ('Zero', 'HM-train')
METHODS = ('Dense', 'Magnitude', 'Taylor', 'PredictiveOnly', 'RiskAwareTaylor')
RIDGE_ALPHAS = np.logspace(-2, 10, 49)


def split_windows(frame: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Standardized inputs, raw five-step targets, last daily return and origin dates per split."""
    from riskaware_pruning.data.features import infer_feature_columns
    from riskaware_pruning.data.schema import LOG_RETURN_COLUMN

    features = [c for c in infer_feature_columns(frame, TARGET_COLUMN) if c != LOG_RETURN_COLUMN] + [LOG_RETURN_COLUMN]
    datasets, spec = build_split_datasets(
        frame, target_column=LOG_RETURN_COLUMN, lookback=LOOKBACK, feature_columns=features,
        label_len=0, pred_len=HORIZON, features_mode='MS', tslib_compat=True)
    index = spec.target_feature_index
    mean, std = spec.feature_means[index], spec.feature_stds[index]
    target = frame.set_index('date')[TARGET_COLUMN]
    out = {}
    for split in ('train', 'val', 'test'):
        dataset = datasets[split]
        items = [dataset[i] for i in range(len(dataset))]
        x = np.stack([item['x'].numpy() for item in items]).astype(np.float64)
        y_steps = np.stack([item['y'][-HORIZON:, index].numpy() for item in items]).astype(np.float64)
        origins = pd.to_datetime(dataset.frame['date'].iloc[[w[1] - 1 for w in dataset.window_index]]).dt.strftime('%Y-%m-%d').to_numpy()
        y = y_steps.sum(axis=1) * std + HORIZON * mean
        gap = float(np.abs(y - target.loc[origins].to_numpy()).max())
        if gap > 1e-6:
            raise ValueError(f'{split}: window targets differ from {TARGET_COLUMN} (max gap {gap:.2e}).')
        out[split] = {'x': x, 'y': y, 'last': x[:, -1, index] * std + mean, 'origins': origins}
    return out


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge with an unpenalized intercept."""
    x_mean, y_mean = x.mean(axis=0), y.mean()
    centred = x - x_mean
    beta = np.linalg.solve(centred.T @ centred + alpha * np.eye(x.shape[1]), centred.T @ (y - y_mean))
    return beta, float(y_mean - x_mean @ beta)


def select_ridge(train: dict, val: dict, alphas: np.ndarray = RIDGE_ALPHAS) -> tuple[float, np.ndarray, float]:
    """Penalty minimizing validation MSE; returns (alpha, coefficients, intercept) fitted on training data."""
    x_train, x_val = (s['x'].reshape(len(s['x']), -1) for s in (train, val))
    fits = [ridge_fit(x_train, train['y'], alpha) for alpha in alphas]
    errors = [float(np.mean((x_val @ beta + intercept - val['y']) ** 2)) for beta, intercept in fits]
    best = int(np.argmin(errors))
    return float(alphas[best]), *fits[best]


def expanding_mean(log_returns: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """HORIZON x mean of the finite daily returns from the sample start through each origin (no look-ahead)."""
    finite = np.isfinite(log_returns)
    total = np.cumsum(np.where(finite, log_returns, 0.0))
    return HORIZON * total[positions] / np.cumsum(finite)[positions]


def benchmark_forecasts(dataset: str) -> tuple[pd.DataFrame, dict]:
    frame = processed_frame(dataset)
    windows = split_windows(frame)
    train, val, test = windows['train'], windows['val'], windows['test']
    alpha, beta, intercept = select_ridge(train, val)
    positions = pd.Series(np.arange(len(frame)), index=frame['date']).loc[test['origins']].to_numpy()
    hm_train = float(train['y'].mean())
    forecasts = pd.DataFrame({
        'origin_date': test['origins'], 'realized': test['y'],
        'Zero': 0.0, 'HM-train': hm_train,
        'HM-expanding': expanding_mean(frame['log_return'].to_numpy(dtype=float), positions),
        'LastReturn': HORIZON * test['last'],
        'Ridge': test['x'].reshape(len(test['x']), -1) @ beta + intercept,
    })
    meta = {'n_train': len(train['y']), 'n_val': len(val['y']), 'n_test': len(test['y']), 'hm_train': hm_train,
            'ridge_alpha': alpha, 'ridge_alpha_at_grid_boundary': alpha in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]),
            'ridge_inputs': int(beta.size)}
    if meta['ridge_alpha_at_grid_boundary']:
        print(f'WARNING {dataset}: ridge penalty selected at the grid boundary ({alpha:g})')
    return forecasts, meta


def losses(forecasts: pd.DataFrame, yhat: np.ndarray | None, kind: str) -> dict[str, np.ndarray]:
    """Per-origin loss of every benchmark and, if given, of the networks (mean of each seed's loss)."""
    y = forecasts['realized'].to_numpy()
    fn = np.square if kind == 'mse' else np.abs
    units = {name: fn(forecasts[name].to_numpy() - y) for name in BENCHMARKS}
    if yhat is not None:
        for i, method in enumerate(METHODS):
            per_model = fn(yhat[i] - y).mean(axis=1)  # (architecture, T)
            units.update({f'{method}:{model}': per_model[j] for j, model in enumerate(MODEL_NAMES)})
            units[f'{method}:pooled'] = per_model.mean(axis=0)
    return units


def bootstrap(forecasts: pd.DataFrame, yhat: np.ndarray | None, block: int, replications: int, seed: int) -> pd.DataFrame:
    weights = normalized_weights(circular_block_counts(len(forecasts), block, replications, np.random.default_rng(seed)))
    rows, reps, rels = [], [], []
    for kind in ('mse', 'mae'):
        units = losses(forecasts, yhat, kind)
        for reference in REFERENCES:
            base = units[reference]
            for name, loss in units.items():
                if name == reference:
                    continue
                diff = loss - base
                rows.append({'loss': kind, 'reference': reference, 'forecast': name, 'n_obs': len(loss),
                             'loss_value': loss.mean(), 'mean_diff': diff.mean(), 'rel_diff_pct': 100 * diff.mean() / base.mean()})
                reps.append(weights @ diff)
                rels.append(100 * reps[-1] / (weights @ base))
    frame = pd.DataFrame(rows)
    frame['rel_ci_low'], frame['rel_ci_high'] = percentile_interval(np.stack(rels, axis=1))
    frame['boot_se'], frame['p_boot'], frame['p_romano_wolf'] = romano_wolf(frame.mean_diff.to_numpy(), np.stack(reps, axis=1))
    frame['family_size'] = len(frame)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, 'benchmarks', 20261204)
    parser.add_argument('--benchmarks_only', action='store_true', help='Skip the networks; use every test origin.')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    levels, frames, meta = [], [], {'replications': args.replications, 'blocks': args.blocks, 'base_seed': args.seed}
    for i, dataset in enumerate(DATASETS):
        forecasts, meta[dataset] = benchmark_forecasts(dataset)
        forecasts.to_csv(args.output_dir / f'benchmark_forecasts_{dataset}.csv', index=False, float_format='%.17g')
        yhat = None
        if not args.benchmarks_only:
            data = load_dataset(args.predictions, dataset, METHODS)
            forecasts = forecasts.set_index('origin_date').loc[data['origins']].reset_index()
            yhat = data['yhat']
        mse, mae = losses(forecasts, yhat, 'mse'), losses(forecasts, yhat, 'mae')
        levels += [{'dataset': dataset, 'forecast': name, 'n_obs': len(forecasts), 'mse': mse[name].mean(), 'mae': mae[name].mean()}
                   for name in mse]
        for block in args.blocks:
            rng_seed = args.seed + 1000 * i + block
            frame = bootstrap(forecasts, yhat, block, args.replications, rng_seed)
            frame.insert(0, 'dataset', dataset)
            frame.insert(1, 'block_length', block)
            frame['rng_seed'] = rng_seed
            frames.append(frame)
            print(f'done {dataset} block={block}', flush=True)
    pd.DataFrame(levels).to_csv(args.output_dir / 'levels.csv', index=False)
    pd.concat(frames, ignore_index=True).to_csv(args.output_dir / 'bootstrap_all.csv', index=False)
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
    print(pd.DataFrame(levels).query('forecast in @BENCHMARKS').to_string(index=False))
    print(f'Wrote {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
