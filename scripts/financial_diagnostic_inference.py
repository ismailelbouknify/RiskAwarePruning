#!/usr/bin/env python
"""Financial-diagnostic inference on the sign strategy r_t = sign(yhat_t) * y_t.

Metrics: mean forecast-implied return, downside deviation sqrt(mean(min(r,0)^2))
and Sortino ratio (mean / downside deviation) on the full test, plus mean return
and downside deviation on the downside tail. The tail Sortino ratio is not
tested: tail returns are all negative, so short positions drive the downside
deviation to zero. Maximum drawdown is not tested because block resampling
destroys the path ordering that defines it.

Family per dataset: 12 contrasts x (3 full-test + 2 tail metrics) = 60
hypotheses. Contrasts are paired by configuration (architecture x seed) and
averaged with equal weight; "Always-long" is the sign of the fixed training
historical mean. Bootstrap as in `prediction_loss_inference.py`. The LSTM-exclusion
rows repeat every contrast without LSTM, outside the family and with pointwise
intervals only. Returns overlap, so these diagnostics describe forecast signs,
not an implementable strategy.

Example:
    python scripts/financial_diagnostic_inference.py --predictions outputs/statistical_analysis/predictions/cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.inference_common import DATASETS, MODEL_NAMES, SEEDS, add_common_arguments, load_dataset, processed_frame  # noqa: E402
from riskaware_pruning.evaluation.block_bootstrap import (  # noqa: E402
    circular_block_counts,
    normalized_weights,
    percentile_interval,
    romano_wolf,
)
from riskaware_pruning.evaluation.regimes import TARGET_COLUMN, split_origin_mask  # noqa: E402

METHODS = ('Dense', 'Magnitude', 'Taylor', 'PredictiveOnly', 'RiskAwareTaylor')
ALWAYS_LONG = 'Always-long'
CONTRASTS = [*((m, 'Dense') for m in METHODS[1:]),
             *(('RiskAwareTaylor', m) for m in ('PredictiveOnly', 'Taylor', 'Magnitude')),
             *((m, ALWAYS_LONG) for m in METHODS)]
TESTED = {'full': ('mean_return', 'downside_deviation', 'sortino'), 'downside_tail': ('mean_return', 'downside_deviation')}
FAMILY_SIZE = len(CONTRASTS) * sum(len(metrics) for metrics in TESTED.values())
POOLS = ('all', 'excl_LSTM')


def metric_values(returns: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics of (configurations, T) returns under (draws, T) weights -> (draws, configurations)."""
    mean = weights @ returns.T
    downside = np.sqrt(weights @ (np.minimum(returns, 0.0) ** 2).T)
    with np.errstate(divide='ignore', invalid='ignore'):
        sortino = np.where(downside > 0, mean / downside, np.nan)
    return {'mean_return': mean, 'downside_deviation': downside, 'sortino': sortino}


def strategy_returns(dataset: str, data: dict) -> dict[str, np.ndarray]:
    y = data['y']
    frame = processed_frame(dataset)
    training_mean = float(frame.loc[split_origin_mask(frame, 'train'), TARGET_COLUMN].mean())
    returns = {m: (np.sign(data['yhat'][i]) * y).reshape(-1, len(y)) for i, m in enumerate(METHODS)}
    returns[ALWAYS_LONG] = np.tile(np.sign(training_mean) * y, (len(MODEL_NAMES) * len(SEEDS), 1))
    if training_mean <= 0:
        raise ValueError(f'{dataset}: the training mean is not positive, so it is not the always-long forecast.')
    return returns


def bootstrap(returns: dict[str, np.ndarray], masks: dict, block: int, replications: int, seed: int) -> pd.DataFrame:
    n = len(masks['full'])
    counts = circular_block_counts(n, block, replications, np.random.default_rng(seed))
    not_lstm = np.repeat([name != 'LSTM' for name in MODEL_NAMES], len(SEEDS))
    rows, reps = [], []
    for subset, metrics in TESTED.items():
        mask = masks[subset]
        boot = {m: metric_values(r, normalized_weights(counts, mask)) for m, r in returns.items()}
        point = {m: metric_values(r, (mask / mask.sum())[None, :]) for m, r in returns.items()}
        for a, b in CONTRASTS:
            for metric in metrics:
                pa, pb = point[a][metric][0], point[b][metric][0]
                for pool in POOLS:
                    ok = np.isfinite(pa) & np.isfinite(pb) & (not_lstm if pool == 'excl_LSTM' else True)
                    row = {'subset': subset, 'contrast': f'{a} - {b}', 'metric': metric, 'pool': pool,
                           'n_obs': int(mask.sum()), 'n_configurations': int(ok.sum())}
                    if not ok.any():
                        raise ValueError(f'{subset}/{a} - {b}/{metric}/{pool}: undefined for every configuration')
                    rows.append({**row, 'diff': (pa - pb)[ok].mean(), 'value_a': pa[ok].mean(), 'value_b': pb[ok].mean()})
                    reps.append(np.nanmean((boot[a][metric] - boot[b][metric])[:, ok], axis=1))
    frame, replicates = pd.DataFrame(rows), np.stack(reps, axis=1)
    frame['ci_low'], frame['ci_high'] = percentile_interval(replicates)
    frame['ci_excludes_zero'] = (frame.ci_low > 0) | (frame.ci_high < 0)
    # Degenerate contrasts (identical signs everywhere) cannot be studentized; they leave the family visibly.
    usable = (np.isfinite(replicates).all(axis=0) & (replicates.std(axis=0) > 0) & (frame.pool == 'all').to_numpy())
    if usable.sum() != FAMILY_SIZE:
        print(f'WARNING: Romano-Wolf family has {usable.sum()} non-degenerate hypotheses, expected {FAMILY_SIZE}')
    for column in ('boot_se', 'p_boot', 'p_romano_wolf'):
        frame[column] = np.nan
    frame.loc[usable, ['boot_se', 'p_boot', 'p_romano_wolf']] = np.stack(
        romano_wolf(frame['diff'].to_numpy()[usable], replicates[:, usable]), axis=1)
    frame['family_size'] = np.where(usable, int(usable.sum()), 0)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, 'financial_diagnostics', 20261206)
    args = parser.parse_args()
    frames, meta = [], {'replications': args.replications, 'blocks': args.blocks, 'base_seed': args.seed,
                        'predictions': str(args.predictions), 'datasets': {}}
    for i, dataset in enumerate(DATASETS):
        data = load_dataset(args.predictions, dataset, METHODS)
        meta['datasets'][dataset] = {'counts': data['counts'], 'thresholds': data['thresholds']}
        returns = strategy_returns(dataset, data)
        for block in args.blocks:
            rng_seed = args.seed + 1000 * i + block
            frame = bootstrap(returns, data['masks'], block, args.replications, rng_seed)
            frame.insert(0, 'dataset', dataset)
            frame.insert(1, 'block_length', block)
            frame['replications'], frame['rng_seed'] = args.replications, rng_seed
            frames.append(frame)
            print(f'done {dataset} block={block}', flush=True)
    result = pd.concat(frames, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / 'bootstrap_all.csv', index=False)
    result[(result.block_length == args.blocks[0]) & (result.pool == 'all')].to_csv(args.output_dir / 'primary.csv', index=False)
    result[result.pool == 'excl_LSTM'].to_csv(args.output_dir / 'lstm_exclusion.csv', index=False)
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'Wrote {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
