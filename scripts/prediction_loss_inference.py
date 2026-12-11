#!/usr/bin/env python
"""Prediction-loss inference: RiskAwareTaylor vs PredictiveOnly, Taylor and Magnitude.

Loss differential at origin t: L(y_t, yhat_RAT) - L(y_t, yhat_comparator), with
squared or absolute error; negative values favour RiskAwareTaylor.

Family per dataset: 3 comparators x 2 losses x 3 subsets (full test, high
volatility, downside tail) = 18 hypotheses, pooled with equal weight over 7
architectures x 3 seeds. Circular moving-block bootstrap (B = 5000, block
length 20; sensitivity 5, 10, 40) with one set of block indices per replication
shared by all architectures, seeds, methods, losses and subsets; pointwise 95%
percentile intervals; Romano-Wolf step-down adjusted p-values.

Robustness, outside the family and with pointwise intervals only: the pooled
estimate excluding one architecture at a time, including LSTM. Inference is
conditional on the trained and pruned networks.

Example:
    python scripts/prediction_loss_inference.py --predictions outputs/statistical_analysis/predictions/cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.inference_common import DATASETS, MODEL_NAMES, SEEDS, add_common_arguments, load_dataset  # noqa: E402
from riskaware_pruning.evaluation.block_bootstrap import (  # noqa: E402
    circular_block_counts,
    normalized_weights,
    percentile_interval,
    romano_wolf,
)

TARGET = 'RiskAwareTaylor'
COMPARATORS = ('PredictiveOnly', 'Taylor', 'Magnitude')
LOSSES = ('squared', 'absolute')
SUBSETS = ('full', 'high_volatility', 'downside_tail')
FAMILY_SIZE = len(COMPARATORS) * len(LOSSES) * len(SUBSETS)


def unit_weights() -> dict[tuple[str, str], np.ndarray]:
    """`(level, unit) -> (architecture x seed) averaging weights`."""
    n_seeds = len(SEEDS)
    units = {('pooled', 'all'): np.ones((len(MODEL_NAMES), n_seeds))}
    for i, name in enumerate(MODEL_NAMES):
        only = np.zeros((len(MODEL_NAMES), n_seeds))
        only[i] = 1.0
        units[('architecture', name)] = only
        units[('leave_one_architecture_out', f'excl_{name}')] = 1.0 - only
    return {key: (w / w.sum()).reshape(-1) for key, w in units.items()}


def bootstrap(data: dict, block: int, replications: int, seed: int) -> pd.DataFrame:
    y, yhat = data['y'], data['yhat']  # yhat: (1 + comparators, architecture, seed, T)
    n = len(y)
    counts = circular_block_counts(n, block, replications, np.random.default_rng(seed))
    units = unit_weights()
    agg = np.stack(list(units.values()), axis=1)  # (configurations, units)
    rows, reps = [], []
    for kind in LOSSES:
        error = yhat - y
        loss = (error ** 2 if kind == 'squared' else np.abs(error)).reshape(len(yhat), -1, n)
        for subset in SUBSETS:
            mask = data['masks'][subset]
            point_weights = mask / mask.sum()
            weights = normalized_weights(counts, mask)
            for k, comparator in enumerate(COMPARATORS, start=1):
                diff = loss[0] - loss[k]
                point, point_c = (diff @ point_weights) @ agg, (loss[k] @ point_weights) @ agg
                boot, boot_c = (weights @ diff.T) @ agg, (weights @ loss[k].T) @ agg
                rel_low, rel_high = percentile_interval(100 * boot / boot_c)
                low, high = percentile_interval(boot)
                for u, (level, unit) in enumerate(units):
                    rows.append({
                        'level': level, 'unit': unit, 'comparator': comparator, 'loss': kind, 'subset': subset,
                        'n_obs': int(mask.sum()), 'n_valid_replications': int(np.isfinite(boot[:, u]).sum()), 'mean_diff': point[u], 'ci_low': low[u], 'ci_high': high[u],
                        'rel_diff_pct': 100 * point[u] / point_c[u], 'rel_ci_low': rel_low[u], 'rel_ci_high': rel_high[u],
                    })
                    reps.append(boot[:, u])
    frame = pd.DataFrame(rows)
    frame['ci_excludes_zero'] = (frame.ci_low > 0) | (frame.ci_high < 0)
    family = np.flatnonzero(frame.level == 'pooled')
    if len(family) != FAMILY_SIZE:
        raise AssertionError(f'expected {FAMILY_SIZE} pooled hypotheses, found {len(family)}')
    for column in ('boot_se', 'p_boot', 'p_romano_wolf'):
        frame[column] = np.nan
    replicates = np.stack([reps[i] for i in family], axis=1)
    frame.loc[family, ['boot_se', 'p_boot', 'p_romano_wolf']] = np.stack(
        romano_wolf(frame.mean_diff.to_numpy()[family], replicates), axis=1)
    frame['family_size'] = np.where(frame.level == 'pooled', FAMILY_SIZE, 0)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, 'prediction_loss', 20261130)
    args = parser.parse_args()
    frames, meta = [], {'replications': args.replications, 'blocks': args.blocks, 'base_seed': args.seed,
                        'predictions': str(args.predictions), 'datasets': {}}
    for i, dataset in enumerate(DATASETS):
        data = load_dataset(args.predictions, dataset, (TARGET, *COMPARATORS))
        meta['datasets'][dataset] = {'counts': data['counts'], 'thresholds': data['thresholds']}
        for block in args.blocks:
            rng_seed = args.seed + 1000 * i + block
            frame = bootstrap(data, block, args.replications, rng_seed)
            frame.insert(0, 'dataset', dataset)
            frame.insert(1, 'block_length', block)
            frame['replications'], frame['rng_seed'] = args.replications, rng_seed
            frames.append(frame)
            print(f'done {dataset} block={block}', flush=True)
    result = pd.concat(frames, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / 'bootstrap_all.csv', index=False)
    primary = result[result.block_length == args.blocks[0]]
    primary[primary.level == 'pooled'].to_csv(args.output_dir / 'pooled_primary.csv', index=False)
    result[(result.level == 'pooled')].to_csv(args.output_dir / 'pooled_block_length_sensitivity.csv', index=False)
    result[result.unit == 'excl_LSTM'].to_csv(args.output_dir / 'lstm_exclusion.csv', index=False)
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
    print(primary[primary.level == 'pooled'][['dataset', 'comparator', 'loss', 'subset', 'n_obs', 'rel_diff_pct', 'rel_ci_low',
                                               'rel_ci_high', 'p_romano_wolf']].round(4).to_string(index=False))
    print(f'Wrote {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
