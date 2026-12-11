#!/usr/bin/env python
"""Build the paper-facing aggregate CSVs from `outputs/all_model_results_pruning.csv`.

Pure post-processing: reads the one canonical results CSV the pruning pipeline
already writes (both SP500 and BTCUSD rows land there under the existing
schema) and reshapes it into the deliverables requested for the three new
experiments. Never reruns anything and never touches the source CSV.

Targets:
  ablation      outputs/ablation/risk_component_ablation.csv (per model x
                variant rows for RiskAwareTaylor-StressOnly/-DownsideOnly/
                -PnLOnly plus the existing RiskAwareTaylor row relabeled Full)
                and outputs/ablation/risk_component_ablation_summary.csv
                (cross-architecture means + deltas vs Full).
  cross_asset   outputs/cross_asset_summary.csv (per dataset x method
                aggregated changes vs each model's own Dense row) and
                outputs/raw/cross_asset_per_model_deltas.csv (supporting
                per-model detail).
  efficiency    outputs/efficiency/complete_efficiency_results.csv (every
                completed non-Dense row's latency/energy/CO2 + the fixed
                measurement configuration used by run_pruning_from_checkpoints.py).
  all           all three.

Example:
    python scripts/build_paper_aggregates.py --target all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import warn_if_archived  # noqa: E402

MAIN_CSV = PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv'

ABLATION_METHOD_TO_VARIANT = {
    'RiskAwareTaylor-StressOnly': 'StressOnly',
    'RiskAwareTaylor-DownsideOnly': 'DownsideOnly',
    'RiskAwareTaylor-PnLOnly': 'PnLOnly',
    'RiskAwareTaylor': 'Full',
}
VARIANT_ORDER = ['StressOnly', 'DownsideOnly', 'PnLOnly', 'Full']
METRICS = ['mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown']
MAIN_METHODS = ['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']

# Fixed measurement configuration for every run launched through
# run_pruning_from_checkpoints.py / scripts/run_missing_paper_experiments.py
# (CLI defaults, never overridden for these experiments).
MEASUREMENT_CONFIG = {
    'batch_size': 32,
    'latency_repeats': 100,
    'latency_warmup': 20,
    'energy_batches': 100,
}


def _load_main() -> pd.DataFrame:
    if not MAIN_CSV.exists():
        raise SystemExit(f'{MAIN_CSV} does not exist yet.')
    df = pd.read_csv(MAIN_CSV)
    warn_if_archived(df, MAIN_CSV)
    df['pruning_rate'] = pd.to_numeric(df['pruning_rate'], errors='coerce')
    df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
    return df


def build_ablation(df: pd.DataFrame, seed: int = 42, rate: float = 0.2) -> None:
    out_dir = PROJECT_ROOT / 'outputs' / 'ablation'
    out_dir.mkdir(parents=True, exist_ok=True)

    is_dense_free = df['method'].isin(ABLATION_METHOD_TO_VARIANT) & (df['seed'] == seed)
    is_rate_matched = (df['pruning_rate'] == rate) | (df['method'] == 'Dense')
    sub = df[(df['dataset'] == 'SP500') & is_dense_free & is_rate_matched & (df['status'] == 'completed')].copy()
    sub['variant'] = sub['method'].map(ABLATION_METHOD_TO_VARIANT)
    sub['variant'] = pd.Categorical(sub['variant'], categories=VARIANT_ORDER, ordered=True)
    sub = sub.sort_values(['model', 'variant'])

    detail_cols = [
        'dataset', 'model', 'method', 'variant', 'seed', 'pruning_rate',
        'achieved_parameter_sparsity', 'achieved_group_sparsity',
        'mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown',
        'latency_ms', 'energy_kwh', 'co2_kg',
        'use_stress', 'use_downside_tail', 'use_pnl_downside',
        'pred_risk_spearman', 'pred_unique_risk_spearman', 'taylor_riskaware_jaccard',
        'risk_protected_group_count', 'predictive_protected_group_count',
        'status',
    ]
    detail_cols = [c for c in detail_cols if c in sub.columns]
    detail_path = out_dir / 'risk_component_ablation.csv'
    sub[detail_cols].to_csv(detail_path, index=False)
    print(f'[ablation] wrote {detail_path} ({len(sub)} rows, models={sorted(sub.model.unique())})')

    full = sub[sub['variant'] == 'Full'].set_index('model')
    summary_rows = []
    for variant in VARIANT_ORDER:
        block = sub[sub['variant'] == variant].set_index('model')
        row: dict[str, object] = {'variant': variant, 'n_models': len(block)}
        common = block.index.intersection(full.index)
        for metric in METRICS:
            row[f'mean_{metric}'] = block[metric].mean()
            row[f'std_{metric}'] = block[metric].std()
            if variant != 'Full' and len(common):
                delta = block.loc[common, metric] - full.loc[common, metric]
                denom = full.loc[common, metric].abs().replace(0, np.nan)
                row[f'mean_delta_{metric}_vs_full'] = delta.mean()
                row[f'mean_pct_change_{metric}_vs_full'] = (100.0 * delta / denom).mean()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / 'risk_component_ablation_summary.csv'
    summary.to_csv(summary_path, index=False)
    print(f'[ablation] wrote {summary_path}')


def build_cross_asset(df: pd.DataFrame, seed: int = 42, rate: float = 0.2) -> None:
    is_main_method = df['method'].isin(['Dense', *MAIN_METHODS])
    is_rate_matched = (df['pruning_rate'] == rate) | (df['method'] == 'Dense')
    sub = df[is_main_method & is_rate_matched & (df['seed'] == seed) & (df['status'] == 'completed')].copy()

    dense = sub[sub['method'] == 'Dense'].set_index(['dataset', 'model'])
    pruned = sub[sub['method'] != 'Dense'].copy()

    rows = []
    for _, r in pruned.iterrows():
        key = (r['dataset'], r['model'])
        if key not in dense.index:
            continue
        d = dense.loc[key]
        mae_denom = d['mae'] if d['mae'] not in (0, None) and not pd.isna(d['mae']) else np.nan
        mse_denom = d['mse'] if d['mse'] not in (0, None) and not pd.isna(d['mse']) else np.nan
        rows.append({
            'dataset': r['dataset'],
            'model': r['model'],
            'method': r['method'],
            'mse_rel_change_vs_dense': (r['mse'] - d['mse']) / mse_denom if pd.notna(mse_denom) else np.nan,
            'mae_abs_change_vs_dense': r['mae'] - d['mae'],
            'mae_rel_change_vs_dense': (r['mae'] - d['mae']) / mae_denom if pd.notna(mae_denom) else np.nan,
            'da_change_vs_dense': r['directional_accuracy'] - d['directional_accuracy'],
            'sortino_change_vs_dense': r['sortino_ratio'] - d['sortino_ratio'],
            'mdd_change_vs_dense': r['max_drawdown'] - d['max_drawdown'],
            'achieved_parameter_sparsity': r['achieved_parameter_sparsity'],
            'achieved_group_sparsity': r['achieved_group_sparsity'],
            'mse': r['mse'],
            'sortino_ratio': r['sortino_ratio'],
            'directional_accuracy': r['directional_accuracy'],
            'max_drawdown': r['max_drawdown'],
        })
    per_model = pd.DataFrame(rows)
    if per_model.empty:
        print('[cross_asset] no completed pruned rows with a matching Dense row found; nothing written.')
        return

    raw_dir = PROJECT_ROOT / 'outputs' / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    detail_path = raw_dir / 'cross_asset_per_model_deltas.csv'
    per_model.sort_values(['dataset', 'method', 'model']).to_csv(detail_path, index=False)
    print(f'[cross_asset] wrote {detail_path} ({len(per_model)} rows)')

    # Rank each method within (dataset, model) by MSE (1 = best/lowest MSE)
    # among the completed pruned methods for that model, for the avg-rank figure.
    per_model['mse_rank'] = per_model.groupby(['dataset', 'model'])['mse'].rank(method='average')

    agg = per_model.groupby(['dataset', 'method']).agg(
        n_models=('model', 'count'),
        mean_mse_rel_change_vs_dense=('mse_rel_change_vs_dense', 'mean'),
        mean_mae_abs_change_vs_dense=('mae_abs_change_vs_dense', 'mean'),
        mean_mae_rel_change_vs_dense=('mae_rel_change_vs_dense', 'mean'),
        mean_da_change_vs_dense=('da_change_vs_dense', 'mean'),
        mean_sortino_change_vs_dense=('sortino_change_vs_dense', 'mean'),
        mean_mdd_change_vs_dense=('mdd_change_vs_dense', 'mean'),
        mean_achieved_parameter_sparsity=('achieved_parameter_sparsity', 'mean'),
        mean_mse_rank=('mse_rank', 'mean'),
    ).reset_index()
    method_order = {m: i for i, m in enumerate(MAIN_METHODS)}
    agg['_order'] = agg['method'].map(method_order)
    agg = agg.sort_values(['dataset', '_order']).drop(columns='_order')
    summary_path = PROJECT_ROOT / 'outputs' / 'cross_asset_summary.csv'
    agg.to_csv(summary_path, index=False)
    print(f'[cross_asset] wrote {summary_path} ({len(agg)} rows)')


def build_efficiency(df: pd.DataFrame) -> None:
    out_dir = PROJECT_ROOT / 'outputs' / 'efficiency'
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = df[(df['status'] == 'completed') & (df['method'] != 'Dense')].copy()
    cols = [
        'dataset', 'model', 'method', 'pruning_rate', 'seed', 'device',
        'latency_ms', 'energy_kwh', 'co2_kg',
        'achieved_parameter_sparsity', 'achieved_group_sparsity',
    ]
    out = sub[cols].copy()
    for key, value in MEASUREMENT_CONFIG.items():
        out[key] = value
    out_path = out_dir / 'complete_efficiency_results.csv'
    out.sort_values(['dataset', 'model', 'method']).to_csv(out_path, index=False)
    n_missing = out['energy_kwh'].isna().sum()
    print(f'[efficiency] wrote {out_path} ({len(out)} rows, {n_missing} still missing energy_kwh)')
    if n_missing:
        missing_rows = out[out['energy_kwh'].isna()][['dataset', 'model', 'method']]
        print(f'[efficiency] still missing:\n{missing_rows.to_string(index=False)}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', choices=['ablation', 'cross_asset', 'efficiency', 'all'], default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pruning_rate', type=float, default=0.2)
    args = parser.parse_args()

    df = _load_main()
    if args.target in ('ablation', 'all'):
        build_ablation(df, seed=args.seed, rate=args.pruning_rate)
    if args.target in ('cross_asset', 'all'):
        build_cross_asset(df, seed=args.seed, rate=args.pruning_rate)
    if args.target in ('efficiency', 'all'):
        build_efficiency(df)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
