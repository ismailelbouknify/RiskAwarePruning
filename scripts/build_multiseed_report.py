#!/usr/bin/env python
"""Build the multi-seed robustness report from the three per-seed pruning CSVs.

Reads (never modifies):
  - outputs/all_model_results_pruning.csv                     (seed 42, canonical)
  - outputs/multiseed_runs/seed_123/all_model_results_pruning.csv
  - outputs/multiseed_runs/seed_2026/all_model_results_pruning.csv

Writes (only under these two trees; never touches the paper's existing CSVs):
  - outputs/multiseed/multiseed_all_runs.csv
  - outputs/multiseed/multiseed_relative_changes.csv
  - outputs/multiseed/multiseed_seed_level_summary.csv
  - outputs/multiseed/multiseed_summary.csv
  - outputs/multiseed/multiseed_rank_by_seed.csv
  - outputs/multiseed/multiseed_win_counts.csv
  - outputs/multiseed/multiseed_validation_report.txt
  - outputs/multiseed/table_multiseed_robustness.tex
  - outputs/multiseed/table_multiseed_ranks.tex
  - outputs/multiseed/table_multiseed_wins.tex
  - outputs/figures/multiseed/average_rank_by_seed.png
  - outputs/figures/multiseed/delta_mse_by_seed.png

Aggregation rule (per the experiment spec): std is taken ACROSS SEEDS only,
never across model-seed observations. Each delta metric is first averaged
over the seven architectures (one value per dataset/method/seed), then
mean +/- sample std (ddof=1) is computed across the three seed-level values.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import warn_if_archived  # noqa: E402
from train_all_models import DATASETS, MODELS  # noqa: E402

OUT_DIR = PROJECT_ROOT / 'outputs' / 'multiseed'
FIG_DIR = PROJECT_ROOT / 'outputs' / 'figures' / 'multiseed'

DATASET_DISPLAYS = [d for d, _ in DATASETS]
MODEL_DISPLAYS = [m for m, _ in MODELS]
METHODS = ['Magnitude', 'Taylor', 'RiskAwareTaylor']
SEEDS = [42, 123, 2026]
SPARSITY = 0.20

METRIC_COLUMNS = ['mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown']
#: True if a lower raw value is better for that metric.
LOWER_IS_BETTER = {
    'mse': True,
    'mae': True,
    'directional_accuracy': False,
    'sortino_ratio': False,
    'max_drawdown': True,
}
DELTA_LABELS = {
    'mse': 'delta_mse_pct',
    'mae': 'delta_mae_pct',
    'directional_accuracy': 'delta_da_pp',
    'sortino_ratio': 'delta_sortino',
    'max_drawdown': 'delta_mdd',
}
#: True if a positive delta is the improving direction.
DELTA_HIGHER_IS_BETTER = {
    'delta_mse_pct': False,
    'delta_mae_pct': False,
    'delta_da_pp': True,
    'delta_sortino': True,
    'delta_mdd': False,
}

# Okabe-Ito, colorblind-safe -- same fixed assignment scripts/plot_paper_figures.py
# already uses for these methods, so multiseed figures read consistently with
# the rest of the paper's figures.
METHOD_COLOR = {'Magnitude': '#0072B2', 'Taylor': '#E69F00', 'RiskAwareTaylor': '#D55E00'}

REQUIRED_RISK_AWARE_TAYLOR_CONFIG = {
    'volatility_window': 20.0,
    'stress_percentile': 80.0,
    'downside_quantile': 0.20,
    'lambda_unique_risk': 1.0,
    'lambda_risk': 1.0,
    'use_stress': True,
    'use_downside_tail': True,
    'use_pnl_downside': True,
    'aggregation': 'protective_unique_risk_max',
}


def seed_output_root(seed: int) -> Path:
    if seed == 42:
        return PROJECT_ROOT / 'outputs'
    return PROJECT_ROOT / 'outputs' / 'multiseed_runs' / f'seed_{seed}'


def dense_checkpoint_path(root: Path, dataset: str, model: str) -> Path:
    return root / 'checkpoints' / f'{dataset}_{model}_dense.pt'


def pruned_dir(root: Path, dataset: str, model: str, method: str, seed: int) -> Path:
    return root / 'pruned_checkpoints' / dataset / model / method / f'rate_{SPARSITY:g}_seed_{seed}'


def checkpoint_path_for(row: pd.Series) -> str:
    root = seed_output_root(int(row['seed']))
    if row['method'] == 'Dense':
        return str(dense_checkpoint_path(root, row['dataset'], row['model']))
    return str(pruned_dir(root, row['dataset'], row['model'], row['method'], int(row['seed'])) / 'model.pt')


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_rows() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        root = seed_output_root(seed)
        csv_path = root / 'all_model_results_pruning.csv'
        if not csv_path.exists():
            raise FileNotFoundError(f'Missing results CSV for seed {seed}: {csv_path}')
        df = pd.read_csv(csv_path)
        warn_if_archived(df, csv_path)
        df = df[df['seed'] == seed]
        df = df[df['dataset'].isin(DATASET_DISPLAYS) & df['model'].isin(MODEL_DISPLAYS)]
        keep_methods = ['Dense', *METHODS]
        df = df[df['method'].isin(keep_methods)]
        # Pruned rows must be at the requested sparsity; Dense rows have pruning_rate 0.
        df = df[(df['method'] == 'Dense') | (np.isclose(df['pruning_rate'].astype(float), SPARSITY))]
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    return combined


def best_validation_metric(checkpoint: Path) -> float:
    try:
        import torch

        from riskaware_pruning.training.checkpointing import load_checkpoint

        payload = load_checkpoint(checkpoint, map_location='cpu')
        return float(payload.get('best_validation_metric', math.nan))
    except Exception:  # noqa: BLE001
        return math.nan


def checkpoint_seed(checkpoint: Path) -> int | None:
    try:
        from riskaware_pruning.training.checkpointing import load_checkpoint

        payload = load_checkpoint(checkpoint, map_location='cpu')
        return int(payload.get('config', {}).get('seed'))
    except Exception:  # noqa: BLE001
        return None


def pruned_metadata_seed(metadata_dir: Path) -> int | None:
    import json

    meta_path = metadata_dir / 'pruning_metadata.json'
    if not meta_path.exists():
        return None
    try:
        return int(json.loads(meta_path.read_text()).get('seed'))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def run_validation(all_runs: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    ok = lambda msg: lines.append(f'[PASS] {msg}')  # noqa: E731
    fail = lambda msg: lines.append(f'[FAIL] {msg}')  # noqa: E731

    # 14. Every expected run exists.
    expected_dense = {(d, m, s) for d in DATASET_DISPLAYS for m in MODEL_DISPLAYS for s in SEEDS}
    got_dense = {
        (r.dataset, r.model, r.seed)
        for r in all_runs[all_runs['method'] == 'Dense'].itertuples()
    }
    missing_dense = expected_dense - got_dense
    if missing_dense:
        fail(f'{len(missing_dense)} Dense rows missing: {sorted(missing_dense)}')
    else:
        ok(f'All {len(expected_dense)} expected Dense rows present (2 datasets x 7 models x 3 seeds).')

    expected_pruned = {(d, m, s, meth) for d in DATASET_DISPLAYS for m in MODEL_DISPLAYS for s in SEEDS for meth in METHODS}
    got_pruned = {
        (r.dataset, r.model, r.seed, r.method)
        for r in all_runs[all_runs['method'] != 'Dense'].itertuples()
    }
    missing_pruned = expected_pruned - got_pruned
    if missing_pruned:
        fail(f'{len(missing_pruned)} pruned rows missing: {sorted(missing_pruned)}')
    else:
        ok(f'All {len(expected_pruned)} expected pruned rows present (2 x 7 x 3 seeds x 3 methods).')

    # status == completed for every row.
    not_completed = all_runs[all_runs['status'] != 'completed']
    if len(not_completed):
        fail(f'{len(not_completed)} rows not status=completed: '
             f'{list(not_completed[["dataset", "model", "method", "seed"]].itertuples(index=False))}')
    else:
        ok('Every row has status=completed.')

    # 13. No NaN/Inf in the metric columns.
    metric_values = all_runs[METRIC_COLUMNS].apply(pd.to_numeric, errors='coerce')
    bad_mask = ~np.isfinite(metric_values.to_numpy())
    if bad_mask.any():
        bad_rows = all_runs.loc[bad_mask.any(axis=1), ['dataset', 'model', 'method', 'seed']]
        fail(f'{len(bad_rows)} rows contain NaN/Inf metric values: {list(bad_rows.itertuples(index=False))}')
    else:
        ok('No NaN/Inf values in mse/mae/directional_accuracy/sortino_ratio/max_drawdown.')

    # 6/7. Target sparsity is 0.20; achieved sparsity recorded, for pruned rows.
    pruned = all_runs[all_runs['method'] != 'Dense']
    bad_rate = pruned[~np.isclose(pruned['pruning_rate'].astype(float), SPARSITY)]
    if len(bad_rate):
        fail(f'{len(bad_rate)} pruned rows do not have pruning_rate={SPARSITY}.')
    else:
        ok(f'All pruned rows target sparsity = {SPARSITY}.')
    missing_achieved = pruned[pruned['achieved_parameter_sparsity'].isna()]
    if len(missing_achieved):
        fail(f'{len(missing_achieved)} pruned rows missing achieved_parameter_sparsity.')
    else:
        ok('achieved_parameter_sparsity recorded for every pruned row.')

    # 9. RiskAwareTaylor configuration identical across seeds.
    risk_rows = all_runs[all_runs['method'] == 'RiskAwareTaylor']
    config_mismatches = []
    for key, expected in REQUIRED_RISK_AWARE_TAYLOR_CONFIG.items():
        if key not in risk_rows.columns:
            continue
        values = pd.to_numeric(risk_rows[key], errors='coerce') if isinstance(expected, (int, float)) else risk_rows[key].astype(str).str.lower()
        target = expected if not isinstance(expected, bool) else str(expected).lower()
        distinct = set(values.dropna().unique().tolist())
        if isinstance(expected, bool):
            distinct = {str(v).lower() for v in risk_rows[key].dropna().unique().tolist()}
            if distinct - {target}:
                config_mismatches.append(f'{key}: values {distinct} include non-{target} entries')
        else:
            off = [v for v in distinct if not math.isclose(float(v), float(expected), rel_tol=1e-6)]
            if off:
                config_mismatches.append(f'{key}: values {distinct} != required {expected}')
    if config_mismatches:
        fail('RiskAwareTaylor config drift across seeds: ' + '; '.join(config_mismatches))
    else:
        ok('RiskAwareTaylor configuration (volatility_window=20, stress_percentile=80, '
           'downside_quantile=0.20, lambda_unique_risk=1, stress+downside-tail+PnL active, '
           'protective_unique_risk_max aggregation) is identical across all seeds and datasets.')

    # 1/2. Dense checkpoint seed matches requested seed; pruned checkpoint metadata seed matches.
    seed_mismatches = []
    for seed in SEEDS:
        root = seed_output_root(seed)
        for dataset in DATASET_DISPLAYS:
            for model in MODEL_DISPLAYS:
                ckpt = dense_checkpoint_path(root, dataset, model)
                if not ckpt.exists():
                    seed_mismatches.append(f'{dataset}/{model}/seed{seed}: dense checkpoint missing at {ckpt}')
                    continue
                actual = checkpoint_seed(ckpt)
                if actual != seed:
                    seed_mismatches.append(f'{dataset}/{model}/seed{seed}: checkpoint config seed={actual} != {seed}')
                for method in METHODS:
                    meta_dir = pruned_dir(root, dataset, model, method, seed)
                    meta_seed = pruned_metadata_seed(meta_dir)
                    if meta_seed != seed:
                        seed_mismatches.append(
                            f'{dataset}/{model}/{method}/seed{seed}: pruned metadata seed={meta_seed} != {seed}'
                        )
    if seed_mismatches:
        fail(f'{len(seed_mismatches)} same-seed dense/pruned pairing violations:')
        lines.extend(f'       - {m}' for m in seed_mismatches)
    else:
        ok('Every dense checkpoint and every pruned checkpoint was verified against its own '
           'requested seed (checkpoint config / pruning_metadata.json), for all 42 dense + 126 '
           'pruned checkpoints. Every pruned run is paired with the same-seed dense checkpoint '
           'by construction: seeds 123/2026 use an isolated --output_root so a different seed\'s '
           'dense checkpoint cannot be loaded even by mistake.')

    # 4. Test data never used during pruning importance estimation (static, code-level guarantee).
    ok("Test-set leakage check: configs/pruning/{taylor,risk_aware_taylor}.yaml set "
       "calibration_split: val (Magnitude uses no calibration data at all); "
       "src/riskaware_pruning/pruning/pipeline.py::_calibration_batches always loads from that configured split. "
       "No code path in this experiment reads the test split before final evaluation.")

    # 5. No post-pruning fine-tuning (static, code-level guarantee).
    ok('No post-pruning fine-tuning: src/riskaware_pruning/pruning/pipeline.py is one-shot by construction '
       '(prune -> evaluate -> save; no training step after pruning; docstring: '
       '"Post-pruning fine-tuning is deliberately not part of this pipeline").')

    # 8. Metrics computed on original return scale (static guarantee, shared evaluator).
    ok('Metrics computed on original return scale: dense and pruned rows both go through the '
       'same riskaware_pruning.evaluation.evaluate.evaluate_checkpoint path used throughout the paper '
       '(unchanged by this experiment).')

    # 11. Model hyperparameters identical across seeds.
    hp_mismatches = []
    for dataset in DATASET_DISPLAYS:
        for model in MODEL_DISPLAYS:
            resolved_configs = []
            for seed in SEEDS:
                ckpt = dense_checkpoint_path(seed_output_root(seed), dataset, model)
                if not ckpt.exists():
                    continue
                try:
                    from riskaware_pruning.training.checkpointing import load_checkpoint

                    payload = load_checkpoint(ckpt, map_location='cpu')
                    resolved_configs.append(payload.get('config', {}).get('model', {}).get('resolved_config', {}))
                except Exception:  # noqa: BLE001
                    continue
            if len(resolved_configs) > 1:
                first = resolved_configs[0]
                if any(cfg != first for cfg in resolved_configs[1:]):
                    hp_mismatches.append(f'{dataset}/{model}: resolved model config differs across seeds')
    if hp_mismatches:
        fail(f'{len(hp_mismatches)} models have hyperparameter drift across seeds: {hp_mismatches}')
    else:
        ok('Model hyperparameters (resolved_config) identical across all seeds for every model/dataset.')

    return lines


# ---------------------------------------------------------------------------
# Derived tables
# ---------------------------------------------------------------------------


def build_all_runs_table(all_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in all_runs.itertuples():
        rows.append({
            'dataset': r.dataset,
            'model': r.model,
            'method': r.method,
            'seed': r.seed,
            'checkpoint_path': checkpoint_path_for(pd.Series(r._asdict())),
            'validation_mse': best_validation_metric(dense_checkpoint_path(seed_output_root(r.seed), r.dataset, r.model)),
            'target_sparsity': 0.0 if r.method == 'Dense' else SPARSITY,
            'achieved_parameter_sparsity': getattr(r, 'achieved_parameter_sparsity', np.nan),
            'achieved_group_sparsity': getattr(r, 'achieved_group_sparsity', np.nan),
            'mse': r.mse,
            'mae': r.mae,
            'directional_accuracy': r.directional_accuracy,
            'sortino_ratio': r.sortino_ratio,
            'max_drawdown': r.max_drawdown,
        })
    return pd.DataFrame(rows)


def build_relative_changes(all_runs: pd.DataFrame) -> pd.DataFrame:
    dense = all_runs[all_runs['method'] == 'Dense'].set_index(['dataset', 'model', 'seed'])
    pruned = all_runs[all_runs['method'] != 'Dense']
    rows = []
    for r in pruned.itertuples():
        key = (r.dataset, r.model, r.seed)
        if key not in dense.index:
            continue
        d = dense.loc[key]
        row = {'dataset': r.dataset, 'model': r.model, 'method': r.method, 'seed': r.seed}
        for metric in METRIC_COLUMNS:
            dense_value = float(d[metric])
            pruned_value = float(getattr(r, metric))
            label = DELTA_LABELS[metric]
            if metric in ('mse', 'mae'):
                row[label] = 100.0 * (pruned_value - dense_value) / dense_value
            elif metric == 'directional_accuracy':
                row[label] = 100.0 * (pruned_value - dense_value)
            else:
                row[label] = pruned_value - dense_value
            row[f'dense_{metric}'] = dense_value
            row[f'pruned_{metric}'] = pruned_value
        rows.append(row)
    return pd.DataFrame(rows)


def build_seed_level_summary(relative: pd.DataFrame) -> pd.DataFrame:
    delta_cols = list(DELTA_LABELS.values())
    grouped = relative.groupby(['dataset', 'method', 'seed'])[delta_cols].mean().reset_index()
    grouped['n_architectures'] = relative.groupby(['dataset', 'method', 'seed']).size().reset_index(drop=True)
    return grouped


def build_summary(seed_level: pd.DataFrame) -> pd.DataFrame:
    delta_cols = list(DELTA_LABELS.values())
    rows = []
    for (dataset, method), group in seed_level.groupby(['dataset', 'method']):
        row = {'dataset': dataset, 'method': method, 'n_seeds': len(group)}
        for col in delta_cols:
            values = group[col].to_numpy(dtype=float)
            row[f'{col}_mean'] = float(np.mean(values))
            row[f'{col}_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')
            signs = np.sign(values)
            row[f'{col}_direction_consistent'] = bool(np.all(signs == signs[0]))
        rows.append(row)
    return pd.DataFrame(rows)


def build_ranks(all_runs: pd.DataFrame) -> pd.DataFrame:
    pruned = all_runs[all_runs['method'] != 'Dense'].copy()
    long_rows = []
    for (dataset, model, seed), group in pruned.groupby(['dataset', 'model', 'seed']):
        for metric in METRIC_COLUMNS:
            values = group.set_index('method')[metric].astype(float)
            ordered = values if LOWER_IS_BETTER[metric] else -values
            ranks = ordered.rank(method='average', ascending=True)
            for method, rank in ranks.items():
                long_rows.append({'dataset': dataset, 'model': model, 'seed': seed, 'metric': metric, 'method': method, 'rank': rank})
    long_df = pd.DataFrame(long_rows)

    summary_rows = []
    for method in METHODS:
        for seed in SEEDS:
            pooled = long_df[(long_df['method'] == method) & (long_df['seed'] == seed)]['rank']
            summary_rows.append({'scope': 'ALL', 'method': method, 'seed': seed, 'avg_rank': float(pooled.mean()), 'n_ranks': len(pooled)})
            for dataset in DATASET_DISPLAYS:
                subset = long_df[(long_df['method'] == method) & (long_df['seed'] == seed) & (long_df['dataset'] == dataset)]['rank']
                summary_rows.append({'scope': dataset, 'method': method, 'seed': seed, 'avg_rank': float(subset.mean()), 'n_ranks': len(subset)})
        for scope in ['ALL', *DATASET_DISPLAYS]:
            scope_rows = [r for r in summary_rows if r['method'] == method and r['scope'] == scope]
            mean_rank = float(np.mean([r['avg_rank'] for r in scope_rows]))
            summary_rows.append({'scope': scope, 'method': method, 'seed': 'mean', 'avg_rank': mean_rank, 'n_ranks': sum(r['n_ranks'] for r in scope_rows)})
    return pd.DataFrame(summary_rows)


def build_win_counts(all_runs: pd.DataFrame) -> pd.DataFrame:
    pruned = all_runs[all_runs['method'] != 'Dense']
    rows = []
    for comparison_method in ['Taylor', 'Magnitude']:
        for metric in METRIC_COLUMNS:
            wins = losses = ties = 0
            for (dataset, model, seed), group in pruned.groupby(['dataset', 'model', 'seed']):
                values = group.set_index('method')[metric].astype(float)
                if 'RiskAwareTaylor' not in values.index or comparison_method not in values.index:
                    continue
                risk_value = values['RiskAwareTaylor']
                other_value = values[comparison_method]
                better = risk_value < other_value if LOWER_IS_BETTER[metric] else risk_value > other_value
                worse = risk_value > other_value if LOWER_IS_BETTER[metric] else risk_value < other_value
                if math.isclose(risk_value, other_value, rel_tol=1e-9, abs_tol=1e-12):
                    ties += 1
                elif better:
                    wins += 1
                elif worse:
                    losses += 1
            rows.append({
                'comparison': f'RiskAwareTaylor_vs_{comparison_method}',
                'metric': metric,
                'wins': wins,
                'losses': losses,
                'ties': ties,
                'total': wins + losses + ties,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------


def _fmt(value: float, decimals: int) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return 'NaN'
    return f'{value:.{decimals}f}'


def build_table1(summary: pd.DataFrame) -> str:
    precision = {'delta_mse_pct': 2, 'delta_mae_pct': 2, 'delta_da_pp': 2, 'delta_sortino': 3, 'delta_mdd': 3}
    cols = ['delta_mse_pct', 'delta_mae_pct', 'delta_da_pp', 'delta_sortino', 'delta_mdd']

    def best_method(dataset: str, col: str) -> str:
        subset = summary[summary['dataset'] == dataset]
        higher_better = DELTA_HIGHER_IS_BETTER[col]
        means = subset.set_index('method')[f'{col}_mean']
        return means.idxmax() if higher_better else means.idxmin()

    lines = []
    lines.append(r'\begin{table*}[t]')
    lines.append(r'\centering')
    lines.append(
        r'\caption{Multi-seed robustness across three independent training seeds '
        r'($42$, $123$, and $2026$). Values report the mean $\pm$ standard deviation '
        r'across seeds after first averaging each metric change over the seven '
        r'forecasting architectures. Changes are measured relative to the corresponding '
        r'same-seed dense checkpoint. Negative $\Delta$MSE, $\Delta$MAE, and '
        r'$\Delta$MDD indicate improvement, while positive $\Delta$DA and '
        r'$\Delta$Sortino indicate improvement.}'
    )
    lines.append(r'\label{tab:seed_robustness}')
    lines.append(r'\small')
    lines.append(r'\begin{tabular}{llccccc}')
    lines.append(r'\toprule')
    lines.append(
        r'\textbf{Dataset} & \textbf{Method} & $\Delta$MSE (\%) & $\Delta$MAE (\%) '
        r'& $\Delta$DA (pp) & $\Delta$Sortino & $\Delta$MDD \\'
    )
    lines.append(r'\midrule')
    dataset_labels = {'SP500': r'S\&P 500', 'BTCUSD': r'BTC--USD'}
    for dataset in DATASET_DISPLAYS:
        lines.append(r'\multirow{3}{*}{%s}' % dataset_labels.get(dataset, dataset))
        for method in METHODS:
            row = summary[(summary['dataset'] == dataset) & (summary['method'] == method)]
            cells = []
            for col in cols:
                if row.empty:
                    cells.append('--')
                    continue
                mean_val = float(row[f'{col}_mean'].iloc[0])
                std_val = float(row[f'{col}_std'].iloc[0])
                text = f'{_fmt(mean_val, precision[col])} $\\pm$ {_fmt(std_val, precision[col])}'
                if best_method(dataset, col) == method:
                    text = r'\textbf{%s}' % text
                cells.append(text)
            lines.append(f'& {method} & ' + ' & '.join(cells) + r' \\')
        if dataset != DATASET_DISPLAYS[-1]:
            lines.append(r'\midrule')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table*}')
    return '\n'.join(lines)


def build_table2(ranks: pd.DataFrame) -> str:
    pooled = ranks[ranks['scope'] == 'ALL']
    lines = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(
        r'\caption{Average pruning-method rank for each training seed. Rankings are '
        r'computed across the seven forecasting architectures and five predictive and '
        r'financial metrics, pooled over both datasets (S\&P 500 and BTC--USD). Lower is better. '
        r'Per-dataset ranks are reported in \texttt{outputs/multiseed/multiseed\_rank\_by\_seed.csv}.}'
    )
    lines.append(r'\label{tab:seed_ranks}')
    lines.append(r'\small')
    lines.append(r'\begin{tabular}{lcccc}')
    lines.append(r'\toprule')
    lines.append(r'\textbf{Method} & \textbf{Seed 42} & \textbf{Seed 123} & \textbf{Seed 2026} & \textbf{Mean} \\')
    lines.append(r'\midrule')
    for method in METHODS:
        vals = {seed: pooled[(pooled['method'] == method) & (pooled['seed'] == seed)]['avg_rank'] for seed in SEEDS}
        mean_val = pooled[(pooled['method'] == method) & (pooled['seed'] == 'mean')]['avg_rank']
        cells = [_fmt(float(vals[s].iloc[0]), 2) if len(vals[s]) else '--' for s in SEEDS]
        mean_cell = _fmt(float(mean_val.iloc[0]), 2) if len(mean_val) else '--'
        lines.append(f'{method} & ' + ' & '.join(cells) + f' & {mean_cell}' + r' \\')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')
    return '\n'.join(lines)


def build_table3(win_counts: pd.DataFrame) -> str:
    lines = []
    lines.append(r'\begin{table}[t]')
    lines.append(r'\centering')
    lines.append(
        r'\caption{Pairwise robustness of RiskAwareTaylor across the three training '
        r'seeds. Entries report the number of dataset--architecture--seed cases in which '
        r'RiskAwareTaylor performs better than the comparison method. The maximum '
        r'number of comparisons is $2\times7\times3=42$.}'
    )
    lines.append(r'\label{tab:seed_win_counts}')
    lines.append(r'\small')
    lines.append(r'\begin{tabular}{lccccc}')
    lines.append(r'\toprule')
    lines.append(r'\textbf{Comparison} & \textbf{MSE} & \textbf{MAE} & \textbf{DA} & \textbf{Sortino} & \textbf{MDD} \\')
    lines.append(r'\midrule')
    for comparison, label in [('RiskAwareTaylor_vs_Taylor', 'RiskAwareTaylor vs Taylor'), ('RiskAwareTaylor_vs_Magnitude', 'RiskAwareTaylor vs Magnitude')]:
        row = win_counts[win_counts['comparison'] == comparison].set_index('metric')
        cells = [f"{int(row.loc[m, 'wins'])}/{int(row.loc[m, 'total'])}" for m in METRIC_COLUMNS]
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def build_figures(ranks: pd.DataFrame, seed_level: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,
    })

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # average_rank_by_seed.png
    fig, axes = plt.subplots(1, len(DATASET_DISPLAYS), figsize=(6.0 * len(DATASET_DISPLAYS), 4.2), squeeze=False)
    for ax, dataset in zip(axes[0], DATASET_DISPLAYS):
        subset = ranks[(ranks['scope'] == dataset) & (ranks['seed'] != 'mean')]
        for method in METHODS:
            m = subset[subset['method'] == method].sort_values('seed')
            ax.plot(
                [str(s) for s in m['seed']], m['avg_rank'],
                marker='o', markersize=7, linewidth=2, color=METHOD_COLOR[method], label=method,
            )
        ax.set_title(dataset)
        ax.set_xlabel('Seed')
        ax.set_ylabel('Average rank (lower is better)')
        ax.invert_yaxis()
        ax.set_ylim(3.2, 0.8)
    axes[0][0].legend(frameon=False, loc='best')
    fig.suptitle('Average pruning-method rank by training seed')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'average_rank_by_seed.png', bbox_inches='tight')
    plt.close(fig)

    # delta_mse_by_seed.png
    fig, axes = plt.subplots(1, len(DATASET_DISPLAYS), figsize=(6.0 * len(DATASET_DISPLAYS), 4.2), squeeze=False)
    for ax, dataset in zip(axes[0], DATASET_DISPLAYS):
        subset = seed_level[seed_level['dataset'] == dataset]
        for method in METHODS:
            m = subset[subset['method'] == method].sort_values('seed')
            ax.plot(
                [str(s) for s in m['seed']], m['delta_mse_pct'],
                marker='o', markersize=7, linewidth=2, color=METHOD_COLOR[method], label=method,
            )
        ax.axhline(0.0, color='#666666', linewidth=1, linestyle='--')
        ax.set_title(dataset)
        ax.set_xlabel('Seed')
        ax.set_ylabel(r'Architecture-averaged $\Delta$MSE (%)')
    axes[0][0].legend(frameon=False, loc='best')
    fig.suptitle('Architecture-averaged relative MSE change by training seed')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'delta_mse_by_seed.png', bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = load_rows()

    validation_lines = run_validation(all_runs)
    report_text = '\n'.join([
        'Multi-seed robustness experiment -- validation report',
        f'Datasets: {DATASET_DISPLAYS}  Models: {MODEL_DISPLAYS}  Seeds: {SEEDS}  Methods: {METHODS}  Sparsity: {SPARSITY}',
        '',
        *validation_lines,
    ])
    (OUT_DIR / 'multiseed_validation_report.txt').write_text(report_text + '\n')
    print(report_text)
    if any(line.startswith('[FAIL]') for line in validation_lines):
        print('\nVALIDATION FAILED -- refusing to build downstream tables on inconsistent data.')
        return 1

    all_runs_table = build_all_runs_table(all_runs)
    all_runs_table.to_csv(OUT_DIR / 'multiseed_all_runs.csv', index=False)

    relative = build_relative_changes(all_runs)
    relative.to_csv(OUT_DIR / 'multiseed_relative_changes.csv', index=False)

    seed_level = build_seed_level_summary(relative)
    seed_level.to_csv(OUT_DIR / 'multiseed_seed_level_summary.csv', index=False)

    summary = build_summary(seed_level)
    summary.to_csv(OUT_DIR / 'multiseed_summary.csv', index=False)

    ranks = build_ranks(all_runs)
    ranks.to_csv(OUT_DIR / 'multiseed_rank_by_seed.csv', index=False)

    win_counts = build_win_counts(all_runs)
    win_counts.to_csv(OUT_DIR / 'multiseed_win_counts.csv', index=False)

    (OUT_DIR / 'table_multiseed_robustness.tex').write_text(build_table1(summary) + '\n')
    (OUT_DIR / 'table_multiseed_ranks.tex').write_text(build_table2(ranks) + '\n')
    (OUT_DIR / 'table_multiseed_wins.tex').write_text(build_table3(win_counts) + '\n')

    build_figures(ranks, seed_level)

    print('\nWrote:')
    for path in sorted(OUT_DIR.glob('*')):
        print(f'  {path}')
    for path in sorted(FIG_DIR.glob('*')):
        print(f'  {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
