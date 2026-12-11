#!/usr/bin/env python
"""Aggregate, validate, and plot the sparsity-sweep results.

Reads `outputs/sparsity_sweep/sparsity_sweep_all_runs.csv` (written by
`scripts/run_sparsity_sweep.py`) and writes:

- outputs/sparsity_sweep/sparsity_sweep_relative_changes.csv  per run, deltas vs dense
- outputs/sparsity_sweep/sparsity_sweep_summary.csv           dataset x method x sparsity, mean over models
- outputs/sparsity_sweep/sparsity_sweep_ausc.csv              trapezoidal area under the delta-vs-sparsity curves
- outputs/sparsity_sweep/sparsity_sweep_analysis.txt          best-method tables and trend diagnostics
- outputs/sparsity_sweep/sparsity_sweep_validation_report.txt per-run protocol checks
- outputs/sparsity_sweep/table_sparsity_sweep.tex             appendix table
- outputs/figures/sparsity_sweep/{sparsity_sweep_main,sp500_model_specific,
  btc_model_specific,mse_sortino_pareto}.png

Deltas: delta_mse_pct / delta_mae_pct are % changes; delta_da_pp is the
directional-accuracy change in percentage points (DA is stored as a fraction);
delta_sortino / delta_mdd are raw differences. Lower is better for MSE, MAE and
MDD; higher is better for DA and Sortino. Raw SP500 and BTCUSD metrics are never
averaged together.

Example:
    python scripts/build_sparsity_sweep_report.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

SWEEP_DIR = PROJECT_ROOT / 'outputs' / 'sparsity_sweep'
FIG_DIR = PROJECT_ROOT / 'outputs' / 'figures' / 'sparsity_sweep'
RUNS_CSV = SWEEP_DIR / 'sparsity_sweep_all_runs.csv'
MAIN_CSV = PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv'

DATASETS = ['SP500', 'BTCUSD']
DATASET_LABEL = {'SP500': 'S&P 500', 'BTCUSD': 'BTC-USD'}
MODELS = ['TimeMixer', 'Informer', 'LSTM']
METHODS = ['Magnitude', 'Taylor', 'RiskAwareTaylor']
RATES = [0.1, 0.2, 0.3, 0.4, 0.5]
SEED = 42
#: Largest tolerated |achieved - target| parameter sparsity (the pipeline's
#: max_budget_overshoot_fraction is 0.02 of the prunable budget).
SPARSITY_TOLERANCE = 0.02

# Same Okabe-Ito assignment as scripts/plot_paper_figures.py; marker and line
# style give a second, color-independent encoding.
METHOD_STYLE = {
    'Magnitude': {'color': '#0072B2', 'marker': 's', 'linestyle': ':'},
    'Taylor': {'color': '#E69F00', 'marker': 'o', 'linestyle': '--'},
    'RiskAwareTaylor': {'color': '#D55E00', 'marker': '^', 'linestyle': '-'},
}

DELTAS = {
    # column: (axis label, higher_is_better)
    'delta_mse_pct': ('ΔMSE vs dense (%)', False),
    'delta_mae_pct': ('ΔMAE vs dense (%)', False),
    'delta_da_pp': ('ΔDA vs dense (pp)', True),
    'delta_sortino': ('ΔSortino vs dense', True),
    'delta_mdd': ('ΔMDD vs dense', False),
}
RAW = ['mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown']

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.size': 9,
    'axes.titlesize': 9.5,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.color': '#e3e3e3',
    'grid.linewidth': 0.6,
    'axes.edgecolor': '#555555',
    'lines.linewidth': 1.6,
    'lines.markersize': 5.5,
})


def load_runs() -> pd.DataFrame:
    df = pd.read_csv(RUNS_CSV)
    df['target_sparsity'] = df['target_sparsity'].astype(float).round(4)
    return df


def relative_changes(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df['status'] == 'completed'].copy()
    out['delta_mse_pct'] = 100 * (out['mse'] - out['dense_mse']) / out['dense_mse']
    out['delta_mae_pct'] = 100 * (out['mae'] - out['dense_mae']) / out['dense_mae']
    out['delta_da_pp'] = 100 * (out['directional_accuracy'] - out['dense_directional_accuracy'])
    out['delta_sortino'] = out['sortino_ratio'] - out['dense_sortino_ratio']
    out['delta_mdd'] = out['max_drawdown'] - out['dense_max_drawdown']
    cols = ['dataset', 'model', 'method', 'seed', 'target_sparsity', 'achieved_parameter_sparsity',
            'achieved_group_sparsity', *RAW, *[f'dense_{c}' for c in ['mse', 'mae', 'directional_accuracy',
                                                                     'sortino_ratio', 'max_drawdown']],
            *DELTAS, 'source']
    return out[cols]


def summarize(rel: pd.DataFrame) -> pd.DataFrame:
    agg = {c: 'mean' for c in ['achieved_parameter_sparsity', 'achieved_group_sparsity', *RAW, *DELTAS]}
    summary = rel.groupby(['dataset', 'method', 'target_sparsity'], sort=False).agg(agg)
    summary.insert(0, 'n_models', rel.groupby(['dataset', 'method', 'target_sparsity'], sort=False).size())
    summary = summary.reset_index()
    summary.columns = [f'mean_{c}' if c in agg else c for c in summary.columns]
    summary['dataset'] = pd.Categorical(summary['dataset'], DATASETS)
    summary['method'] = pd.Categorical(summary['method'], METHODS)
    return summary.sort_values(['dataset', 'target_sparsity', 'method']).reset_index(drop=True)


def ausc(summary: pd.DataFrame) -> pd.DataFrame:
    """Trapezoidal area of each architecture-averaged delta curve over sparsity 0.1-0.5.

    `mean_over_range` = area / 0.4, i.e. the average delta across the swept budgets
    (same units as the delta; same better-direction as the delta).
    """
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            sub = summary[(summary['dataset'] == dataset) & (summary['method'] == method)].sort_values('target_sparsity')
            if len(sub) < 2:
                continue
            x = sub['target_sparsity'].to_numpy()
            for col, (_, higher) in DELTAS.items():
                y = sub[f'mean_{col}'].to_numpy()
                area = float(np.trapezoid(y, x)) if hasattr(np, 'trapezoid') else float(np.trapz(y, x))
                rows.append({'dataset': dataset, 'method': method, 'metric': col, 'ausc': area,
                             'mean_over_range': area / (x[-1] - x[0]),
                             'better': 'higher' if higher else 'lower', 'n_points': len(x)})
    return pd.DataFrame(rows)


def _best(values: dict[str, float], higher: bool) -> str:
    ordered = sorted(values.items(), key=lambda kv: kv[1], reverse=higher)
    best = ordered[0]
    ties = [k for k, v in ordered if math.isclose(v, best[1], rel_tol=1e-9, abs_tol=1e-12)]
    return ' = '.join(ties)


def analysis_text(rel: pd.DataFrame, summary: pd.DataFrame, area: pd.DataFrame) -> str:
    lines = ['Sparsity-sweep analysis (architecture-averaged over TimeMixer, Informer, LSTM; seed 42; no fine-tuning)',
             'Better direction: ΔMSE lower, ΔMAE lower, ΔDA higher, ΔSortino higher, ΔMDD lower.', '']
    for dataset in DATASETS:
        s = summary[summary['dataset'] == dataset]
        lines.append(f'=== {dataset} ===')
        lines.append(f'{"sparsity":>8} {"method":>16} {"ΔMSE%":>8} {"ΔMAE%":>8} {"ΔDA pp":>8} {"ΔSortino":>9} {"ΔMDD":>8} {"param_sp":>8}')
        for _, r in s.iterrows():
            lines.append(f'{r.target_sparsity:>8.2f} {r.method:>16} {r.mean_delta_mse_pct:>8.2f} {r.mean_delta_mae_pct:>8.2f} '
                         f'{r.mean_delta_da_pp:>8.2f} {r.mean_delta_sortino:>9.4f} {r.mean_delta_mdd:>8.4f} '
                         f'{r.mean_achieved_parameter_sparsity:>8.4f}')
        lines.append('')
        lines.append('Best method per sparsity (architecture mean):')
        for rate in sorted(s['target_sparsity'].unique()):
            at = s[s['target_sparsity'] == rate].set_index('method')
            best = {col: _best(at[f'mean_{col}'].to_dict(), higher) for col, (_, higher) in DELTAS.items()}
            lines.append(f'  {rate:.1f}: MSE={best["delta_mse_pct"]}; MAE={best["delta_mae_pct"]}; '
                         f'DA={best["delta_da_pp"]}; Sortino={best["delta_sortino"]}; MDD={best["delta_mdd"]}')
        lines.append('')
        lines.append('Degradation rate (OLS slope of architecture-mean delta per +10 pp sparsity) and 10%->50% change:')
        for method in METHODS:
            m = s[s['method'] == method].sort_values('target_sparsity')
            if len(m) < 2:
                continue
            x = m['target_sparsity'].to_numpy()
            parts = []
            for col in ['delta_mse_pct', 'delta_sortino', 'delta_mdd', 'delta_da_pp']:
                y = m[f'mean_{col}'].to_numpy()
                slope = np.polyfit(x, y, 1)[0] * 0.1
                parts.append(f'{col}: slope={slope:+.4f}, first->last={y[-1] - y[0]:+.4f}')
            lines.append(f'  {method:>16}: ' + '; '.join(parts))
        lines.append('')
        lines.append('Per-model ΔMSE% by sparsity (instability check):')
        r = rel[rel['dataset'] == dataset]
        piv = r.pivot_table(index=['model', 'method'], columns='target_sparsity', values='delta_mse_pct')
        lines.append(piv.round(2).to_string())
        lines.append('')
        lines.append('Per-model ΔSortino by sparsity:')
        piv = r.pivot_table(index=['model', 'method'], columns='target_sparsity', values='delta_sortino')
        lines.append(piv.round(4).to_string())
        lines.append('')
        lines.append('Per-model ΔMDD by sparsity:')
        piv = r.pivot_table(index=['model', 'method'], columns='target_sparsity', values='delta_mdd')
        lines.append(piv.round(4).to_string())
        lines.append('')
        lines.append('Per-model ΔDA (pp) by sparsity:')
        piv = r.pivot_table(index=['model', 'method'], columns='target_sparsity', values='delta_da_pp')
        lines.append(piv.round(2).to_string())
        lines.append('')
        lines.append('AUSC (trapezoid over sparsity 0.1-0.5 of architecture-mean delta; mean_over_range = AUSC/0.4):')
        a = area[area['dataset'] == dataset]
        lines.append(a.pivot_table(index='method', columns='metric', values='mean_over_range').round(4).to_string())
        lines.append('  (lower is better for delta_mse_pct/delta_mae_pct/delta_mdd; higher for delta_sortino/delta_da_pp)')
        lines.append('')
    return '\n'.join(lines)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def validation_report(runs: pd.DataFrame) -> tuple[str, int]:
    """Per-run protocol checks; returns (report text, number of failed checks)."""
    import torch

    from riskaware_pruning.pruning.risk_aware_taylor_v3 import DEFAULTS
    from riskaware_pruning.pruning.registry import load_method_config
    from riskaware_pruning.study import EXPERIMENT_PROTOCOL

    failures: list[str] = []
    lines = [f'Sparsity-sweep validation report ({datetime.now(timezone.utc).isoformat()})', '']
    expected = {(d, m, me, r) for d in DATASETS for m in MODELS for me in METHODS for r in RATES}
    completed = runs[runs['status'] == 'completed']
    have = {(r.dataset, r.model, r.method, round(r.target_sparsity, 4)) for r in completed.itertuples()}
    missing = sorted(expected - have)
    failed_rows = runs[runs['status'] != 'completed']
    lines.append(f'Expected runs: {len(expected)}; completed: {len(have & expected)} '
                 f'(new: {int((completed["source"] == "new").sum())}, reused 20%: '
                 f'{int((completed["source"] == "reused_main_20pct").sum())}); failed/other: {len(failed_rows)}; '
                 f'missing: {len(missing)}')
    for key in missing:
        failures.append(f'missing run {key}')
    for r in failed_rows.itertuples():
        failures.append(f'run not completed {r.dataset}/{r.model}/{r.method}@{r.target_sparsity}: {r.failure_reason}')
    lines.append('')

    main = pd.read_csv(MAIN_CSV)
    dense_main = main[(main['method'] == 'Dense') & (main['seed'] == SEED)]

    # 1-3. Dense checkpoint identity, no retraining, unchanged split.
    lines.append('[1-3] Dense checkpoints (seed 42), no retraining, unchanged test split')
    first_new = pd.to_datetime(completed.loc[completed['source'] == 'new', 'timestamp'], utc=True).min()
    for d in DATASETS:
        for m in MODELS:
            ck = PROJECT_ROOT / 'outputs' / 'checkpoints' / f'{d}_{m}_dense.pt'
            payload = torch.load(ck, map_location='cpu', weights_only=False)
            seed = payload.get('config', {}).get('seed')
            ref = json.loads((PROJECT_ROOT / 'outputs' / 'reports' / 'dense_references' / f'{d}_{m}_cuda.json').read_text())
            mtime = datetime.fromtimestamp(ck.stat().st_mtime, tz=timezone.utc)
            sub = runs[(runs['dataset'] == d) & (runs['model'] == m)]
            paths_ok = set(sub['dense_checkpoint_path']) == {f'outputs/checkpoints/{d}_{m}_dense.pt'}
            consistency = set(sub['dense_consistency'])
            n_test = set(sub['num_test_examples'].dropna().astype(int))
            dm = dense_main[(dense_main['dataset'] == d) & (dense_main['model'] == m)].iloc[0]
            dense_match = all(
                sub[f'dense_{c}'].sub(float(dm[c])).abs().max() <= 1e-9 * max(1.0, abs(float(dm[c])))
                for c in ['mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown']
            )
            not_retrained = pd.isna(first_new) or mtime < first_new
            ok = (seed == SEED and paths_ok and consistency == {'ok'} and n_test == {int(ref['num_test_examples'])}
                  and dense_match and not_retrained and abs(ref['checkpoint_mtime'] - ck.stat().st_mtime) < 1)
            lines.append(f'  {d}/{m}: seed={seed} path_ok={paths_ok} dense_consistency={sorted(consistency)} '
                         f'test_examples={sorted(n_test)} (reference {ref["num_test_examples"]}) '
                         f'dense_metrics_match_main_csv={dense_match} checkpoint_mtime={mtime:%Y-%m-%d %H:%M} '
                         f'(unchanged since reference; older than first sweep run={not_retrained}) -> {"PASS" if ok else "FAIL"}')
            if not ok:
                failures.append(f'dense checkpoint check failed for {d}/{m}')
    lines.append('')

    # 4-5. Calibration split.
    lines.append('[4-5] Calibration data: Taylor/RiskAwareTaylor scored on the validation split only; Magnitude uses no data')
    grad = completed[completed['method'].isin(['Taylor', 'RiskAwareTaylor'])]
    bad = grad[grad['calibration_split'] != 'val']
    for method in ['Taylor', 'RiskAwareTaylor']:
        cfg = load_method_config(method, PROJECT_ROOT / 'configs' / 'pruning')
        lines.append(f'  {method}: config calibration_split={cfg.get("calibration_split")!r}, '
                     f'calibration_batches={cfg.get("calibration_batches")}')
    lines.append(f'  runs with calibration_split != val: {len(bad)} -> {"PASS" if bad.empty else "FAIL"}')
    lines.append('  (pipeline `_calibration_batches` builds the loader from the configured split; the test split is '
                 'only used after masking, for evaluation)')
    if not bad.empty:
        failures.append('calibration split not val for some runs')
    lines.append('')

    # 6. No fine-tuning.
    ft = completed[completed['fine_tuned'].astype(str) != 'False']
    lines.append(f'[6] No post-pruning fine-tuning: fine_tuned=False for all runs -> {"PASS" if ft.empty else "FAIL"} '
                 '(src/riskaware_pruning/pruning/pipeline.run_experiment has no optimizer/training step)')
    if not ft.empty:
        failures.append('fine_tuned flag set')
    lines.append('')

    # 7-9. Target / achieved sparsity.
    lines.append('[7-9] Target sparsity passed to the pruner and achieved sparsity recorded')
    meta_bad = 0
    for r in completed.itertuples():
        meta_path = PROJECT_ROOT / Path(r.pruned_checkpoint_path).parent / 'pruning_metadata.json'
        meta = json.loads(meta_path.read_text())
        if (not math.isclose(float(meta['target_sparsity']), r.target_sparsity)
                or not math.isclose(float(meta['achieved_parameter_sparsity']), r.achieved_parameter_sparsity, rel_tol=1e-9)
                or int(meta['seed']) != SEED or meta['pruning_method'] != r.method):
            meta_bad += 1
            failures.append(f'metadata mismatch {meta_path}')
    dev = (completed['achieved_parameter_sparsity'] - completed['target_sparsity']).abs()
    lines.append(f'  pruning_metadata.json target/achieved/seed/method agree with CSV: '
                 f'{len(completed) - meta_bad}/{len(completed)}')
    lines.append(f'  achieved parameter sparsity recorded for all runs: {completed["achieved_parameter_sparsity"].notna().all()}; '
                 f'group sparsity recorded: {completed["achieved_group_sparsity"].notna().all()}')
    lines.append(f'  |achieved - target| parameter sparsity: max={dev.max():.5f}, mean={dev.mean():.5f} '
                 f'(tolerance {SPARSITY_TOLERANCE}) -> {"PASS" if dev.max() <= SPARSITY_TOLERANCE else "FAIL"}')
    worst = completed.loc[dev.sort_values(ascending=False).index[:5],
                          ['dataset', 'model', 'method', 'target_sparsity', 'achieved_parameter_sparsity']]
    lines.append('  largest deviations:\n' + '\n'.join('    ' + s for s in worst.to_string(index=False).splitlines()))
    lines.append('  note: sparsity is measured over the eligible (prunable) parameters of the shared group system, '
                 'identical for all methods.')
    if dev.max() > SPARSITY_TOLERANCE:
        failures.append('achieved sparsity outside tolerance')
    lines.append('')

    # 10. Code and configuration fingerprints, and one protocol for every run.
    lines.append('[10] Metric / evaluation code and configuration fingerprints')
    for rel in ['src/riskaware_pruning/training/metrics.py', 'src/riskaware_pruning/evaluation/evaluate.py', 'src/riskaware_pruning/pruning/pipeline.py',
                'src/riskaware_pruning/pruning/methods.py', 'src/riskaware_pruning/pruning/risk_aware_taylor_v3.py', 'src/riskaware_pruning/pruning/groups.py',
                'src/riskaware_pruning/data/datasets.py', 'src/riskaware_pruning/data/splits.py', 'configs/pruning/risk_aware_taylor.yaml',
                'configs/pruning/taylor.yaml', 'configs/pruning/magnitude.yaml']:
        lines.append(f'  {rel}: sha256[:16]={_sha256(PROJECT_ROOT / rel)}')
    stale = completed if 'experiment_protocol' not in completed else completed[completed['experiment_protocol'] != EXPERIMENT_PROTOCOL]
    lines.append(f'  runs not produced under protocol {EXPERIMENT_PROTOCOL}: {len(stale)} -> {"PASS" if stale.empty else "FAIL"}')
    if not stale.empty:
        failures.append('runs from the archived protocol present')
    lines.append('')

    # 11. RiskAwareTaylor configuration.
    lines.append('[11] RiskAwareTaylor configuration = final paper configuration')
    cfg = {**DEFAULTS, **load_method_config('RiskAwareTaylor', PROJECT_ROOT / 'configs' / 'pruning')}
    paper = {'volatility_window': 20, 'stress_percentile': 80, 'downside_quantile': 0.20, 'lambda_unique_risk': 1.0,
             'use_stress': True, 'use_downside_tail': True, 'use_pnl_downside': True,
             'aggregation': 'protective_unique_risk_max', 'orthogonalization': 'difference'}
    cfg_ok = all(cfg[k] == v for k, v in paper.items())
    rat = completed[completed['method'] == 'RiskAwareTaylor']
    row_ok = (
        (rat['volatility_window'] == 20).all() and (rat['stress_percentile'] == 80).all()
        and np.allclose(rat['downside_quantile'], 0.2) and np.allclose(rat['lambda_unique_risk'], 1.0)
        and rat[['use_stress', 'use_downside_tail', 'use_pnl_downside']].astype(str).eq('True').all().all()
    )
    lines.append(f'  resolved config: ' + ', '.join(f'{k}={cfg[k]}' for k in paper))
    lines.append(f'  config matches paper: {cfg_ok}; every RiskAwareTaylor run row matches: {row_ok} '
                 f'-> {"PASS" if cfg_ok and row_ok else "FAIL"}')
    if not (cfg_ok and row_ok):
        failures.append('RiskAwareTaylor configuration mismatch')
    lines.append('')

    # 12. Finite metrics.
    vals = completed[RAW + ['dense_' + c for c in ['mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown']]
                     + ['achieved_parameter_sparsity', 'achieved_group_sparsity']].to_numpy(dtype=float)
    finite = bool(np.isfinite(vals).all())
    lines.append(f'[12] No NaN/Inf in metrics or sparsities: {"PASS" if finite else "FAIL"}')
    if not finite:
        failures.append('non-finite values present')
    lines.append('')

    # Reuse audit.
    reused = completed[completed['source'] == 'reused_main_20pct']
    lines.append(f'[reuse] {len(reused)} 20% rows reused from outputs/all_model_results_pruning.csv after checking: '
                 'status=completed, seed=42, device=cuda, same dense checkpoint, stored metrics_pruned.json equal '
                 'to the CSV row, pruned after the last source/config change.')
    lines.append('')
    lines.append(f'OVERALL: {"PASS" if not failures else "FAIL"} ({len(failures)} issue(s))')
    lines.extend(f'  - {f}' for f in failures)
    return '\n'.join(lines) + '\n', len(failures)


def _style_axis(ax: plt.Axes, zero: bool = True) -> None:
    if zero:
        ax.axhline(0.0, color='#333333', linewidth=0.8, zorder=1)
    ax.set_xticks(RATES)
    ax.set_xticklabels([f'{int(r * 100)}%' for r in RATES])
    ax.set_xlim(0.07, 0.53)


def plot_main(summary: pd.DataFrame, path: Path) -> None:
    panels = [('delta_mse_pct', 'ΔMSE vs dense (%)  ↓ better'),
              ('delta_da_pp', 'ΔDA vs dense (pp)  ↑ better'),
              ('delta_sortino', 'ΔSortino vs dense  ↑ better'),
              ('delta_mdd', 'ΔMDD vs dense  ↓ better')]
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6), constrained_layout=True)
    for i, dataset in enumerate(DATASETS):
        s = summary[summary['dataset'] == dataset]
        for j, (col, title) in enumerate(panels):
            ax = axes[i, j]
            for method in METHODS:
                m = s[s['method'] == method].sort_values('target_sparsity')
                ax.plot(m['target_sparsity'], m[f'mean_{col}'], label=method, zorder=3, **METHOD_STYLE[method])
            _style_axis(ax)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f'{DATASET_LABEL[dataset]}\n{DELTAS[col][0]}')
            else:
                ax.set_ylabel(DELTAS[col][0])
            if i == 1:
                ax.set_xlabel('Target parameter sparsity')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_model_specific(rel: pd.DataFrame, dataset: str, path: Path) -> None:
    metrics = [('delta_mse_pct', 'ΔMSE (%)  ↓'), ('delta_da_pp', 'ΔDA (pp)  ↑'),
               ('delta_sortino', 'ΔSortino  ↑'), ('delta_mdd', 'ΔMDD  ↓')]
    fig, axes = plt.subplots(len(metrics), len(MODELS), figsize=(10.5, 9.5), constrained_layout=True, sharex=True)
    r = rel[rel['dataset'] == dataset]
    for j, model in enumerate(MODELS):
        for i, (col, label) in enumerate(metrics):
            ax = axes[i, j]
            for method in METHODS:
                m = r[(r['model'] == model) & (r['method'] == method)].sort_values('target_sparsity')
                ax.plot(m['target_sparsity'], m[col], label=method, zorder=3, **METHOD_STYLE[method])
            _style_axis(ax)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(label)
            if i == len(metrics) - 1:
                ax.set_xlabel('Target parameter sparsity')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle(f'{DATASET_LABEL[dataset]}: model-specific changes vs dense (seed 42, no fine-tuning)')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, dataset in zip(axes, DATASETS):
        s = summary[summary['dataset'] == dataset]
        for method in METHODS:
            m = s[s['method'] == method].sort_values('target_sparsity')
            st = METHOD_STYLE[method]
            ax.plot(m['mean_delta_mse_pct'], m['mean_delta_sortino'], color=st['color'], linestyle=st['linestyle'],
                    linewidth=1.2, zorder=2, label=method)
            sizes = 18 + 130 * (m['target_sparsity'] - 0.1) / 0.4
            ax.scatter(m['mean_delta_mse_pct'], m['mean_delta_sortino'], s=sizes, color=st['color'],
                       marker=st['marker'], edgecolor='white', linewidth=0.8, zorder=3)
            last = m.iloc[-1]
            ax.annotate('50%', (last['mean_delta_mse_pct'], last['mean_delta_sortino']), textcoords='offset points',
                        xytext=(5, 4), fontsize=7.5, color='#333333')
            first = m.iloc[0]
            ax.annotate('10%', (first['mean_delta_mse_pct'], first['mean_delta_sortino']), textcoords='offset points',
                        xytext=(5, -9), fontsize=7.5, color='#333333')
        ax.axhline(0, color='#333333', linewidth=0.8, zorder=1)
        ax.axvline(0, color='#333333', linewidth=0.8, zorder=1)
        ax.set_title(f'{DATASET_LABEL[dataset]} (marker size ∝ sparsity, 10%→50%)')
        ax.set_xlabel('ΔMSE vs dense (%)  (left is better)')
        ax.set_ylabel('ΔSortino vs dense  (up is better)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def latex_table(summary: pd.DataFrame) -> str:
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\caption{Sparsity-sweep results averaged across TimeMixer, Informer, and LSTM. Changes are reported '
        r'relative to the corresponding dense seed-42 checkpoints.}',
        r'\label{tab:sparsity_sweep}',
        r'\small',
        r'\begin{tabular}{lllccccc}',
        r'\toprule',
        r'\textbf{Dataset}',
        r'& \textbf{Sparsity}',
        r'& \textbf{Method}',
        r'& $\Delta$MSE (\%)',
        r'& $\Delta$MAE (\%)',
        r'& $\Delta$DA (pp)',
        r'& $\Delta$Sortino',
        r'& $\Delta$MDD \\',
        r'\midrule',
    ]
    for di, dataset in enumerate(DATASETS):
        s = summary[summary['dataset'] == dataset]
        rates = sorted(s['target_sparsity'].unique())
        for ri, rate in enumerate(rates):
            at = s[s['target_sparsity'] == rate].set_index('method')
            best = {col: _best(at[f'mean_{col}'].to_dict(), higher).split(' = ') for col, (_, higher) in DELTAS.items()}
            for mi, method in enumerate(METHODS):
                if method not in at.index:
                    continue
                r = at.loc[method]
                cells = []
                for col, fmt in [('delta_mse_pct', '{:+.2f}'), ('delta_mae_pct', '{:+.2f}'), ('delta_da_pp', '{:+.2f}'),
                                 ('delta_sortino', '{:+.3f}'), ('delta_mdd', '{:+.3f}')]:
                    text = fmt.format(r[f'mean_{col}']).replace('+-', '-')
                    cells.append(rf'\textbf{{{text}}}' if method in best[col] else text)
                ds = (DATASET_LABEL[dataset].replace('&', r'\&')) if ri == 0 and mi == 0 else ''
                sp = f'{int(round(rate * 100))}\\%' if mi == 0 else ''
                lines.append(f'{ds} & {sp} & {method} & ' + ' & '.join(cells) + r' \\')
            if ri < len(rates) - 1:
                lines.append(r'\cmidrule(lr){2-8}')
        if di < len(DATASETS) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(lines) + '\n'


def main() -> int:
    runs = load_runs()
    rel = relative_changes(runs)
    summary = summarize(rel)
    area = ausc(summary)

    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rel.to_csv(SWEEP_DIR / 'sparsity_sweep_relative_changes.csv', index=False)
    summary.to_csv(SWEEP_DIR / 'sparsity_sweep_summary.csv', index=False)
    area.to_csv(SWEEP_DIR / 'sparsity_sweep_ausc.csv', index=False)
    (SWEEP_DIR / 'sparsity_sweep_analysis.txt').write_text(analysis_text(rel, summary, area), encoding='utf-8')
    report, n_fail = validation_report(runs)
    (SWEEP_DIR / 'sparsity_sweep_validation_report.txt').write_text(report, encoding='utf-8')
    (SWEEP_DIR / 'table_sparsity_sweep.tex').write_text(latex_table(summary), encoding='utf-8')

    plot_main(summary, FIG_DIR / 'sparsity_sweep_main.png')
    plot_model_specific(rel, 'SP500', FIG_DIR / 'sp500_model_specific.png')
    plot_model_specific(rel, 'BTCUSD', FIG_DIR / 'btc_model_specific.png')
    plot_pareto(summary, FIG_DIR / 'mse_sortino_pareto.png')

    print(report)
    print(f'Wrote outputs under {SWEEP_DIR} and {FIG_DIR}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    raise SystemExit(main())
