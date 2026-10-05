#!/usr/bin/env python
"""Aggregate and plot the WeightedRiskTaylor baseline + lambda-sensitivity results.

Reads every `result.json` / `dense.json` under
`outputs/weighted_risk_sensitivity/runs/` (written by
`scripts/run_weighted_risk_sensitivity.py`) and writes:

- outputs/weighted_risk_sensitivity/weighted_risk_all_runs.csv       per run, raw metrics + deltas vs dense
- outputs/weighted_risk_sensitivity/weighted_risk_lambda_summary.csv Experiment B, dataset x method x lambda
- outputs/weighted_risk_sensitivity/weighted_risk_baseline_summary.csv Experiment A, dataset x model x method (lambda = 1)
- outputs/figures/weighted_risk_sensitivity/{lambda_sensitivity_main,
  lambda_sensitivity_per_model_mse,lambda_sensitivity_per_model_sortino,
  baseline_lambda1}.png (main and baseline also as .pdf)

Deltas follow `scripts/build_sparsity_sweep_report.py`: delta_mse_pct is a %
change, delta_da_pp is in percentage points, delta_sortino / delta_mdd are raw
differences. Safe to run on partial results; missing cells are simply absent.

Example:
    python scripts/build_weighted_risk_report.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / 'outputs' / 'weighted_risk_sensitivity'
RUNS_ROOT = OUT_DIR / 'runs'
FIG_DIR = PROJECT_ROOT / 'outputs' / 'figures' / 'weighted_risk_sensitivity'

DATASETS = ['SP500', 'BTCUSD']
DATASET_LABEL = {'SP500': 'S&P 500', 'BTCUSD': 'BTC-USD'}
BROAD_MODELS = ['TimeMixer', 'TimesNet', 'Informer', 'MultiPatchFormer', 'TFT', 'StockMixer', 'LSTM']
SENSITIVITY_MODELS = ['TimeMixer', 'Informer', 'LSTM']
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
FORMULATIONS = ['WeightedRiskTaylor', 'RiskAwareTaylor']
METHODS = ['Taylor', *FORMULATIONS]

# Okabe-Ito, consistent with scripts/plot_paper_figures.py for Taylor and
# RiskAwareTaylor; marker and line style give a color-independent encoding.
METHOD_STYLE = {
    'Taylor': {'color': '#E69F00', 'marker': 'o', 'linestyle': '--'},
    'WeightedRiskTaylor': {'color': '#0072B2', 'marker': 's', 'linestyle': ':'},
    'RiskAwareTaylor': {'color': '#D55E00', 'marker': '^', 'linestyle': '-'},
}
METHOD_LABEL = {
    'Taylor': 'Taylor',
    'WeightedRiskTaylor': 'Weighted sum  $S_{pred} + \\lambda S_{risk}$',
    'RiskAwareTaylor': 'RiskAwareTaylor (unique-risk max)',
}

PANELS = [
    ('delta_mse_pct', 'ΔMSE vs dense (%)', '↓ better'),
    ('delta_da_pp', 'ΔDA vs dense (pp)', '↑ better'),
    ('delta_sortino', 'ΔSortino vs dense', '↑ better'),
    ('delta_mdd', 'ΔMDD vs dense', '↓ better'),
]
DELTA_COLS = [col for col, _, _ in PANELS]

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.size': 9,
    'axes.titlesize': 9.5,
    'axes.labelsize': 9,
    'legend.fontsize': 8.5,
    'axes.grid': True,
    'grid.color': '#e3e3e3',
    'grid.linewidth': 0.6,
    'axes.edgecolor': '#555555',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def load_runs() -> pd.DataFrame:
    """One row per completed pruning run, joined with its dense metrics."""
    rows = []
    for result_path in sorted(RUNS_ROOT.glob('*/*/seed_*/*/result.json')):
        record = json.loads(result_path.read_text(encoding='utf-8'))
        if record.get('status') != 'completed':
            continue
        dense_path = result_path.parent.parent / 'dense.json'
        if not dense_path.exists():
            continue
        dense = json.loads(dense_path.read_text(encoding='utf-8'))
        rows.append({
            'dataset': record['dataset'], 'model': record['model'], 'seed': record['seed'],
            'method': record['method'], 'lambda': record.get('lambda'),
            'mse': record['mse'], 'mae': record['mae'],
            'directional_accuracy': record['directional_accuracy'],
            'sortino_ratio': record['sortino_ratio'], 'max_drawdown': record['max_drawdown'],
            'achieved_parameter_sparsity': record['achieved_parameter_sparsity'],
            'dense_mse': dense['mse'], 'dense_directional_accuracy': dense['directional_accuracy'],
            'dense_sortino_ratio': dense['sortino_ratio'], 'dense_max_drawdown': dense['max_drawdown'],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['delta_mse_pct'] = 100.0 * (df['mse'] - df['dense_mse']) / df['dense_mse']
    df['delta_da_pp'] = 100.0 * (df['directional_accuracy'] - df['dense_directional_accuracy'])
    df['delta_sortino'] = df['sortino_ratio'] - df['dense_sortino_ratio']
    df['delta_mdd'] = df['max_drawdown'] - df['dense_max_drawdown']
    return df


def _mean_sem(group: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
    agg = group[DELTA_COLS].agg(['mean', 'std', 'count'])
    agg.columns = [f'{stat}_{col}' for col, stat in agg.columns]
    for col in DELTA_COLS:
        agg[f'sem_{col}'] = agg[f'std_{col}'] / np.sqrt(agg[f'count_{col}'])
    return agg.reset_index()


def lambda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Experiment B: mean +- s.e.m. over (model, seed) for the sensitivity models."""
    b = df[df['model'].isin(SENSITIVITY_MODELS) & df['method'].isin(FORMULATIONS)]
    return _mean_sem(b.groupby(['dataset', 'method', 'lambda']))


def taylor_summary(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    t = df[df['model'].isin(models) & (df['method'] == 'Taylor')]
    return _mean_sem(t.groupby(['dataset']))


def baseline_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Experiment A: Taylor and both formulations at lambda = 1, mean over seeds."""
    a = df[(df['method'] == 'Taylor') | (df['method'].isin(FORMULATIONS) & (df['lambda'] == 1.0))]
    return _mean_sem(a.groupby(['dataset', 'model', 'method']))


def _lambda_axis(ax: plt.Axes) -> None:
    ax.axhline(0.0, color='#333333', linewidth=0.8, zorder=1)
    ax.set_xticks(range(len(LAMBDAS)))
    ax.set_xticklabels([f'{lam:g}' for lam in LAMBDAS])
    ax.set_xlim(-0.3, len(LAMBDAS) - 0.7)


def _plot_lambda_lines(ax: plt.Axes, s: pd.DataFrame, col: str, band: bool) -> None:
    for method in FORMULATIONS:
        m = s[s['method'] == method].sort_values('lambda')
        if m.empty:
            continue
        x = [LAMBDAS.index(lam) for lam in m['lambda']]
        st = METHOD_STYLE[method]
        ax.plot(x, m[f'mean_{col}'], color=st['color'], linestyle=st['linestyle'], marker=st['marker'],
                markersize=5, linewidth=1.8, label=METHOD_LABEL[method], zorder=3)
        if band:
            sem = m[f'sem_{col}'].fillna(0.0)
            ax.fill_between(x, m[f'mean_{col}'] - sem, m[f'mean_{col}'] + sem, color=st['color'], alpha=0.12,
                            linewidth=0, zorder=2)


def _taylor_line(ax: plt.Axes, value: float) -> None:
    st = METHOD_STYLE['Taylor']
    ax.axhline(value, color=st['color'], linestyle=st['linestyle'], linewidth=1.5, label=METHOD_LABEL['Taylor'],
               zorder=2)


def plot_lambda_main(lam: pd.DataFrame, taylor: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.6), constrained_layout=True)
    for i, dataset in enumerate(DATASETS):
        s = lam[lam['dataset'] == dataset]
        t = taylor[taylor['dataset'] == dataset]
        for j, (col, label, better) in enumerate(PANELS):
            ax = axes[i, j]
            if not t.empty:
                _taylor_line(ax, float(t[f'mean_{col}'].iloc[0]))
            _plot_lambda_lines(ax, s, col, band=True)
            _lambda_axis(ax)
            if i == 0:
                ax.set_title(f'{label}  {better}')
            ax.set_ylabel(f'{DATASET_LABEL[dataset]}\n{label}' if j == 0 else label)
            if i == 1:
                ax.set_xlabel('λ (risk weight)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.suptitle('Mean over TimeMixer / Informer / LSTM and seeds {42, 123, 2026}; bands = ±1 s.e.m.; '
                 '20% parameter sparsity', fontsize=8, color='#555555', y=-0.02)
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_lambda_per_model(df: pd.DataFrame, col: str, path: Path) -> None:
    label, better = next((lab, bet) for c, lab, bet in PANELS if c == col)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4), constrained_layout=True, sharex=True)
    for i, dataset in enumerate(DATASETS):
        for j, model in enumerate(SENSITIVITY_MODELS):
            ax = axes[i, j]
            d = df[(df['dataset'] == dataset) & (df['model'] == model)]
            t = d[d['method'] == 'Taylor']
            if not t.empty:
                _taylor_line(ax, float(t[col].mean()))
            s = _mean_sem(d[d['method'].isin(FORMULATIONS)].groupby(['method', 'lambda'])) if not d.empty else d
            _plot_lambda_lines(ax, s, col, band=True)
            _lambda_axis(ax)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(f'{DATASET_LABEL[dataset]}\n{label}')
            if i == 1:
                ax.set_xlabel('λ (risk weight)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.suptitle(f'{label} ({better}); mean over seeds, bands = ±1 s.e.m.', fontsize=8, color='#555555', y=-0.02)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_baseline(base: pd.DataFrame, path: Path) -> None:
    """Experiment A dot plot: models on the y-axis, one dot per method, error bar = s.e.m. over seeds."""
    present = set(base['model'])
    models = [m for m in BROAD_MODELS if m in present]
    offsets = {'Taylor': -0.22, 'WeightedRiskTaylor': 0.0, 'RiskAwareTaylor': 0.22}
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 1.2 + 0.55 * len(models) * 2), constrained_layout=True,
                             sharey=True)
    for i, dataset in enumerate(DATASETS):
        s = base[base['dataset'] == dataset]
        for j, (col, label, better) in enumerate(PANELS):
            ax = axes[i, j]
            ax.axvline(0.0, color='#333333', linewidth=0.8, zorder=1)
            for method in METHODS:
                m = s[s['method'] == method].set_index('model').reindex(models)
                y = np.arange(len(models)) + offsets[method]
                st = METHOD_STYLE[method]
                ax.errorbar(m[f'mean_{col}'], y, xerr=m[f'sem_{col}'].fillna(0.0), fmt=st['marker'],
                            color=st['color'], markersize=5.5, elinewidth=1.0, capsize=0,
                            markeredgecolor='white', markeredgewidth=0.6,
                            label=METHOD_LABEL[method] if method != 'Taylor' else 'Taylor', zorder=3)
            ax.set_yticks(range(len(models)))
            ax.set_yticklabels(models)
            ax.grid(axis='y', visible=False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            if i == 0:
                ax.set_title(f'{label}  {better}')
            if j == 0:
                ax.set_ylabel(DATASET_LABEL[dataset])
    axes[0, 0].invert_yaxis()  # shared y: first model on top in every panel
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.suptitle('λ = 1, 20% parameter sparsity; dot = mean over seeds {42, 123, 2026}, bar = ±1 s.e.m.',
                 fontsize=8, color='#555555', y=-0.01)
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def main() -> int:
    df = load_runs()
    if df.empty:
        print(f'No completed runs under {RUNS_ROOT}')
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df.sort_values(['dataset', 'model', 'seed', 'method', 'lambda']).to_csv(
        OUT_DIR / 'weighted_risk_all_runs.csv', index=False)
    lam = lambda_summary(df)
    lam.to_csv(OUT_DIR / 'weighted_risk_lambda_summary.csv', index=False)
    base = baseline_summary(df)
    base.to_csv(OUT_DIR / 'weighted_risk_baseline_summary.csv', index=False)

    plot_lambda_main(lam, taylor_summary(df, SENSITIVITY_MODELS), FIG_DIR / 'lambda_sensitivity_main.png')
    plot_lambda_per_model(df, 'delta_mse_pct', FIG_DIR / 'lambda_sensitivity_per_model_mse.png')
    plot_lambda_per_model(df, 'delta_sortino', FIG_DIR / 'lambda_sensitivity_per_model_sortino.png')
    plot_baseline(base, FIG_DIR / 'baseline_lambda1.png')

    counts = df.groupby(['dataset', 'seed']).size()
    print(f'Completed runs: {len(df)}')
    print(counts.to_string())
    print(f'Wrote outputs under {OUT_DIR} and {FIG_DIR}')
    return 0


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    raise SystemExit(main())
