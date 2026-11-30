#!/usr/bin/env python
"""Publication-ready figures for the risk-component ablation and cross-asset
experiments, built from the CSVs `scripts/build_paper_aggregates.py` writes.

Color: fixed categorical order (never re-cycled per subset), colorblind-safe
Okabe-Ito hues, one hue per method/variant reused identically across every
figure so a color always means the same thing. One y-axis per panel (small
multiples instead of dual axes) for metrics on different scales.

Targets:
  ablation      outputs/figures/ablation/risk_component_ablation.png
  cross_asset   outputs/figures/cross_asset/avg_rank_by_method.png
                outputs/figures/cross_asset/riskaware_vs_taylor_deltas.png
                outputs/figures/cross_asset/mse_sortino_tradeoff.png

Example:
    python scripts/plot_paper_figures.py --target all
"""

from __future__ import annotations

import argparse
import sys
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

# Okabe-Ito, colorblind-safe; fixed assignment reused across every figure.
VARIANT_COLOR = {
    'StressOnly': '#0072B2',
    'DownsideOnly': '#009E73',
    'PnLOnly': '#E69F00',
    'Full': '#D55E00',
}
VARIANT_ORDER = ['StressOnly', 'DownsideOnly', 'PnLOnly', 'Full']

METHOD_COLOR = {
    'Random': '#999999',
    'Magnitude': '#0072B2',
    'LAMP': '#56B4E9',
    'Taylor': '#E69F00',
    'RiskAwareTaylor': '#D55E00',
}
METHOD_ORDER = ['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']

DATASET_MARKER = {'SP500': 'o', 'BTCUSD': '^'}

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


def plot_ablation() -> None:
    detail_path = PROJECT_ROOT / 'outputs' / 'ablation' / 'risk_component_ablation.csv'
    out_dir = PROJECT_ROOT / 'outputs' / 'figures' / 'ablation'
    out_dir.mkdir(parents=True, exist_ok=True)
    if not detail_path.exists():
        print(f'[ablation] {detail_path} missing; run scripts/build_paper_aggregates.py first.')
        return
    df = pd.read_csv(detail_path)
    if df.empty:
        print('[ablation] no rows to plot.')
        return

    metrics = [
        ('mse', 'MSE (lower better)'),
        ('directional_accuracy', 'Directional accuracy (higher better)'),
        ('sortino_ratio', 'Sortino ratio (higher better)'),
        ('max_drawdown', 'Max drawdown (lower better)'),
    ]
    models = sorted(df['model'].unique())
    fig, axes = plt.subplots(2, 2, figsize=(max(9, 1.1 * len(models)), 7.5))
    for ax, (metric, title) in zip(axes.flat, metrics):
        width = 0.8 / len(VARIANT_ORDER)
        x = np.arange(len(models))
        for i, variant in enumerate(VARIANT_ORDER):
            sub = df[df['variant'] == variant].set_index('model').reindex(models)
            ax.bar(
                x + (i - (len(VARIANT_ORDER) - 1) / 2) * width, sub[metric].values, width=width,
                label=variant, color=VARIANT_COLOR[variant],
                edgecolor='white', linewidth=0.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=35, ha='right', fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color='#444444', linewidth=0.6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(VARIANT_ORDER), bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.suptitle('RiskAwareTaylor risk-component ablation (SP500, 20% parameter-matched sparsity)', y=1.08, fontsize=12)
    fig.tight_layout()
    out_path = out_dir / 'risk_component_ablation.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[ablation] wrote {out_path}')

    # Relative-to-Full percentage-change summary (one panel, all 4 metrics).
    summary_path = PROJECT_ROOT / 'outputs' / 'ablation' / 'risk_component_ablation_summary.csv'
    if summary_path.exists():
        summary = pd.read_csv(summary_path).set_index('variant')
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        pct_metrics = [m for m, _ in metrics]
        variants = [v for v in VARIANT_ORDER if v != 'Full']
        width = 0.8 / len(pct_metrics)
        x = np.arange(len(variants))
        metric_colors = ['#0072B2', '#009E73', '#E69F00', '#D55E00']
        for i, metric in enumerate(pct_metrics):
            col = f'mean_pct_change_{metric}_vs_full'
            values = [summary.loc[v, col] if col in summary.columns else np.nan for v in variants]
            ax2.bar(x + (i - (len(pct_metrics) - 1) / 2) * width, values, width=width,
                    label=metric, color=metric_colors[i], edgecolor='white', linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(variants)
        ax2.axhline(0, color='#444444', linewidth=0.6)
        ax2.set_ylabel('% change vs Full RiskAwareTaylor')
        ax2.set_title('Component ablation: % change vs Full (mean across 7 SP500 models)')
        ax2.legend(loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.18), frameon=False, fontsize=8)
        fig2.tight_layout()
        out_path2 = out_dir / 'risk_component_ablation_relative_to_full.png'
        fig2.savefig(out_path2, bbox_inches='tight')
        plt.close(fig2)
        print(f'[ablation] wrote {out_path2}')


def plot_cross_asset() -> None:
    summary_path = PROJECT_ROOT / 'outputs' / 'cross_asset_summary.csv'
    detail_path = PROJECT_ROOT / 'outputs' / 'raw' / 'cross_asset_per_model_deltas.csv'
    out_dir = PROJECT_ROOT / 'outputs' / 'figures' / 'cross_asset'
    out_dir.mkdir(parents=True, exist_ok=True)
    if not summary_path.exists() or not detail_path.exists():
        print('[cross_asset] aggregate CSVs missing; run scripts/build_paper_aggregates.py first.')
        return
    summary = pd.read_csv(summary_path)
    detail = pd.read_csv(detail_path)
    if summary.empty:
        print('[cross_asset] no rows to plot.')
        return

    # (1) SP500 vs BTC average MSE-rank by method.
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    datasets = [d for d in ('SP500', 'BTCUSD') if d in summary['dataset'].unique()]
    width = 0.8 / max(len(datasets), 1)
    x = np.arange(len(METHOD_ORDER))
    dataset_hatch = {'SP500': None, 'BTCUSD': '//'}
    for i, dataset in enumerate(datasets):
        sub = summary[summary['dataset'] == dataset].set_index('method').reindex(METHOD_ORDER)
        ax.bar(
            x + (i - (len(datasets) - 1) / 2) * width, sub['mean_mse_rank'].values, width=width,
            label=dataset, color=[METHOD_COLOR[m] for m in METHOD_ORDER],
            hatch=dataset_hatch.get(dataset), edgecolor='white', linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(METHOD_ORDER, rotation=20, ha='right')
    ax.set_ylabel('Mean MSE rank (1 = best)')
    ax.set_title('Average rank by pruning method: SP500 vs BTC-USD')
    # Legend distinguishes dataset via hatch, not color (color = method).
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor='white', edgecolor='black', hatch=dataset_hatch.get(d), label=d) for d in datasets]
    ax.legend(handles=legend_handles, loc='upper right', frameon=False)
    fig.tight_layout()
    out_path = out_dir / 'avg_rank_by_method.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[cross_asset] wrote {out_path}')

    # (2) RiskAwareTaylor vs Taylor: change vs each model's own Dense row.
    metrics = [
        ('mse_rel_change_vs_dense', '% MSE change vs Dense'),
        ('da_change_vs_dense', 'DA change vs Dense (pp)'),
        ('sortino_change_vs_dense', 'Sortino change vs Dense'),
        ('mdd_change_vs_dense', 'MDD change vs Dense'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (metric, title) in zip(axes.flat, metrics):
        for dataset in datasets:
            for method, color in (('Taylor', METHOD_COLOR['Taylor']), ('RiskAwareTaylor', METHOD_COLOR['RiskAwareTaylor'])):
                sub = summary[(summary['dataset'] == dataset) & (summary['method'] == method)]
                if sub.empty or metric not in sub.columns:
                    continue
                value = sub[metric].iloc[0]
                value = value * 100 if metric == 'mse_rel_change_vs_dense' else value
                ax.scatter(
                    [f'{dataset}\n{method}'], [value], color=color, marker=DATASET_MARKER[dataset], s=90,
                    edgecolor='black', linewidth=0.5, zorder=3,
                )
        ax.axhline(0, color='#444444', linewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis='x', labelsize=8)
    fig.suptitle('RiskAwareTaylor vs Taylor: change relative to each model\'s own Dense checkpoint', y=1.03)
    fig.tight_layout()
    out_path = out_dir / 'riskaware_vs_taylor_deltas.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[cross_asset] wrote {out_path}')

    # (3) Cross-asset MSE vs Sortino trade-off. MSE is not comparable in raw
    # scale across SP500 and BTC-USD (different return volatility regimes),
    # so each dataset gets its own panel/x-axis rather than one shared axis.
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 5), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        for method in METHOD_ORDER:
            sub = detail[(detail['method'] == method) & (detail['dataset'] == dataset)]
            if sub.empty:
                continue
            ax.scatter(
                sub['mse'], sub['sortino_ratio'], color=METHOD_COLOR[method], marker=DATASET_MARKER[dataset],
                s=70, alpha=0.85, edgecolor='black', linewidth=0.3, label=method,
            )
        ax.set_xlabel(f'MSE on {dataset} (prediction error, lower better; not comparable across datasets)')
        ax.set_ylabel('Sortino ratio (financial, higher better)')
        ax.set_title(dataset)
    handles = [plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=METHOD_COLOR[m], markersize=8, label=m)
               for m in METHOD_ORDER]
    fig.legend(handles=handles, loc='upper center', ncol=len(METHOD_ORDER), bbox_to_anchor=(0.5, 1.06), frameon=False)
    fig.suptitle('Prediction vs finance trade-off, per dataset (each panel has its own MSE scale)', y=1.14)
    fig.tight_layout()
    out_path = out_dir / 'mse_sortino_tradeoff.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[cross_asset] wrote {out_path}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', choices=['ablation', 'cross_asset', 'all'], default='all')
    args = parser.parse_args()
    if args.target in ('ablation', 'all'):
        plot_ablation()
    if args.target in ('cross_asset', 'all'):
        plot_cross_asset()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
