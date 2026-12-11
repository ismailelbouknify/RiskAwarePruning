#!/usr/bin/env python
"""Dataset-motivation figures and 20%-sparsity pruning-result figures.

Targets:
  data      target returns with high-volatility periods, normal vs stress return
            distribution, cumulative return and drawdown, feature-target correlations
            (from data/processed/; descriptive, full sample)
  results   metric changes versus Dense, MSE-Sortino trade-off, average method rank
            (from outputs/all_model_results_pruning.csv)

Writes PNG and PDF files under outputs/figures/{data,results}/{dataset}/.

Example:
    python scripts/plot_data_and_results.py --target all --datasets SP500 BTCUSD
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / 'src'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from riskaware_pruning.study import MODELS, warn_if_archived  # noqa: E402

TICKERS = {'SP500': '^GSPC', 'BTCUSD': 'BTC-USD'}
TARGET = 'target_log_return_h5'
VOL_WINDOW = 20
STRESS_QUANTILE = 0.80
METHODS = ['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']
MODEL_ORDER = [display for display, _ in MODELS]
METHOD_COLORS = {'Dense': '#52514e', 'Random': '#2a78d6', 'Magnitude': '#008300', 'LAMP': '#e87ba4',
                 'Taylor': '#eda100', 'RiskAwareTaylor': '#4a3aa7'}
#: metric -> lower is better
METRICS = {'mse': True, 'mae': True, 'directional_accuracy': False, 'sortino_ratio': False, 'max_drawdown': True}
PANELS = [('mse', 'ΔMSE (×10⁻⁴)', '{:+.2f}', 1e4), ('directional_accuracy', 'ΔDirectional Accuracy', '{:+.3f}', 1.0),
          ('sortino_ratio', 'ΔSortino Ratio', '{:+.3f}', 1.0), ('max_drawdown', 'ΔMax Drawdown', '{:+.3f}', 1.0)]
BLUE, GRAY, RED, INK = '#2a78d6', '#f0efec', '#e34948', '#52514e'

plt.rcParams.update({'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.size': 10.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e1e0d9', 'legend.frameon': False})


def save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out_dir / f'{stem}.{ext}')
    plt.close(fig)
    print(f'Wrote {out_dir / stem}.png/.pdf')


def plot_data(dataset: str, out_root: Path) -> None:
    path = PROJECT_ROOT / 'data' / 'processed' / f'yahoo_finance_daily_{TICKERS[dataset]}_processed.csv'
    if not path.exists():
        raise SystemExit(f'{path} not found; run scripts/preprocess_data.py first.')
    frame = pd.read_csv(path, parse_dates=['date']).sort_values('date').dropna(subset=[TARGET]).reset_index(drop=True)
    out, dates, returns = out_root / 'data' / dataset, frame['date'], frame[TARGET].astype(float)
    volatility = returns.rolling(VOL_WINDOW).std()
    stress = (volatility >= volatility.quantile(STRESS_QUANTILE)).to_numpy()

    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.plot(dates, returns, lw=0.7, color=BLUE)
    ax.axhline(0, color=INK, lw=1.0, ls='--')
    edges = np.flatnonzero(np.diff(np.r_[False, stress, False]))
    for start, end in zip(edges[::2], edges[1::2]):
        ax.axvspan(dates.iloc[start], dates.iloc[min(end, len(dates) - 1)], color=RED, alpha=0.14, lw=0)
    ax.set(xlabel='date', ylabel='5-day log return')
    ax.legend(handles=[Line2D([], [], color=BLUE, label='target return'),
                       Patch(color=RED, alpha=0.25, label=f'stress (rolling vol ≥ {STRESS_QUANTILE:.0%} pct.)')], loc='lower left')
    save(fig, out, 'returns_stress')

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bins = np.linspace(returns.min(), returns.max(), 70)
    for values, color, label in ((returns[~stress], BLUE, 'normal'), (returns[stress], RED, 'stress')):
        ax.hist(values, bins=bins, density=True, alpha=0.6, color=color, label=f'{label} (std={values.std():.4f}, min={values.min():.3f})')
    ax.axvline(0, color=INK, lw=1.0, ls='--')
    ax.set(xlabel='5-day log return', ylabel='density')
    ax.legend()
    save(fig, out, 'normal_vs_stress_distribution')

    # Illustrative only: the five-day targets overlap, so this is not a tradable P&L.
    growth = np.exp(returns.cumsum())
    drawdown = growth / growth.cummax() - 1
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True)
    axes[0].plot(dates, growth, lw=1.1, color='#008300')
    axes[0].set(ylabel='cumulative growth (x)', yscale='log')
    axes[1].fill_between(dates, drawdown, 0, color=RED, alpha=0.55, lw=0)
    axes[1].set(ylabel='drawdown', xlabel='date')
    axes[1].text(0.99, 0.05, f'max drawdown = {drawdown.min():.1%}', transform=axes[1].transAxes, ha='right', color=INK)
    save(fig, out, 'cumulative_return_drawdown')

    features = frame.select_dtypes('number').drop(columns=[TARGET])
    corr = features.corrwith(returns).dropna()
    corr = corr[corr.abs().sort_values().index].tail(15)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(corr) + 1.8))
    ax.barh(corr.index, corr.values, color=[BLUE if v > 0 else RED for v in corr])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel('Pearson correlation with target')
    save(fig, out, 'feature_target_correlations')


def plot_results(dataset: str, frame: pd.DataFrame, rate: float, seed: int, out_root: Path) -> None:
    data = frame[(frame['dataset'] == dataset) & (frame['seed'] == seed)]
    data = data[(data['method'] == 'Dense') | (np.isclose(data['pruning_rate'], rate) & data['method'].isin(METHODS))]
    if not set(METHODS) & set(data['method']) or 'Dense' not in set(data['method']):
        print(f'[results] {dataset}: no Dense/pruned rows at rate {rate:g}, seed {seed}; skipped.')
        return
    out = out_root / 'results' / dataset
    columns = ['Dense', *METHODS]
    models = [m for m in MODEL_ORDER if m in set(data['model'])]
    pivot = {m: data.pivot_table(index='model', columns='method', values=m).reindex(index=models, columns=columns) for m in METRICS}
    delta = {m: pivot[m][METHODS].sub(pivot[m]['Dense'], axis=0) for m in METRICS}

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), gridspec_kw={'hspace': 0.42, 'wspace': 0.58})
    for ax, (metric, title, fmt, scale) in zip(axes.flat, PANELS):
        values = delta[metric].to_numpy(dtype=float) * scale
        limit = np.nanmax(np.abs(values)) or 1.0
        colors = [BLUE, GRAY, RED] if METRICS[metric] else [RED, GRAY, BLUE]
        image = ax.imshow(np.ma.masked_invalid(values), cmap=LinearSegmentedColormap.from_list('div', colors),
                          vmin=-limit, vmax=limit, aspect='auto')
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, fmt.format(value) if np.isfinite(value) else 'n/a', ha='center', va='center', fontsize=8.6)
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=18, fontsize=9)
        ax.set_yticks(range(len(models)), models, fontsize=9)
        ax.set_title(f'{title} ({"negative" if METRICS[metric] else "positive"} = better)', fontsize=11, loc='left')
        ax.grid(False)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03).set_label('blue = better than Dense')
    save(fig, out, 'delta_heatmaps')

    relative_mse = 100 * delta['mse'].div(pivot['mse']['Dense'], axis=0)
    markers = dict(zip(MODEL_ORDER, 'os^DvPX'))
    fig, ax = plt.subplots(figsize=(8.4, 6))
    for model in models:
        for method in METHODS:
            ax.scatter(relative_mse.loc[model, method], delta['sortino_ratio'].loc[model, method], s=90, marker=markers[model],
                       color=METHOD_COLORS[method], edgecolor='black', linewidth=0.7)
    ax.axvline(0, color=INK, lw=1, ls='--')
    ax.axhline(0, color=INK, lw=1, ls='--')
    # Robust limit: 90th percentile of |x|; anything beyond is listed, not silently dropped.
    limit = max(30.0, float(np.nanpercentile(np.abs(relative_mse.to_numpy()), 90)))
    clipped = relative_mse.stack()
    clipped = clipped[clipped.abs() > limit]
    if len(clipped):
        ax.set_xlim(-limit, limit)
        ax.set_title('outside axis: ' + ', '.join(f'{m}/{a} {v:+.0f}%' for (a, m), v in clipped.items()), fontsize=8)
    ax.set(xlabel='relative MSE change vs Dense (%)', ylabel='Sortino ratio change vs Dense')
    ax.add_artist(ax.legend(handles=[Line2D([], [], marker='o', ls='', color=METHOD_COLORS[m], label=m) for m in METHODS],
                            loc='center left', bbox_to_anchor=(1.02, 0.75)))
    ax.legend(handles=[Line2D([], [], marker=markers[m], ls='', color=INK, label=m) for m in models],
              loc='center left', bbox_to_anchor=(1.02, 0.25))
    save(fig, out, 'mse_sortino_tradeoff')

    ranks = sum(pivot[m].rank(axis=1, ascending=low) for m, low in METRICS.items()) / len(METRICS)
    average = ranks.mean().sort_values()
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.barh(average.index, average.values, color=[METHOD_COLORS[m] for m in average.index])
    for i, value in enumerate(average.values):
        ax.text(value + 0.05, i, f'{value:.2f}', va='center')
    ax.invert_yaxis()
    ax.set_xlabel(f'average rank over {len(models)} models × {len(METRICS)} metrics (lower = better)')
    save(fig, out, 'average_rank')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', choices=['data', 'results', 'all'], default='all')
    parser.add_argument('--datasets', nargs='+', choices=list(TICKERS), default=list(TICKERS))
    parser.add_argument('--results_csv', type=Path, default=PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv')
    parser.add_argument('--pruning_rate', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=Path, default=PROJECT_ROOT / 'outputs' / 'figures')
    args = parser.parse_args()
    frame = None
    if args.target != 'data':
        if not args.results_csv.exists():
            raise SystemExit(f'{args.results_csv} not found; run run_pruning_from_checkpoints.py first.')
        frame = pd.read_csv(args.results_csv)
        warn_if_archived(frame, args.results_csv)
        for column in (*METRICS, 'pruning_rate', 'seed'):
            frame[column] = pd.to_numeric(frame[column], errors='coerce')
    for dataset in args.datasets:
        if args.target != 'results':
            plot_data(dataset, args.output_dir)
        if frame is not None:
            plot_results(dataset, frame, args.pruning_rate, args.seed, args.output_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
