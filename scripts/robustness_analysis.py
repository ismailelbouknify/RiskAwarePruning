#!/usr/bin/env python
"""Supplementary robustness and size-matched analysis: tables and figures.

Covers the robustness variants of RiskAwareTaylor, Taylor-Matched, the
size-matched dense models and stress-conditional differences. The primary
inference (circular block bootstrap with Romano-Wolf adjustment) is in
`prediction_loss_inference.py` and `financial_diagnostic_inference.py`; the
architecture-level tests here are not part of it.

Reads only the aligned predictions written by `scripts/collect_predictions.py`
(`outputs/statistical_analysis/predictions/{device}/`) and writes

    outputs/statistical_analysis/stats/run_metrics.csv       per run x subset (MSE, MAE, DA) + tranche financials
    outputs/statistical_analysis/stats/comparisons.csv       paired differences, MBB CIs, DM tests, Holm
    outputs/statistical_analysis/stats/mask_overlap.csv      zero-mask Jaccard between pruned checkpoints
    outputs/statistical_analysis/tables/*.{csv,tex,md}        publication tables
    outputs/statistical_analysis/figures/*.{pdf,png}          publication figures

Subsets (conditioning is evaluation-only; both thresholds are fixed on the
validation split and stored with the predictions, never test-period quantiles):
    all            every forecast origin common to all runs of the dataset
    high_vol       trailing 20-day volatility of one-step returns at the origin
                   >= its 80th percentile over the validation forecast origins
    downside_tail  realized 5-day return <= 20th percentile of the raw 5-day
                   validation returns

Inference (paired, same windows for both methods):
    - DM-HLN tests on squared, absolute and directional (0/1) loss over all
      windows, long-run variance with h-1 = 4 lags for the overlapping 5-step targets;
    - moving-block bootstrap (blocks of `--block_length` consecutive windows,
      >= 2h) percentile 95% CIs for every subset difference;
    - financial metrics (Sortino, CVaR 5%/10%, MDD) on the 5 non-overlapping
      tranches with within-tranche block resampling (`--tranche_block_length`
      holding periods);
    - `seed = pooled`: the per-window differential averaged over seeds 42/123/2026
      (same bootstrap indices), the headline test;
    - Holm adjustment across the dataset x model cells of each
      (comparison, metric, subset) family, on the pooled tests.

Usage:
    python scripts/robustness_analysis.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / 'src', PROJECT_ROOT / 'external' / 'Time-Series-Library'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.collect_predictions import ANALYSIS_ROOT, PREDICTIONS_DIR, SEEDS, checkpoint_path  # noqa: E402
from riskaware_pruning.evaluation.forecast_tests import (  # noqa: E402
    block_index_matrix,
    cvar_rows,
    diebold_mariano,
    holm,
    mdd_rows,
    sortino_rows,
    summarize_draws,
)
from riskaware_pruning.evaluation.regimes import (  # noqa: E402
    DOWNSIDE_THRESHOLD_KEY,
    VOL_THRESHOLD_KEY,
    align_runs,
    common_origins,
    regime_masks,
)
from riskaware_pruning.pruning.risk_aware_taylor_v3 import ROBUSTNESS_OVERRIDES  # noqa: E402
from train_all_models import DATASETS, MODELS  # noqa: E402

HORIZON = 5
SUBSETS = ('all', 'high_vol', 'downside_tail')
SUBSET_LABELS = {'all': 'All', 'high_vol': 'High vol.', 'downside_tail': 'Downside tail'}
POINT_METRICS = ('mse', 'mae', 'da')
FIN_METRICS = ('sortino', 'cvar_0.05', 'cvar_0.1', 'mdd', 'mean_return')
#: (method_a, method_b, family). Differences are a - b.
COMPARISONS: list[tuple[str, str, str]] = [
    ('RiskAwareTaylor', 'Taylor-Matched', 'matched'),
    ('RiskAwareTaylor', 'Taylor', 'baseline'),
    ('Taylor-Matched', 'Taylor', 'baseline'),
    ('RiskAwareTaylor', 'Dense', 'baseline'),
    ('Taylor-Matched', 'Dense', 'baseline'),
    ('RiskAwareTaylor', 'Small-Dense', 'train_small'),
    ('Taylor-Matched', 'Small-Dense', 'train_small'),
    ('Small-Dense', 'Dense', 'train_small'),
    *[(variant, 'RiskAwareTaylor', 'robustness') for variant in ROBUSTNESS_OVERRIDES],
    *[(variant, 'Taylor-Matched', 'robustness') for variant in ROBUSTNESS_OVERRIDES],
]
DATASET_ORDER = [d for d, _ in DATASETS]
MODEL_ORDER = [m for m, _ in MODELS]
# Validated categorical slots (dataviz reference palette, light surface).
COLORS = {'RiskAwareTaylor': '#2a78d6', 'Taylor-Matched': '#eb6834', 'Taylor': '#1baf7a', 'Small-Dense': '#eda100', 'Dense': '#52514e'}
LABELS = {'RiskAwareTaylor': 'RAT', 'Taylor-Matched': 'Taylor-Matched', 'Taylor': 'Taylor', 'Small-Dense': 'Size-matched', 'Dense': 'Dense'}


# ---------------------------------------------------------------- loading

def load_runs(device: str) -> dict[tuple[str, str, str, int], dict[str, np.ndarray]]:
    runs = {}
    root = PREDICTIONS_DIR / device
    for path in sorted(root.glob('*/*/*/seed_*.npz')):
        dataset, model, method = path.parts[-4:-1]
        seed = int(path.stem.split('_')[1])
        data = dict(np.load(path))
        runs[(dataset, model, method, seed)] = data
    # MultiPatchFormer has fewer test windows: score every run of a dataset on the shared origins.
    aligned = {}
    for dataset in {key[0] for key in runs}:
        subset = {key: run for key, run in runs.items() if key[0] == dataset}
        aligned.update(align_runs(subset, common_origins(run['origin_date'] for run in subset.values())))
    return {key: aligned[key] for key in runs}


def subset_masks(run: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = [key for key in (VOL_THRESHOLD_KEY, DOWNSIDE_THRESHOLD_KEY) if key not in run]
    if missing:
        raise ValueError(f'Predictions lack {missing}; rerun scripts/collect_predictions.py --overwrite.')
    masks = regime_masks(
        run['origin_rolling_vol_20'], run.get('realized_return', run['target']),
        float(run[VOL_THRESHOLD_KEY]), float(run[DOWNSIDE_THRESHOLD_KEY]),
    )
    return {'all': masks['full'], 'high_vol': masks['high_volatility'], 'downside_tail': masks['downside_tail']}


def window_losses(run: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    error = run['prediction'] - run['target']
    valid = run['target'] != 0
    correct = np.where(valid, (np.sign(run['prediction']) == np.sign(run['target'])).astype(float), np.nan)
    return {'mse': error ** 2, 'mae': np.abs(error), 'da': correct}


def strategy_returns(run: dict[str, np.ndarray]) -> np.ndarray:
    return np.sign(run['prediction']) * run['target']


def tranche_metric_rows(returns: np.ndarray, metric: str) -> np.ndarray:
    if metric == 'sortino':
        return sortino_rows(returns)
    if metric == 'mdd':
        return mdd_rows(returns)
    if metric == 'mean_return':
        return returns.mean(axis=-1)
    return cvar_rows(returns, float(metric.split('_')[1]))


# ---------------------------------------------------------------- metrics

def masked_mean_rows(values: np.ndarray, mask: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Row-wise mean of values[index] over mask[index] & finite (index: draws x n)."""
    v, m = values[index], mask[index] & np.isfinite(values[index])
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(m, v, 0.0).sum(axis=1) / m.sum(axis=1)


def run_metrics(runs: dict, masks: dict) -> pd.DataFrame:
    rows = []
    for (dataset, model, method, seed), run in runs.items():
        losses = window_losses(run)
        returns = strategy_returns(run)
        base = {'dataset': dataset, 'model': model, 'method': method, 'seed': seed}
        for subset, mask in masks[dataset].items():
            row = {**base, 'subset': subset, 'n': int(mask.sum())}
            for name, values in losses.items():
                ok = mask & np.isfinite(values)
                row[name] = float(values[ok].mean())
            rows.append(row)
        tranches = [returns[offset::HORIZON] for offset in range(HORIZON)]
        fin = {**base, 'subset': 'tranche_financial', 'n': int(returns.size)}
        for metric in FIN_METRICS:
            fin[metric] = float(np.nanmean([tranche_metric_rows(t[None, :], metric)[0] for t in tranches]))
        rows.append(fin)
    return pd.DataFrame(rows)


def compare(runs: dict, masks: dict, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    index_cache: dict[tuple[str, int], np.ndarray] = {}

    def indices(n: int, block: int) -> np.ndarray:
        key = (n, block)
        if key not in index_cache:
            index_cache[key] = block_index_matrix(n, block, args.bootstrap_samples, args.bootstrap_seed + n + 1000 * block)
        return index_cache[key]

    cells = sorted({(d, m) for d, m, _, _ in runs}, key=lambda c: (DATASET_ORDER.index(c[0]), MODEL_ORDER.index(c[1])))
    for a, b, family in COMPARISONS:
        for dataset, model in cells:
            seeds = [s for s in args.seeds if (dataset, model, a, s) in runs and (dataset, model, b, s) in runs]
            if not seeds:
                continue
            groups: list[tuple[str, list[int]]] = [(str(s), [s]) for s in seeds]
            if len(seeds) == len(args.seeds):
                groups.append(('pooled', seeds))
            for label, group in groups:
                ra = [runs[(dataset, model, a, s)] for s in group]
                rb = [runs[(dataset, model, b, s)] for s in group]
                for x, y in zip(ra, rb):
                    if not np.array_equal(x['origin_date'], y['origin_date']):
                        raise ValueError(f'{dataset}/{model}: {a} and {b} windows differ.')
                base = {'family': family, 'method_a': a, 'method_b': b, 'dataset': dataset, 'model': model, 'seed': label, 'n_seeds': len(group)}
                la = [window_losses(r) for r in ra]
                lb = [window_losses(r) for r in rb]
                n = ra[0]['target'].size
                index = indices(n, args.block_length)
                for metric in POINT_METRICS:
                    va = np.mean([l[metric] for l in la], axis=0)
                    vb = np.mean([l[metric] for l in lb], axis=0)
                    diff = va - vb
                    finite = np.isfinite(diff)  # DA excludes zero-return windows
                    # DM on losses; for DA the loss is the 0/1 direction error 1 - correct.
                    loss_a, loss_b = (1 - va, 1 - vb) if metric == 'da' else (va, vb)
                    dm = diebold_mariano(loss_a[finite], loss_b[finite], HORIZON)
                    for subset in SUBSETS:
                        mask = masks[dataset][subset]
                        ok = mask & np.isfinite(diff)
                        summary = summarize_draws(masked_mean_rows(diff, mask, index))
                        row = {**base, 'subset': subset, 'metric': metric, 'n': int(ok.sum()),
                               'a_value': float(va[ok].mean()), 'b_value': float(vb[ok].mean()), **summary}
                        row['rel_diff'] = row['estimate'] / row['b_value'] if metric != 'da' and row['b_value'] else math.nan
                        if subset == 'all':
                            row.update({'dm_stat': dm['dm_stat'], 'dm_p': dm['p_value'], 'dm_kernel': dm['lrv_kernel']})
                        rows.append(row)
                # Financial metrics on non-overlapping tranches.
                sa = [strategy_returns(r) for r in ra]
                sb = [strategy_returns(r) for r in rb]
                tranche_ids = [np.arange(offset, n, HORIZON) for offset in range(HORIZON)]
                for metric in FIN_METRICS:
                    per_tranche, a_vals, b_vals = [], [], []
                    for ids in tranche_ids:
                        t_index = indices(ids.size, args.tranche_block_length)
                        diffs = []
                        for xa, xb in zip(sa, sb):
                            ma = tranche_metric_rows(xa[ids][t_index], metric)
                            mb = tranche_metric_rows(xb[ids][t_index], metric)
                            diffs.append(ma - mb)
                            a_vals.append(ma[0])
                            b_vals.append(mb[0])
                        per_tranche.append(np.mean(diffs, axis=0))
                    summary = summarize_draws(np.nanmean(np.stack(per_tranche), axis=0))
                    rows.append({**base, 'subset': 'tranche_financial', 'metric': metric, 'n': n,
                                 'a_value': float(np.nanmean(a_vals)), 'b_value': float(np.nanmean(b_vals)), **summary})
    frame = pd.DataFrame(rows)
    frame['p_primary'] = frame['dm_p'].where(frame['dm_p'].notna(), frame['boot_p']) if 'dm_p' in frame else frame['boot_p']
    frame['holm_p'] = np.nan
    pooled = frame['seed'] == 'pooled'
    for _, group in frame[pooled].groupby(['method_a', 'method_b', 'metric', 'subset']):
        frame.loc[group.index, 'holm_p'] = holm(group['p_primary'].tolist())
    return frame


def mask_overlap(args: argparse.Namespace, runs: dict) -> pd.DataFrame:
    """Element-level Jaccard of zeroed parameters between two pruned checkpoints."""
    import torch

    pairs = [('RiskAwareTaylor', 'Taylor-Matched'), ('RiskAwareTaylor', 'Taylor'), ('Taylor-Matched', 'Taylor'),
             *[(v, 'RiskAwareTaylor') for v in ROBUSTNESS_OVERRIDES]]
    cache: dict[Path, dict[str, torch.Tensor]] = {}

    def zeros(path: Path) -> dict[str, torch.Tensor]:
        if path not in cache:
            state = torch.load(path, map_location='cpu', weights_only=False)['model_state_dict']
            cache.clear()  # keep memory bounded (TFT checkpoints are large)
            cache[path] = {k: v == 0 for k, v in state.items() if v.is_floating_point() and v.dim() >= 1}
        return cache[path]

    rows = []
    cells = sorted({(d, m, s) for d, m, _, s in runs})
    for dataset, model, seed in cells:
        for a, b in pairs:
            pa, pb = checkpoint_path(a, dataset, model, seed), checkpoint_path(b, dataset, model, seed)
            if not (pa.exists() and pb.exists()):
                continue
            za = {k: v.clone() for k, v in zeros(pa).items()}
            zb = zeros(pb)
            inter = sum(int((za[k] & zb[k]).sum()) for k in za if k in zb)
            union = sum(int((za[k] | zb[k]).sum()) for k in za if k in zb)
            rows.append({'dataset': dataset, 'model': model, 'seed': seed, 'method_a': a, 'method_b': b,
                         'zero_jaccard': inter / union if union else math.nan, 'identical_mask': inter == union})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables

def stars(p: float) -> str:
    if not math.isfinite(p):
        return ''
    return '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.10 else ''


def write_table(frame: pd.DataFrame, name: str, caption: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f'{name}.csv', index=False)
    cols = list(frame.columns)
    escape = lambda s: str(s).replace('%', r'\%').replace('_', r'\_').replace('&', r'\&')  # noqa: E731
    lines = [r'\begin{table}[t]', r'\centering', r'\scriptsize', f'\\caption{{{caption}}}', f'\\label{{tab:{name}}}',
             r'\begin{tabular}{' + 'l' * 2 + 'r' * (len(cols) - 2) + '}', r'\toprule', ' & '.join(escape(c) for c in cols) + r' \\', r'\midrule']
    previous = None
    for _, row in frame.iterrows():
        if previous is not None and row.iloc[0] != previous:
            lines.append(r'\midrule')
        previous = row.iloc[0]
        lines.append(' & '.join(escape(v) for v in row.tolist()) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (out_dir / f'{name}.tex').write_text('\n'.join(lines) + '\n')
    md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    md += ['| ' + ' | '.join(str(v) for v in row.tolist()) + ' |' for _, row in frame.iterrows()]
    (out_dir / f'{name}.md').write_text(f'**{caption}**\n\n' + '\n'.join(md) + '\n')


def fmt_ci(row: pd.Series, scale: float = 1.0, digits: int = 2) -> str:
    return f"{row['estimate'] * scale:+.{digits}f} [{row['ci_low'] * scale:+.{digits}f}, {row['ci_high'] * scale:+.{digits}f}]"


def pooled(comparisons: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return comparisons[(comparisons.method_a == a) & (comparisons.method_b == b) & (comparisons.seed == 'pooled')]


def matched_tables(comparisons: pd.DataFrame, overlap: pd.DataFrame, out: Path) -> None:
    sel = pooled(comparisons, 'RiskAwareTaylor', 'Taylor-Matched')
    if sel.empty:
        return
    rows = []
    for (dataset, model), g in sel.groupby(['dataset', 'model'], sort=False):
        get = lambda metric, subset='all': g[(g.metric == metric) & (g.subset == subset)].iloc[0]  # noqa: E731
        jac = overlap[(overlap.dataset == dataset) & (overlap.model == model) & (overlap.method_a == 'RiskAwareTaylor') & (overlap.method_b == 'Taylor-Matched')]['zero_jaccard'].mean() if not overlap.empty else math.nan
        mse, mae, da = get('mse'), get('mae'), get('da')
        rows.append({
            'Dataset': dataset, 'Model': model, 'Mask Jaccard': f'{jac:.3f}',
            'MSE TM (e-4)': f"{mse['b_value'] * 1e4:.3f}", 'MSE RAT (e-4)': f"{mse['a_value'] * 1e4:.3f}",
            'dMSE % (DM p)': f"{100 * mse['rel_diff']:+.2f} ({mse['dm_p']:.3f}){stars(mse['holm_p'])}",
            'dMAE % (DM p)': f"{100 * mae['rel_diff']:+.2f} ({mae['dm_p']:.3f}){stars(mae['holm_p'])}",
            'DA TM': f"{100 * da['b_value']:.1f}", 'DA RAT': f"{100 * da['a_value']:.1f}",
            'dDA pp (DM p)': f"{100 * da['estimate']:+.2f} ({da['dm_p']:.3f}){stars(da['holm_p'])}",
        })
    write_table(pd.DataFrame(rows), 'tab_matched_taylor_predictive',
                'RiskAwareTaylor (RAT) vs the matched Taylor baseline (same checkpoints, up to 32 validation calibration batches, '
                'abs-Taylor rank importance, parameter-matched 20\\% budget). Seed-pooled differences RAT$-$TM; DM-HLN p-values with '
                '$h-1=4$ lags; stars: Holm-adjusted over 14 cells (* 10\\%, ** 5\\%, *** 1\\%).', out)
    rows = []
    for (dataset, model), g in sel.groupby(['dataset', 'model'], sort=False):
        get = lambda metric: g[(g.metric == metric) & (g.subset == 'tranche_financial')].iloc[0]  # noqa: E731
        so, cv, md = get('sortino'), get('cvar_0.1'), get('mdd')
        rows.append({
            'Dataset': dataset, 'Model': model,
            'Sortino TM': f"{so['b_value']:.3f}", 'Sortino RAT': f"{so['a_value']:.3f}", 'dSortino [95% CI]': fmt_ci(so, 1, 3) + stars(so['holm_p']),
            'CVaR10 TM %': f"{100 * cv['b_value']:.2f}", 'dCVaR10 pp [95% CI]': fmt_ci(cv, 100) + stars(cv['holm_p']),
            'MDD TM %': f"{100 * md['b_value']:.1f}", 'dMDD pp [95% CI]': fmt_ci(md, 100, 1) + stars(md['holm_p']),
        })
    write_table(pd.DataFrame(rows), 'tab_matched_taylor_financial',
                'Financial metrics of the sign strategy on the five non-overlapping 5-day tranches (tranche mean), RAT vs Taylor-Matched, '
                'seed-pooled; 95\\% CIs from paired within-tranche moving-block bootstrap; lower CVaR/MDD is better.', out)


def stress_table(comparisons: pd.DataFrame, out: Path) -> None:
    rows = []
    for a, b in (('RiskAwareTaylor', 'Taylor-Matched'), ('RiskAwareTaylor', 'Taylor'), ('RiskAwareTaylor', 'Dense')):
        sel = pooled(comparisons, a, b)
        for (dataset, model), g in sel.groupby(['dataset', 'model'], sort=False):
            row = {'Comparison': f'{LABELS[a]} - {LABELS[b]}', 'Dataset': dataset, 'Model': model}
            for subset in SUBSETS:
                mse = g[(g.metric == 'mse') & (g.subset == subset)].iloc[0]
                da = g[(g.metric == 'da') & (g.subset == subset)].iloc[0]
                row[f'{SUBSET_LABELS[subset]} n'] = int(mse['n'])
                row[f'{SUBSET_LABELS[subset]} dMSE %'] = f"{100 * mse['rel_diff']:+.2f}{stars(mse['boot_p'])}"
                row[f'{SUBSET_LABELS[subset]} dDA pp'] = f"{100 * da['estimate']:+.1f}{stars(da['boot_p'])}"
            rows.append(row)
    if rows:
        write_table(pd.DataFrame(rows), 'tab_stress_conditional',
                    'Stress-conditional differences (seed-pooled). High vol.: trailing 20-day volatility at the forecast origin $\\geq$ 80th '
                    'percentile over the validation origins. Downside tail: realized 5-day return $\\leq$ 20th percentile of validation returns. '
                    'Stars: moving-block bootstrap (block 10) two-sided p (* 10\\%, ** 5\\%, *** 1\\%), unadjusted.', out)
    # Full numeric version with CIs for the supplement.
    full = comparisons[(comparisons.seed == 'pooled') & comparisons.subset.isin(SUBSETS)]
    full.to_csv(out / 'tab_stress_conditional_full.csv', index=False)


def dm_summary(comparisons: pd.DataFrame, out: Path) -> None:
    sel = comparisons[(comparisons.seed == 'pooled') & (comparisons.subset == 'all') & comparisons.metric.isin(POINT_METRICS)]
    rows = []
    for (a, b, metric), g in sel.groupby(['method_a', 'method_b', 'metric'], sort=False):
        better = (g.estimate > 0) if metric == 'da' else (g.estimate < 0)
        rows.append({
            'A': LABELS.get(a, a), 'B': LABELS.get(b, b), 'Loss': metric.upper(), 'Cells': len(g),
            'A better (raw p<.05)': int((better & (g.dm_p < 0.05)).sum()),
            'A worse (raw p<.05)': int((~better & (g.dm_p < 0.05)).sum()),
            'A better (Holm<.05)': int((better & (g.holm_p < 0.05)).sum()),
            'A worse (Holm<.05)': int((~better & (g.holm_p < 0.05)).sum()),
            'Median DM stat': f"{g.dm_stat.median():+.2f}",
        })
    if rows:
        write_table(pd.DataFrame(rows), 'tab_dm_summary',
                    'Diebold--Mariano (HLN-corrected, $h-1=4$ lag long-run variance) tests on the seed-pooled loss differential, counts '
                    'over dataset$\\times$model cells. For DA the loss is the 0/1 direction error.', out)
    seeds = comparisons[(comparisons.seed != 'pooled') & (comparisons.subset == 'all') & comparisons.metric.isin(POINT_METRICS)]
    seeds.to_csv(out / 'tab_dm_per_seed.csv', index=False)


def size_matched_table(comparisons: pd.DataFrame, metrics: pd.DataFrame, out: Path) -> None:
    sizing_path = ANALYSIS_ROOT / 'train_small' / 'sizing.csv'
    if not sizing_path.exists():
        return
    sizing = pd.read_csv(sizing_path)
    rows = []
    for _, s in sizing.iterrows():
        dataset, model = s['dataset'], s['model']
        def mean_metric(method: str, metric: str, subset: str) -> float:
            sel = metrics[(metrics.dataset == dataset) & (metrics.model == model) & (metrics.method == method) & (metrics.subset == subset)]
            return float(sel[metric].mean()) if not sel.empty else math.nan
        c = pooled(comparisons, 'RiskAwareTaylor', 'Small-Dense')
        c = c[(c.dataset == dataset) & (c.model == model)]
        get = lambda metric, subset: c[(c.metric == metric) & (c.subset == subset)].iloc[0] if not c[(c.metric == metric) & (c.subset == subset)].empty else None  # noqa: E731
        mse, da, cv = get('mse', 'all'), get('da', 'all'), get('cvar_0.1', 'tranche_financial')
        rows.append({
            'Dataset': dataset, 'Model': model,
            'Params D/RAT/S (k)': f"{s['dense_parameters'] / 1e3:.1f}/{s['pruned_physical_parameters'] / 1e3:.1f}/{s['small_parameters'] / 1e3:.1f}",
            'MACs RAT/S (M)': f"{s['pruned_physical_layer_macs'] / 1e6:.0f}/{s['small_layer_macs'] / 1e6:.0f}",
            'MSE D/RAT/S (e-4)': '/'.join(f"{1e4 * mean_metric(m, 'mse', 'all'):.3f}" for m in ('Dense', 'RiskAwareTaylor', 'Small-Dense')),
            'DA D/RAT/S %': '/'.join(f"{100 * mean_metric(m, 'da', 'all'):.1f}" for m in ('Dense', 'RiskAwareTaylor', 'Small-Dense')),
            'CVaR10 D/RAT/S %': '/'.join(f"{100 * mean_metric(m, 'cvar_0.1', 'tranche_financial'):.2f}" for m in ('Dense', 'RiskAwareTaylor', 'Small-Dense')),
            'RAT-S dMSE % (DM p)': f"{100 * mse['rel_diff']:+.2f} ({mse['dm_p']:.3f})" if mse is not None else 'n/a',
            'RAT-S dDA pp (DM p)': f"{100 * da['estimate']:+.2f} ({da['dm_p']:.3f})" if da is not None else 'n/a',
            'RAT-S dCVaR10 pp [CI]': fmt_ci(cv, 100) if cv is not None else 'n/a',
        })
    write_table(pd.DataFrame(rows), 'tab_size_matched',
                'Size-matched dense models: same architecture class and training protocol as the dense models, widths chosen to match the '
                'physically pruned RAT model (parameters and Linear/Conv/LSTM MACs per batch of 32). Values are means over seeds 42/123/2026; '
                'tests are seed-pooled.', out)


def robustness_table(comparisons: pd.DataFrame, overlap: pd.DataFrame, out: Path) -> None:
    rows = []
    for variant in ROBUSTNESS_OVERRIDES:
        vs_default = pooled(comparisons, variant, 'RiskAwareTaylor')
        vs_tm = pooled(comparisons, variant, 'Taylor-Matched')
        if vs_default.empty:
            continue
        pick = lambda f, metric, subset: f[(f.metric == metric) & (f.subset == subset)]  # noqa: E731
        mse_d, da_d, cv_d = pick(vs_default, 'mse', 'all'), pick(vs_default, 'da', 'all'), pick(vs_default, 'cvar_0.1', 'tranche_financial')
        da_tm, mse_tm = pick(vs_tm, 'da', 'all'), pick(vs_tm, 'mse', 'all')
        jac = overlap[(overlap.method_a == variant) & (overlap.method_b == 'RiskAwareTaylor')]['zero_jaccard'] if not overlap.empty else pd.Series(dtype=float)
        rows.append({
            'Variant': variant.replace('RiskAwareTaylor-', ''), 'Override': json.dumps(ROBUSTNESS_OVERRIDES[variant]).replace('"', ''),
            'Cells': len(mse_d), 'Mask Jaccard vs RAT': f'{jac.mean():.3f}' if len(jac) else 'n/a',
            'Identical masks': f"{int((jac >= 1.0 - 1e-12).sum())}/{len(jac)}" if len(jac) else 'n/a',
            'Mean dMSE % vs RAT': f"{100 * mse_d.rel_diff.mean():+.2f}",
            'Mean dDA pp vs RAT': f"{100 * da_d.estimate.mean():+.2f}",
            'Mean dCVaR10 pp vs RAT': f"{100 * cv_d.estimate.mean():+.3f}",
            'DA better than TM (cells, Holm<.05)': f"{int(((da_tm.estimate > 0) & (da_tm.holm_p < 0.05)).sum())}/{len(da_tm)}",
            'MSE better than TM (cells, Holm<.05)': f"{int(((mse_tm.estimate < 0) & (mse_tm.holm_p < 0.05)).sum())}/{len(mse_tm)}",
        })
    if rows:
        write_table(pd.DataFrame(rows), 'tab_robustness',
                    'Robustness of RAT to the downside-tail quantile, the PnL-proxy sharpness $k_{\\mathrm{pos}}$ and the PnL return scale '
                    '(standardized model space vs original 5-day log returns). Means over dataset$\\times$model cells of seed-pooled differences.', out)


# ---------------------------------------------------------------- figures

def figures(comparisons: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                         'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.grid': True,
                         'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff'})

    # F1: forest plot of RAT - comparator, DA and relative MSE, per subset (seed-pooled).
    for metric, scale, xlabel in (('da', 100, 'Δ directional accuracy (pp), RAT − comparator'), ('mse', 100, 'Δ MSE (%), RAT − comparator')):
        fig, axes = plt.subplots(1, len(SUBSETS), figsize=(7.2, 4.2), sharey=True)
        comparators = [c for c in ('Taylor-Matched', 'Taylor', 'Dense') if not pooled(comparisons, 'RiskAwareTaylor', c).empty]
        cells = None
        for ax, subset in zip(axes, SUBSETS):
            for k, comp in enumerate(comparators):
                sel = pooled(comparisons, 'RiskAwareTaylor', comp)
                sel = sel[(sel.metric == metric) & (sel.subset == subset)].copy()
                sel['cell'] = sel.dataset + ' ' + sel.model
                cells = cells or list(dict.fromkeys(sel.cell))
                sel = sel.set_index('cell').reindex(cells)
                y = np.arange(len(cells)) + (k - (len(comparators) - 1) / 2) * 0.25
                if metric == 'mse':
                    est, lo, hi = sel.estimate / sel.b_value, sel.ci_low / sel.b_value, sel.ci_high / sel.b_value
                else:
                    est, lo, hi = sel.estimate, sel.ci_low, sel.ci_high
                ax.errorbar(est * scale, y, xerr=[(est - lo) * scale, (hi - est) * scale], fmt='o', ms=3.5, lw=1.2,
                            color=COLORS[comp], label=f'vs {LABELS[comp]}', capsize=0)
            ax.axvline(0, color='#52514e', lw=0.8)
            ax.set_title(SUBSET_LABELS[subset], fontsize=8)
            ax.grid(axis='y', visible=False)
        axes[0].set_yticks(np.arange(len(cells or [])))
        axes[0].set_yticklabels(cells or [])
        axes[0].invert_yaxis()
        fig.supxlabel(xlabel, fontsize=8)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=len(comparators), frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'fig_forest_{metric}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)

    # F2: robustness heatmap: variant - RAT default, dDA (pp) per cell.
    variants = [v for v in ROBUSTNESS_OVERRIDES if not pooled(comparisons, v, 'RiskAwareTaylor').empty]
    if variants:
        cmap = LinearSegmentedColormap.from_list('div', ['#e34948', '#f0efec', '#2a78d6'])
        for metric, scale, title, subset in (('da', 100, 'Δ DA (pp) vs default RAT', 'all'), ('cvar_0.1', -100, '−Δ CVaR10 (pp) vs default RAT (positive = less tail loss)', 'tranche_financial')):
            matrix, cells = [], None
            for v in variants:
                sel = pooled(comparisons, v, 'RiskAwareTaylor')
                sel = sel[(sel.metric == metric) & (sel.subset == subset)].copy()
                sel['cell'] = sel.dataset + ' ' + sel.model
                cells = cells or list(sel.cell)
                matrix.append(sel.set_index('cell').reindex(cells).estimate.to_numpy() * scale)
            matrix = np.array(matrix)
            limit = np.nanmax(np.abs(matrix)) or 1.0
            fig, ax = plt.subplots(figsize=(7.2, 0.35 * len(variants) + 1.6))
            image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, aspect='auto')
            ax.set_xticks(range(len(cells)))
            ax.set_xticklabels(cells, rotation=60, ha='right')
            ax.set_yticks(range(len(variants)))
            ax.set_yticklabels([v.replace('RiskAwareTaylor-', '') for v in variants])
            ax.grid(False)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    if np.isfinite(matrix[i, j]):
                        ax.text(j, i, f'{matrix[i, j]:.1f}', ha='center', va='center', fontsize=6, color='#0b0b0b')
            fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
            ax.set_title(title, fontsize=8)
            fig.tight_layout()
            for ext in ('pdf', 'png'):
                fig.savefig(out / f'fig_robustness_{metric}.{ext}', dpi=200, bbox_inches='tight')
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--block_length', type=int, default=10, help='MBB block length in windows (>= 2h).')
    parser.add_argument('--tranche_block_length', type=int, default=4, help='Block length in holding periods within a tranche.')
    parser.add_argument('--bootstrap_samples', type=int, default=2000)
    parser.add_argument('--bootstrap_seed', type=int, default=20261123)
    parser.add_argument('--output_dir', type=Path, default=ANALYSIS_ROOT)
    parser.add_argument('--skip_masks', action='store_true')
    args = parser.parse_args()

    runs = load_runs(args.device)
    if not runs:
        raise SystemExit(f'No predictions under {PREDICTIONS_DIR / args.device}.')
    print(f'Loaded {len(runs)} runs from {PREDICTIONS_DIR / args.device}')
    masks = {}
    for (dataset, _, _, _), run in runs.items():
        masks.setdefault(dataset, subset_masks(run))
    stats_dir, tables_dir, figures_dir = (args.output_dir / name for name in ('stats', 'tables', 'figures'))
    if args.device != 'cuda':  # never mix smoke outputs with the final CUDA results
        stats_dir, tables_dir, figures_dir = (p.with_name(f'{p.name}_{args.device}') for p in (stats_dir, tables_dir, figures_dir))
    stats_dir.mkdir(parents=True, exist_ok=True)

    metrics = run_metrics(runs, masks)
    metrics.to_csv(stats_dir / 'run_metrics.csv', index=False)
    comparisons = compare(runs, masks, args)
    comparisons.to_csv(stats_dir / 'comparisons.csv', index=False)
    overlap = pd.DataFrame() if args.skip_masks else mask_overlap(args, runs)
    overlap.to_csv(stats_dir / 'mask_overlap.csv', index=False)
    (stats_dir / 'analysis_settings.json').write_text(json.dumps({
        'device': args.device, 'seeds': args.seeds, 'block_length': args.block_length,
        'tranche_block_length': args.tranche_block_length, 'bootstrap_samples': args.bootstrap_samples,
        'bootstrap_seed': args.bootstrap_seed, 'horizon': HORIZON, 'subsets': SUBSETS,
        'subset_counts': {d: {s: int(m.sum()) for s, m in ms.items()} for d, ms in masks.items()},
        'runs': len(runs),
    }, indent=2))

    matched_tables(comparisons, overlap, tables_dir)
    stress_table(comparisons, tables_dir)
    dm_summary(comparisons, tables_dir)
    size_matched_table(comparisons, metrics, tables_dir)
    robustness_table(comparisons, overlap, tables_dir)
    figures(comparisons, figures_dir)
    print(f'Wrote {stats_dir}, {tables_dir}, {figures_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
