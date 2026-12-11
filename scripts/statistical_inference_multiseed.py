#!/usr/bin/env python
"""Paired statistical inference for the multi-seed robustness experiment.

Compares RiskAwareTaylor against a baseline pruner (Taylor by default, optionally
Magnitude) across the matched dataset x architecture x seed configurations using
two-sided Wilcoxon signed-rank tests. Holm adjustment is applied within each
dataset across all comparator x metric tests (2 x 5 = 10 by default). An exact
two-sided sign test is kept as a sensitivity check.

Reads (never modifies) the same per-seed CSVs as scripts/build_multiseed_report.py:
  - outputs/all_model_results_pruning.csv                     (seed 42)
  - outputs/multiseed_runs/seed_123/all_model_results_pruning.csv
  - outputs/multiseed_runs/seed_2026/all_model_results_pruning.csv

Effects are computed on pruning-induced changes relative to the same-seed dense
checkpoint, using the paper's delta definitions (MSE/MAE: % change; DA:
percentage points; Sortino/MDD: absolute change). Signs are oriented so that a
positive effect always means RiskAwareTaylor is better than the baseline.

Zero-difference convention: Wilcoxon's original convention (scipy
``zero_method='wilcox'``): zero paired differences are discarded before ranking.
The exact null distribution is used when no zeros/ties remain, otherwise the
normal approximation without continuity correction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import warn_if_archived  # noqa: E402

DATASETS = {'SP500': 'S&P 500', 'BTCUSD': 'BTC-USD'}
MODELS = ['TimeMixer', 'TimesNet', 'Informer', 'MultiPatchFormer', 'TFT', 'StockMixer', 'LSTM']
SEEDS = [42, 123, 2026]
SPARSITY = 0.20
TARGET = 'RiskAwareTaylor'
ALPHA = 0.05

# metric column -> (display name, lower_is_better)
METRICS = {
    'mse': ('MSE', True),
    'mae': ('MAE', True),
    'directional_accuracy': ('DA', False),
    'sortino_ratio': ('Sortino', False),
    'max_drawdown': ('MDD', True),
}


def seed_csv(seed: int) -> Path:
    """Return the per-seed pruning results CSV."""
    if seed == 42:
        return PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv'
    return PROJECT_ROOT / 'outputs' / 'multiseed_runs' / f'seed_{seed}' / 'all_model_results_pruning.csv'


def load_rows(methods: list[str]) -> pd.DataFrame:
    """Load Dense + requested pruned rows at the target sparsity for all seeds."""
    frames = []
    for seed in SEEDS:
        df = pd.read_csv(seed_csv(seed))
        warn_if_archived(df, seed_csv(seed))
        df = df[(df['seed'] == seed) & df['dataset'].isin(DATASETS) & df['model'].isin(MODELS)]
        df = df[df['method'].isin(['Dense', *methods])]
        df = df[(df['method'] == 'Dense') | np.isclose(df['pruning_rate'].astype(float), SPARSITY)]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def validate(rows: pd.DataFrame, methods: list[str]) -> list[str]:
    """Return a list of validation errors (empty if the data are complete)."""
    errors: list[str] = []
    key = ['dataset', 'model', 'seed', 'method']
    dup = rows[rows.duplicated(key, keep=False)]
    if len(dup):
        errors.append(f'Duplicate records: {sorted(set(map(tuple, dup[key].values.tolist())))}')
    not_done = rows[rows['status'] != 'completed']
    if len(not_done):
        errors.append(f'Non-completed records: {not_done[key].values.tolist()}')
    vals = rows[list(METRICS)].apply(pd.to_numeric, errors='coerce').to_numpy()
    bad = ~np.isfinite(vals)
    if bad.any():
        errors.append(f'Missing/non-finite metric values: {rows.loc[bad.any(axis=1), key].values.tolist()}')
    present = set(map(tuple, rows[key].values.tolist()))
    for d in DATASETS:
        for m in MODELS:
            for s in SEEDS:
                for meth in ['Dense', *methods]:
                    if (d, m, s, meth) not in present:
                        errors.append(f'Missing record: dataset={d} model={m} seed={s} method={meth}')
    return errors


def validation_summary(rows: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Per-dataset counts of architectures, seeds, matched pairs, missing values, duplicates."""
    out = []
    key = ['dataset', 'model', 'seed', 'method']
    for d, disp in DATASETS.items():
        sub = rows[rows['dataset'] == d]
        idx = {meth: set(map(tuple, sub[sub['method'] == meth][['model', 'seed']].values.tolist()))
               for meth in ['Dense', baseline, TARGET]}
        pairs = idx[baseline] & idx[TARGET] & idx['Dense']
        vals = sub[sub['method'].isin(['Dense', baseline, TARGET])][list(METRICS)]
        out.append({
            'dataset': disp,
            'n_architectures': sub['model'].nunique(),
            'n_seeds': sub['seed'].nunique(),
            f'n_{baseline}': len(idx[baseline]),
            f'n_{TARGET}': len(idx[TARGET]),
            'n_matched_pairs': len(pairs),
            'missing_values': bool(~np.isfinite(vals.to_numpy(dtype=float)).all()),
            'duplicates': bool(sub.duplicated(key).any()),
        })
    return pd.DataFrame(out)


def delta(metric: str, pruned: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """Pruning-induced change relative to the same-seed dense checkpoint (paper convention)."""
    if metric in ('mse', 'mae'):
        return 100.0 * (pruned - dense) / dense
    if metric == 'directional_accuracy':
        return 100.0 * (pruned - dense)
    return pruned - dense


def wilcoxon_paired(effect: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test with zero_method='wilcox' and matched-pairs rank-biserial r."""
    nz = effect[effect != 0]
    n_zero = int(len(effect) - len(nz))
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    has_ties = len(np.unique(np.abs(nz))) < len(nz)
    method = 'exact' if (n_zero == 0 and not has_ties) else 'approx'
    res = stats.wilcoxon(nz, zero_method='wilcox', alternative='two-sided', method=method, correction=False)
    total = w_plus + w_minus
    r_rb = (w_plus - w_minus) / total if total > 0 else np.nan
    return {
        'n_nonzero': len(nz), 'n_zero': n_zero, 'ties': has_ties, 'pvalue_method': method,
        'W': float(res.statistic), 'W_plus': w_plus, 'W_minus': w_minus,
        'p_raw': float(res.pvalue), 'rank_biserial_r': r_rb,
    }


def sign_test(effect: np.ndarray) -> dict:
    """Exact two-sided binomial sign test on non-zero differences."""
    n_pos, n_neg = int((effect > 0).sum()), int((effect < 0).sum())
    p = stats.binomtest(n_pos, n_pos + n_neg, 0.5, alternative='two-sided').pvalue if n_pos + n_neg else np.nan
    return {'sign_n_pos': n_pos, 'sign_n_neg': n_neg, 'sign_p_raw': float(p)}


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (equivalent to statsmodels multipletests(method='holm'))."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def analyse(rows: pd.DataFrame, baseline: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (results table, long table of per-configuration paired effects)."""
    idx = rows.set_index(['dataset', 'model', 'seed', 'method'])
    results, effects_long = [], []
    for d, disp in DATASETS.items():
        block = []
        for metric, (mname, lower_better) in METRICS.items():
            dense = np.array([idx.loc[(d, m, s, 'Dense'), metric] for m in MODELS for s in SEEDS], dtype=float)
            base = np.array([idx.loc[(d, m, s, baseline), metric] for m in MODELS for s in SEEDS], dtype=float)
            tgt = np.array([idx.loc[(d, m, s, TARGET), metric] for m in MODELS for s in SEEDS], dtype=float)
            d_base, d_tgt = delta(metric, base, dense), delta(metric, tgt, dense)
            effect = (d_base - d_tgt) if lower_better else (d_tgt - d_base)
            for (m, s), e, db, dt in zip([(m, s) for m in MODELS for s in SEEDS], effect, d_base, d_tgt):
                effects_long.append({'dataset': disp, 'metric': mname, 'model': m, 'seed': s,
                                     f'delta_{baseline}': db, f'delta_{TARGET}': dt, 'effect': e})
            row = {'dataset': disp, 'metric': mname, 'comparison': f'{TARGET} vs {baseline}',
                   'n': len(effect), 'median_effect': float(np.median(effect)),
                   'mean_effect': float(np.mean(effect))}
            row.update(wilcoxon_paired(effect))
            row.update(sign_test(effect))
            block.append(row)
        block_df = pd.DataFrame(block)
        block_df['p_holm'] = holm(block_df['p_raw'].to_numpy())
        block_df['significant'] = block_df['p_holm'] < ALPHA
        block_df['sign_p_holm'] = holm(block_df['sign_p_raw'].to_numpy())
        block_df['sign_significant'] = block_df['sign_p_holm'] < ALPHA
        results.append(block_df)
    return pd.concat(results, ignore_index=True), pd.DataFrame(effects_long)


def analyse_combined(rows: pd.DataFrame, baselines: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all comparator x metric tests, Holm-adjusting across every test within each dataset.

    Raw Wilcoxon statistics are identical to :func:`analyse`; only the Holm family
    changes (len(baselines) x 5 tests per dataset instead of 5).
    """
    idx = rows.set_index(['dataset', 'model', 'seed', 'method'])
    res_frames, eff_rows = [], []
    for baseline in baselines:
        res, _ = analyse(rows, baseline)
        res.insert(1, 'comparator', baseline)
        res_frames.append(res.rename(columns={'p_holm': 'p_holm_within_comparator'}))
        for d, disp in DATASETS.items():
            for metric, (mname, lower_better) in METRICS.items():
                for m in MODELS:
                    for s in SEEDS:
                        dense = float(idx.loc[(d, m, s, 'Dense'), metric])
                        tgt = float(idx.loc[(d, m, s, TARGET), metric])
                        base = float(idx.loc[(d, m, s, baseline), metric])
                        dt = float(delta(metric, np.array([tgt]), np.array([dense]))[0])
                        db = float(delta(metric, np.array([base]), np.array([dense]))[0])
                        eff_rows.append({
                            'Dataset': disp, 'Architecture': m, 'Seed': s, 'Comparator': baseline,
                            'Metric': mname, 'RiskAwareTaylor_value': tgt, 'Comparator_value': base,
                            'Dense_value_if_used': dense, 'RiskAwareTaylor_change': dt,
                            'Comparator_change': db, 'Paired_effect': (db - dt) if lower_better else (dt - db),
                        })
    res = pd.concat(res_frames, ignore_index=True)
    res['p_holm'] = np.nan
    for disp in DATASETS.values():
        mask = res['dataset'] == disp
        res.loc[mask, 'p_holm'] = holm(res.loc[mask, 'p_raw'].to_numpy())
    res['significant'] = res['p_holm'] < ALPHA
    return res, pd.DataFrame(eff_rows)


def audit_table(res: pd.DataFrame) -> pd.DataFrame:
    """Audit CSV in the requested column layout (full precision)."""
    return pd.DataFrame({
        'Dataset': res['dataset'], 'Comparator': res['comparator'], 'Metric': res['metric'],
        'n_matched': res['n'], 'n_effective': res['n_nonzero'], 'Median_effect': res['median_effect'],
        'Wilcoxon_W': res['W'], 'W_plus': res['W_plus'], 'W_minus': res['W_minus'],
        'pvalue_method': res['pvalue_method'], 'Raw_p': res['p_raw'], 'Holm_adjusted_p': res['p_holm'],
        'Rank_biserial_r': res['rank_biserial_r'], 'Positive_count': res['sign_n_pos'],
        'Negative_count': res['sign_n_neg'], 'Zero_count': res['n_zero'],
        'Significant': np.where(res['significant'], 'Yes', 'No'),
    })


def fmt_p3(p: float) -> str:
    return '$<0.001$' if p < 1e-3 else f'{p:.3f}'


def latex_table_extended(res: pd.DataFrame, baselines: list[str]) -> str:
    """Publication-ready LaTeX table for all comparators (booktabs)."""
    lines = []
    for di, disp in enumerate(DATASETS.values()):
        if di:
            lines.append(r'\midrule')
        lines.append({'S&P 500': r'S\&P~500', 'BTC-USD': 'BTC--USD'}[disp])
        for bi, baseline in enumerate(baselines):
            if bi:
                lines.append(r'\cmidrule(lr){2-8}')
            sub = res[(res['dataset'] == disp) & (res['comparator'] == baseline)]
            for r in sub.itertuples():
                med = f'{r.median_effect:+.4f}' if r.median_effect != 0 else '0.0000'
                rb = '--' if not np.isfinite(r.rank_biserial_r) else f'{r.rank_biserial_r:+.3f}'
                p = fmt_p3(r.p_holm)
                p = rf'\textbf{{{p}}}' if r.significant else p
                lines.append(f' & {baseline} & {r.metric} & {r.n} & {med} & {rb} & {r.W:.1f} & {p} \\\\')
    body = '\n'.join(lines)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Paired statistical comparison of RiskAwareTaylor with conventional Taylor and Magnitude pruning across matched architecture--seed configurations. Two-sided Wilcoxon signed-rank tests are applied separately to each comparator--metric combination, with Holm adjustment across the ten tests within each dataset. Positive effects and rank-biserial correlations favor RiskAwareTaylor. Effects are differences in pruning-induced change relative to the same-seed dense checkpoint: percentage change for MSE and MAE, percentage points for DA, and absolute change for Sortino and MDD. $n$ is the number of matched configurations; exact zero effects are removed before ranking, so the effective Wilcoxon sample size can be smaller than $n$. Bold $p_{{\mathrm{{Holm}}}}$ values are significant at $\alpha=0.05$.}}
\label{{tab:statistical_tests}}
\small
\begin{{tabular}}{{lllrrrrr}}
\toprule
Dataset & Comparator & Metric & $n$ & Median effect & Rank-biserial $r$ & $W$ & $p_{{\mathrm{{Holm}}}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def compare_with_previous(res: pd.DataFrame, out_dir: Path) -> list[str]:
    """Check pre-Holm statistics against the earlier per-comparator CSVs; return discrepancies."""
    issues = []
    for baseline in res['comparator'].unique():
        prev_path = out_dir / f'statistical_inference_{TARGET.lower()}_vs_{baseline.lower()}.csv'
        if not prev_path.exists():
            issues.append(f'No previous file to compare: {prev_path.name}')
            continue
        prev = pd.read_csv(prev_path)
        cur = res[res['comparator'] == baseline]
        merged = prev.merge(cur, on=['dataset', 'metric'], suffixes=('_prev', '_cur'))
        if len(merged) != len(prev) or len(merged) != len(cur):
            issues.append(f'{baseline}: row mismatch (prev={len(prev)}, cur={len(cur)}, merged={len(merged)})')
        for col in ['n', 'n_nonzero', 'n_zero', 'median_effect', 'W', 'W_plus', 'W_minus', 'p_raw',
                    'rank_biserial_r', 'sign_n_pos', 'sign_n_neg']:
            a, b = merged[f'{col}_prev'].to_numpy(float), merged[f'{col}_cur'].to_numpy(float)
            if not np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True):
                issues.append(f'{baseline}: column {col} differs from previous analysis')
        a, b = merged['p_holm_prev'].to_numpy(float), merged['p_holm_within_comparator'].to_numpy(float)
        if not np.allclose(a, b, rtol=0, atol=1e-12):
            issues.append(f'{baseline}: previous 5-test Holm p-values not reproduced')
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--baselines', nargs='+', default=['Taylor', 'Magnitude'])
    parser.add_argument('--out-dir', type=Path, default=PROJECT_ROOT / 'outputs' / 'statistical_inference')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows([*args.baselines, TARGET])
    errors = validate(rows, [*args.baselines, TARGET])
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    for baseline in args.baselines:
        print(f'\n=== VALIDATION: {TARGET} vs {baseline} ===')
        print(validation_summary(rows, baseline).to_string(index=False))
    if errors:
        print('\nVALIDATION FAILED -- no tests run:')
        for e in errors:
            print('  -', e)
        return 1
    print('\nValidation passed: 21 matched pairs per dataset/metric, no missing values, no duplicates.')

    res, effects = analyse_combined(rows, args.baselines)
    integrity = (effects.groupby(['Dataset', 'Comparator', 'Metric'], sort=False)
                 .agg(Matched_pairs=('Paired_effect', 'size'),
                      Zero_effects=('Paired_effect', lambda e: int((e == 0).sum())))
                 .reset_index())
    integrity['Analysis_possible'] = np.where(integrity['Matched_pairs'] == len(MODELS) * len(SEEDS), 'Yes', 'No')
    print('\n=== DATA INTEGRITY ===')
    print(integrity.to_string(index=False))
    if (integrity['Analysis_possible'] == 'No').any():
        print('\nIncomplete matched pairs -- no tests reported.')
        return 1

    audit = audit_table(res)
    audit.to_csv(args.out_dir / f'statistical_inference_{TARGET.lower()}_comparators.csv', index=False)
    effects.to_csv(args.out_dir / f'paired_effects_{TARGET.lower()}_comparators.csv', index=False)
    (args.out_dir / 'table_statistical_tests_extended.tex').write_text(latex_table_extended(res, args.baselines))
    print(f'\n=== RESULTS (Holm across {len(args.baselines) * len(METRICS)} tests per dataset) ===')
    print(audit.to_string(index=False, float_format=lambda x: f'{x:.6g}'))

    issues = compare_with_previous(res, args.out_dir)
    print('\n=== CONSISTENCY WITH PREVIOUS PER-COMPARATOR ANALYSIS (pre-Holm) ===')
    print('\n'.join(f'  DISCREPANCY: {i}' for i in issues) if issues else
          '  All pre-Holm statistics and previous 5-test Holm p-values reproduced exactly.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
