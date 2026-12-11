#!/usr/bin/env python
"""Calibration-matched comparison of PredictiveOnly, Weighted-risk and RiskAwareTaylor.

All three methods score groups on the same validation batches (at most 32), so
their differences are not due to calibration budget. The Taylor baseline uses
the same batches but the squared first-order term, so PredictiveOnly (absolute
term) is the comparator that isolates the risk term.

PredictiveOnly is RiskAwareTaylor at lambda = 0; Weighted-risk and
RiskAwareTaylor use lambda = 1. The grid is 3 methods x 2 datasets x 7
architectures x seeds 42, 123, 2026 = 126 runs.

Reads (never modifies) the Experiment-A runs written by
`scripts/run_weighted_risk_sensitivity.py` under
`outputs/weighted_risk_sensitivity/runs/{dataset}/{model}/seed_{seed}/`:
`RiskAwareTaylor_lambda_0/result.json`, `WeightedRiskTaylor_lambda_1/result.json`,
`RiskAwareTaylor_lambda_1/result.json` and the shared `dense.json`. Further run
trees (e.g. a separate PredictiveOnly tree) can be added with `--runs_roots`.
The lambda = 1 formulations of a pair were pruned in the same
job from the same dense checkpoint, calibration batches, groups, component
scores and 20% parameter-matched budget; only the aggregation rule differs.
No post-pruning training is involved.

Unit of aggregation: the 21 architecture--seed configurations per dataset
(mean +/- sample SD, ddof=1), NOT the seed-level averages of the multi-seed
robustness table. Deltas and Wilcoxon/Holm conventions are imported from
`scripts/statistical_inference_multiseed.py` so both analyses share one convention.

Sensitivity check: the paper's multi-seed RiskAwareTaylor results reproduce
these runs to storage precision except for Informer, whose ProbSparse
attention samples keys with the global RNG, so its gradient scores depend on
RNG-stream position. A secondary summary substitutes the paper's Informer
RiskAwareTaylor values to show whether conclusions depend on this.

Writes under outputs/weighted_risk_architecturewide/.

Example:
    python scripts/calibration_matched_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from statistical_inference_multiseed import delta, holm, seed_csv, wilcoxon_paired  # noqa: E402

RUNS_ROOT = PROJECT_ROOT / 'outputs' / 'weighted_risk_sensitivity' / 'runs'
OUT_DIR = PROJECT_ROOT / 'outputs' / 'weighted_risk_architecturewide'

DATASETS = {'SP500': 'S&P 500', 'BTCUSD': 'BTC--USD'}
MODELS = ['TimeMixer', 'TimesNet', 'Informer', 'MultiPatchFormer', 'TFT', 'StockMixer', 'LSTM']
SEEDS = [42, 123, 2026]
LAMBDA = {'PredictiveOnly': 0.0, 'Weighted-risk': 1.0, 'RiskAwareTaylor': 1.0}
SPARSITY = 0.20
#: Run directory -> method label used in every output.
METHODS = {'RiskAwareTaylor_lambda_0': 'PredictiveOnly', 'WeightedRiskTaylor_lambda_1': 'Weighted-risk',
           'RiskAwareTaylor_lambda_1': 'RiskAwareTaylor'}
PREDICTIVE, WEIGHTED, RA = 'PredictiveOnly', 'Weighted-risk', 'RiskAwareTaylor'
#: (result.json key, audit-column stem, delta column, lower is better, decimals)
METRICS = [
    ('mse', 'MSE', 'Delta_MSE_pct', True, 2),
    ('mae', 'MAE', 'Delta_MAE_pct', True, 2),
    ('directional_accuracy', 'DA', 'Delta_DA_pp', False, 2),
    ('sortino_ratio', 'Sortino', 'Delta_Sortino', False, 3),
    ('max_drawdown', 'MDD', 'Delta_MDD', True, 3),
]
PAPER_METRIC = {'sortino_ratio': 'sortino_ratio', 'max_drawdown': 'max_drawdown'}
SUMMARY_KEY = {'Delta_MSE_pct': 'Delta_MSE', 'Delta_MAE_pct': 'Delta_MAE', 'Delta_DA_pp': 'Delta_DA',
               'Delta_Sortino': 'Delta_Sortino', 'Delta_MDD': 'Delta_MDD'}


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def completeness_and_rows(runs_roots: list[Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Completeness table (126 rows) and the raw audit rows for available results.

    The first root holding a completed run is used.
    """
    roots = runs_roots or [RUNS_ROOT]
    check, rows = [], []
    for dataset in DATASETS:
        for run_dir, method in METHODS.items():
            for model in MODELS:
                for seed in SEEDS:
                    for root in roots:
                        base = root / dataset / model / f'seed_{seed}'
                        result, dense = _read(base / run_dir / 'result.json'), _read(base / 'dense.json')
                        ok = bool(result and dense and result.get('status') == 'completed' and dense.get('status') == 'ok')
                        if ok:
                            break
                    check.append({'Dataset': dataset, 'Method': method, 'Architecture': model, 'Seed': seed,
                                  'Result_available': 'yes' if ok else 'NO'})
                    if not ok:
                        continue
                    row = {'Dataset': dataset, 'Architecture': model, 'Seed': seed, 'Method': method}
                    for key, stem, dcol, _, _ in METRICS:
                        scale = 100.0 if key == 'directional_accuracy' else 1.0  # DA reported in %
                        row[f'Dense_{stem}'] = scale * float(dense[key])
                        row[stem] = scale * float(result[key])
                        row[dcol] = float(delta(key, np.array([result[key]]), np.array([dense[key]]))[0])
                    reporting = result.get('reporting') or {}
                    row.update({
                        'Lambda': result.get('lambda'),
                        'Reported_lambda': reporting.get('lambda_risk', reporting.get('lambda_unique_risk')),
                        'Aggregation': reporting.get('aggregation'),
                        'Achieved_parameter_sparsity': result.get('achieved_parameter_sparsity'),
                        'Pruning_rate': result.get('pruning_rate'),
                        'Calibration_split': result.get('calibration_split'),
                        'Calibration_batches': result.get('calibration_batches_used'),
                        'Pred_risk_spearman': reporting.get('pred_risk_spearman'),
                        'Eval_split': result.get('eval_split'),
                        'Device': result.get('device'),
                        'Dense_consistency': result.get('dense_consistency'),
                        'Dense_checkpoint': result.get('dense_checkpoint_path'),
                        'Dense_json_checkpoint': dense.get('dense_checkpoint_path'),
                    })
                    rows.append(row)
    return pd.DataFrame(check), pd.DataFrame(rows)


def expected_checkpoint(dataset: str, model: str, seed: int) -> str:
    root = 'outputs' if seed == 42 else f'outputs/multiseed_runs/seed_{seed}'
    return str(PROJECT_ROOT / root / 'checkpoints' / f'{dataset}_{model}_dense.pt')


def validate(raw: pd.DataFrame) -> list[str]:
    """Protocol checks; returns report lines and raises on any hard failure."""
    lines, errors = [], []
    for dataset in DATASETS:
        for method in METHODS.values():
            n = len(raw[(raw.Dataset == dataset) & (raw.Method == method)])
            (lines if n == 21 else errors).append(f'{dataset} {method}: n={n} (expected 21)')
    w = raw[raw.Method == WEIGHTED].set_index(['Dataset', 'Architecture', 'Seed']).sort_index()
    r = raw[raw.Method == RA].set_index(['Dataset', 'Architecture', 'Seed']).sort_index()
    p = raw[raw.Method == PREDICTIVE].set_index(['Dataset', 'Architecture', 'Seed']).sort_index()
    if not (w.index.equals(r.index) and p.index.equals(r.index)):
        raise SystemExit('Validation failed: PredictiveOnly, Weighted-risk and RiskAwareTaylor configuration sets differ.')
    checks = {
        'same dense checkpoint within every triple': (
            (w.Dense_checkpoint == r.Dense_checkpoint).all() and (p.Dense_checkpoint == r.Dense_checkpoint).all()),
        'dense checkpoint is the same-seed checkpoint': all(
            w.Dense_checkpoint.loc[k] == expected_checkpoint(*k) for k in w.index),
        'result.json and dense.json name the same checkpoint': (raw.Dense_checkpoint == raw.Dense_json_checkpoint).all(),
        'identical dense metrics within every triple': all(
            ((w[f'Dense_{s}'] == r[f'Dense_{s}']) & (p[f'Dense_{s}'] == r[f'Dense_{s}'])).all() for _, s, _, _, _ in METRICS),
        'lambda = 0 for PredictiveOnly, 1 otherwise (run config and method reporting)': (
            (raw.Lambda == raw.Method.map(LAMBDA)) & (raw.Reported_lambda == raw.Method.map(LAMBDA))).all(),
        'weighted aggregation = weighted_sum_pred_plus_lambda_risk':
            (w.Aggregation == 'weighted_sum_pred_plus_lambda_risk').all(),
        'PredictiveOnly/RiskAwareTaylor aggregation = protective_unique_risk_max': (
            (r.Aggregation == 'protective_unique_risk_max') & (p.Aggregation == 'protective_unique_risk_max')).all(),
        'pruning rate 0.20 and achieved sparsity within 2% of it': (
            (raw.Pruning_rate == SPARSITY) & ((raw.Achieved_parameter_sparsity - SPARSITY).abs() <= 0.02 * SPARSITY)).all(),
        'same calibration split (val) and batch count within every triple': (
            (raw.Calibration_split == 'val').all() and (w.Calibration_batches == r.Calibration_batches).all()
            and (p.Calibration_batches == r.Calibration_batches).all()),
        'identical S_pred/S_risk component scores within every pair (pred_risk_spearman equal)':
            (w.Pred_risk_spearman == r.Pred_risk_spearman).all(),
        'test-split evaluation, dense consistency ok': ((raw.Eval_split == 'test') & (raw.Dense_consistency == 'ok')).all(),
    }
    for name, passed in checks.items():
        (lines if passed else errors).append(f'{"PASS" if passed else "FAIL"}: {name}')
    # Informer's ProbSparse sampling makes separately launched runs differ; report, do not fail.
    differing = p.index[p.Pred_risk_spearman != r.Pred_risk_spearman]
    lines.append(f'INFO: PredictiveOnly component scores differ from RiskAwareTaylor in {len(differing)} configurations: '
                 f'{[tuple(k) for k in differing]}')
    lines.append(f'Achieved parameter sparsity range: {raw.Achieved_parameter_sparsity.min():.6f}'
                 f'-{raw.Achieved_parameter_sparsity.max():.6f}; calibration batches: '
                 f'{sorted(raw.Calibration_batches.unique().tolist())}')
    if errors:
        raise SystemExit('Validation failed:\n' + '\n'.join(errors))
    return lines


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for method in METHODS.values():
            sub = raw[(raw.Dataset == dataset) & (raw.Method == method)]
            row = {'Dataset': dataset, 'Method': method, 'n': len(sub)}
            for _, _, dcol, _, _ in METRICS:
                row[f'{SUMMARY_KEY[dcol]}_mean'] = sub[dcol].mean()
                row[f'{SUMMARY_KEY[dcol]}_sd'] = sub[dcol].std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def recheck_summary(raw_csv: Path, summary: pd.DataFrame) -> float:
    """Independent recomputation from the written CSV with the stdlib only; returns max abs diff."""
    groups: dict[tuple[str, str], dict[str, list[float]]] = {}
    with raw_csv.open(newline='', encoding='utf-8') as handle:
        for rec in csv.DictReader(handle):
            g = groups.setdefault((rec['Dataset'], rec['Method']), {})
            for _, _, dcol, _, _ in METRICS:
                g.setdefault(dcol, []).append(float(rec[dcol]))
    worst = 0.0
    for _, s in summary.iterrows():
        g = groups[(s.Dataset, s.Method)]
        for dcol, values in g.items():
            assert len(values) == s.n == 21
            worst = max(worst, abs(statistics.fmean(values) - s[f'{SUMMARY_KEY[dcol]}_mean']),
                        abs(statistics.stdev(values) - s[f'{SUMMARY_KEY[dcol]}_sd']))
    return worst


def paired(raw: pd.DataFrame, dataset: str, comparator: str = WEIGHTED) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = ['Architecture', 'Seed']
    sub = raw[raw.Dataset == dataset]
    w = sub[sub.Method == comparator].set_index(idx).sort_index()
    r = sub[sub.Method == RA].set_index(idx).sort_index()
    return w, r


def win_counts(raw: pd.DataFrame, comparator: str = WEIGHTED) -> pd.DataFrame:
    """Per (dataset, metric): which method has the better raw pruned metric (exact equality = tie)."""
    rows = []
    for dataset in DATASETS:
        w, r = paired(raw, dataset, comparator)
        for _, stem, _, lower, _ in METRICS:
            better_ra = r[stem] < w[stem] if lower else r[stem] > w[stem]
            better_w = w[stem] < r[stem] if lower else w[stem] > r[stem]
            rows.append({'Dataset': dataset, 'Metric': stem, 'RA_wins': int(better_ra.sum()),
                         'Weighted_wins': int(better_w.sum()), 'Ties': int((r[stem] == w[stem]).sum()), 'n': len(r)})
        block = pd.DataFrame(rows[-len(METRICS):])
        rows.append({'Dataset': dataset, 'Metric': 'All', 'RA_wins': int(block.RA_wins.sum()),
                     'Weighted_wins': int(block.Weighted_wins.sum()), 'Ties': int(block.Ties.sum()),
                     'n': int(block.n.sum())})
    return pd.DataFrame(rows)


def wilcoxon_table(raw: pd.DataFrame, comparator: str = WEIGHTED) -> pd.DataFrame:
    """Five metric-wise tests per dataset, Holm within dataset; positive effect favors RiskAwareTaylor."""
    rows = []
    for dataset in DATASETS:
        w, r = paired(raw, dataset, comparator)
        block = []
        for _, stem, dcol, lower, _ in METRICS:
            effect = (w[dcol] - r[dcol]) if lower else (r[dcol] - w[dcol])
            effect = effect.to_numpy(float)
            res = wilcoxon_paired(effect)
            block.append({'Dataset': dataset, 'Metric': stem, 'n': len(effect), 'Median_effect': float(np.median(effect)),
                          'Mean_effect': float(effect.mean()), 'Positive': int((effect > 0).sum()),
                          'Negative': int((effect < 0).sum()), 'Zero': int((effect == 0).sum()), **res})
        block_df = pd.DataFrame(block)
        block_df['p_holm'] = holm(block_df['p_raw'].to_numpy())
        rows.append(block_df)
    return pd.concat(rows, ignore_index=True)


def fmt(value: float, decimals: int) -> str:
    text = f'{value:.{decimals}f}'
    return '0.' + '0' * decimals if float(text) == 0 else text  # avoid "-0.00"


def latex_table(summary: pd.DataFrame) -> str:
    body = []
    for i, (dataset, label) in enumerate(DATASETS.items()):
        s = summary[summary.Dataset == dataset].set_index('Method')
        cells = {m: [] for m in METHODS.values()}
        for _, _, dcol, lower, decimals in METRICS:
            key = SUMMARY_KEY[dcol]
            means = {m: float(fmt(s.loc[m, f'{key}_mean'], decimals)) for m in cells}
            best = min(means, key=means.get) if lower else max(means, key=means.get)
            tie = list(means.values()).count(means[best]) > 1
            for m in cells:
                mean = fmt(s.loc[m, f'{key}_mean'], decimals)
                mean = mean if (tie or m != best) else rf'\mathbf{{{mean}}}'
                cells[m].append(f'${mean} \\pm {fmt(s.loc[m, f"{key}_sd"], decimals)}$')
        if i:
            body.append(r'\midrule')
        body.append(rf'\multirow{{3}}{{*}}{{{label.replace("&", chr(92) + "&").replace(" ", "~")}}}')
        body.append(f'& PredictiveOnly & {" & ".join(cells[PREDICTIVE])} \\\\')
        body.append(f'& Weighted-risk & {" & ".join(cells[WEIGHTED])} \\\\')
        body.append(f'& RiskAwareTaylor & {" & ".join(cells[RA])} \\\\')
    return '\n'.join([
        r'\begin{table*}[t]',
        r'\centering',
        r'\caption{Architecture-wide comparison of PredictiveOnly ($\lambda_{\mathrm{risk}}=0$), direct weighted-risk '
        r'aggregation and RiskAwareTaylor (both $\lambda_{\mathrm{risk}}=1$) at $20\%$ parameter-matched sparsity. Values report mean $\pm$ standard deviation '
        r'of pruning-induced changes across the $21$ matched architecture--seed configurations per dataset. Negative '
        r'$\Delta$MSE, $\Delta$MAE, and $\Delta$MDD indicate improvement relative to the corresponding dense checkpoint, '
        r'whereas positive $\Delta$DA and $\Delta$Sortino indicate improvement. Bold marks the more favorable mean '
        r'within each dataset and metric.}',
        r'\label{tab:weighted_unique_architecturewide}',
        r'\small',
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'Dataset & Method & $\Delta$MSE (\%) & $\Delta$MAE (\%) & $\Delta$DA (pp) & $\Delta$Sortino & $\Delta$MDD \\',
        r'\midrule',
        *body,
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table*}',
        '',
    ])


def latex_stats_table(res: pd.DataFrame) -> str:
    body = []
    for i, (dataset, label) in enumerate(DATASETS.items()):
        if i:
            body.append(r'\midrule')
        sub = res[res.Dataset == dataset].reset_index(drop=True)
        for j, r in sub.iterrows():
            decimals = 3 if r.Metric in ('Sortino', 'MDD') else 2
            first = rf'\multirow{{5}}{{*}}{{{label.replace("&", chr(92) + "&").replace(" ", "~")}}}' if j == 0 else ''
            p_holm = f'{r.p_holm:.3f}'
            p_holm = rf'\textbf{{{p_holm}}}' if r.p_holm < 0.05 else p_holm
            body.append(f'{first} & {r.Metric} & {fmt(r.Median_effect, decimals + 1)} & {r.rank_biserial_r:+.3f} & '
                        f'{r.W:.1f} & {r.p_raw:.3f} & {p_holm} & {r.Positive}/{r.Negative}/{r.Zero} \\\\')
    return '\n'.join([
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Paired two-sided Wilcoxon signed-rank tests of RiskAwareTaylor versus direct weighted-risk '
        r'aggregation at $\lambda_{\mathrm{risk}}=1$ and $20\%$ sparsity across the $21$ matched architecture--seed '
        r'configurations per dataset. Effects are differences in pruning-induced change relative to the same-seed dense '
        r'checkpoint, oriented so that positive values favor RiskAwareTaylor. Holm adjustment is applied across the five '
        r'metrics within each dataset. Exact zero differences are discarded before ranking (Wilcoxon convention). '
        r'$+/-/0$: configurations favoring RiskAwareTaylor / Weighted-risk / tied. Bold: $p_{\mathrm{Holm}}<0.05$.}',
        r'\label{tab:weighted_unique_wilcoxon}',
        r'\small',
        r'\begin{tabular}{llcccccc}',
        r'\toprule',
        r'Dataset & Metric & Median effect & $r_{\mathrm{rb}}$ & $W$ & $p$ & $p_{\mathrm{Holm}}$ & $+/-/0$ \\',
        r'\midrule',
        *body,
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
        '',
    ])


def paper_informer_sensitivity(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replace RiskAwareTaylor rows with the paper's multi-seed values and report the reproduction gap."""
    paper = []
    for seed in SEEDS:
        df = pd.read_csv(seed_csv(seed))
        df = df[(df.method == 'RiskAwareTaylor') & (df.status == 'completed')].copy()
        df['seed'] = seed
        paper.append(df)
    paper = pd.concat(paper).set_index(['dataset', 'model', 'seed'])
    alt, gaps = raw.copy(), []
    for i, row in alt[alt.Method == RA].iterrows():
        p = paper.loc[(row.Dataset, row.Architecture, row.Seed)]
        gap = {'Dataset': row.Dataset, 'Architecture': row.Architecture, 'Seed': row.Seed}
        for key, stem, dcol, _, _ in METRICS:
            scale = 100.0 if key == 'directional_accuracy' else 1.0
            gap[f'abs_diff_{stem}'] = abs(scale * float(p[key]) - row[stem])
            if gap[f'abs_diff_{stem}'] <= 1e-9:
                continue  # same value up to the paper CSV's storage rounding; keep exact ties exact
            alt.at[i, stem] = scale * float(p[key])
            alt.at[i, dcol] = float(delta(key, np.array([p[key]]), np.array([row[f'Dense_{stem}'] / scale]))[0])
        gaps.append(gap)
    return alt, summarize(alt), pd.DataFrame(gaps)


def main() -> int:
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs_roots', nargs='+', type=Path, default=[RUNS_ROOT], help='Run trees, searched in order.')
    parser.add_argument('--output_dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = args.output_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check, raw = completeness_and_rows(args.runs_roots)
    check.to_csv(OUT_DIR / 'weighted_vs_unique_completeness.csv', index=False)
    missing = check[check.Result_available != 'yes']
    print(f'Completeness: {len(check) - len(missing)}/{len(check)} method-configuration rows available')
    if not missing.empty:
        print(missing.to_string(index=False))
        return 1

    report = validate(raw)
    audit_cols = ['Dataset', 'Architecture', 'Seed', 'Method']
    for _, stem, dcol, _, _ in METRICS:
        audit_cols += [f'Dense_{stem}', stem, dcol]
    extra = ['Lambda', 'Achieved_parameter_sparsity', 'Calibration_batches', 'Dense_checkpoint']
    raw = raw.sort_values(['Dataset', 'Architecture', 'Seed', 'Method'],
                          key=lambda c: c.map({d: i for i, d in enumerate([*DATASETS, *MODELS])}).fillna(c)
                          if c.name in ('Dataset', 'Architecture') else c)
    raw_csv = OUT_DIR / 'weighted_vs_unique_raw.csv'
    raw[audit_cols + extra].to_csv(raw_csv, index=False)

    summary = summarize(raw)
    summary.to_csv(OUT_DIR / 'weighted_vs_unique_summary.csv', index=False)
    worst = recheck_summary(raw_csv, summary)
    report.append(f'Independent stdlib recomputation of summary from raw CSV: max abs diff = {worst:.3e}')
    if worst > 1e-9:
        raise SystemExit('Summary recomputation mismatch.')

    (OUT_DIR / 'table_weighted_vs_unique.tex').write_text(latex_table(summary), encoding='utf-8')
    wins = win_counts(raw)
    wins.to_csv(OUT_DIR / 'weighted_vs_unique_win_counts.csv', index=False)
    res = wilcoxon_table(raw)
    res.to_csv(OUT_DIR / 'weighted_vs_unique_wilcoxon.csv', index=False)
    (OUT_DIR / 'table_weighted_vs_unique_wilcoxon.tex').write_text(latex_stats_table(res), encoding='utf-8')

    win_counts(raw, PREDICTIVE).to_csv(OUT_DIR / 'predictive_only_vs_unique_win_counts.csv', index=False)
    wilcoxon_table(raw, PREDICTIVE).to_csv(OUT_DIR / 'predictive_only_vs_unique_wilcoxon.csv', index=False)

    alt, alt_summary, gaps = paper_informer_sensitivity(raw)
    gaps.to_csv(OUT_DIR / 'riskawaretaylor_reproduction_gap.csv', index=False)
    alt_summary.to_csv(OUT_DIR / 'weighted_vs_unique_summary_paper_ra_values.csv', index=False)
    alt_wins, alt_res = win_counts(alt), wilcoxon_table(alt)
    alt_wins.to_csv(OUT_DIR / 'weighted_vs_unique_win_counts_paper_ra_values.csv', index=False)
    alt_res.to_csv(OUT_DIR / 'weighted_vs_unique_wilcoxon_paper_ra_values.csv', index=False)
    gap_cols = [c for c in gaps.columns if c.startswith('abs_diff_')]
    nonrepro = gaps[gaps[gap_cols].max(axis=1) > 1e-9]
    report.append(f'RiskAwareTaylor reproduction vs paper multi-seed CSVs: {len(gaps) - len(nonrepro)}/{len(gaps)} '
                  f'configurations match to <=1e-9; non-reproducing: '
                  f'{sorted({(r.Dataset, r.Architecture, r.Seed) for r in nonrepro.itertuples()})}')

    (OUT_DIR / 'validation_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print('\n'.join(report))
    print('\nSUMMARY\n' + summary.to_string(index=False))
    print('\nWIN COUNTS\n' + wins.to_string(index=False))
    print('\nWILCOXON\n' + res[['Dataset', 'Metric', 'n', 'Median_effect', 'rank_biserial_r', 'W', 'p_raw', 'p_holm',
                                'Positive', 'Negative', 'Zero', 'pvalue_method']].to_string(index=False))
    print('\nSENSITIVITY (paper RiskAwareTaylor values)\n' + alt_summary.to_string(index=False))
    print(alt_wins[alt_wins.Metric == 'All'].to_string(index=False))
    print(alt_res[['Dataset', 'Metric', 'Median_effect', 'p_raw', 'p_holm']].to_string(index=False))
    print(f'\nWrote outputs under {OUT_DIR}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
