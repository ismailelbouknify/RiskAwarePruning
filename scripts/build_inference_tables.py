#!/usr/bin/env python
"""LaTeX tables of relative loss differences and block-length sensitivity.

Formats the pooled results of `scripts/prediction_loss_inference.py`
(`bootstrap_all.csv`); nothing is recomputed.

Example:
    python scripts/build_inference_tables.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INFERENCE_DIR = PROJECT_ROOT / 'outputs' / 'statistical_analysis' / 'inference' / 'prediction_loss'
DATASETS = (('SP500', 'S\\&P 500'), ('BTCUSD', 'BTC--USD'))
COMPS = ('PredictiveOnly', 'Taylor', 'Magnitude')
SUBSETS = (('full', 'Full test'), ('high_volatility', 'High vol.'), ('downside_tail', 'Downside tail'))
BLOCKS = (5, 10, 20, 40)


def num(v: float) -> str:
    v = 0.0 if abs(v) < 0.05 else v
    return f'{v:+.1f}'.replace('-', '$-$').replace('+', '$+$')


def pval(p: float) -> str:
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def rel_cell(r: pd.Series) -> str:
    star = '$^{*}$' if r.p_romano_wolf < 0.05 else ''
    return f'{num(r.rel_diff_pct)}{star} [{num(r.rel_ci_low)}, {num(r.rel_ci_high)}]'


def table_relative(pooled: pd.DataFrame) -> str:
    p = pooled[pooled.block_length == 20].set_index(['dataset', 'comparator', 'loss', 'subset'])
    lines = [
        '% Requires \\usepackage{booktabs,graphicx}',
        '\\begin{table}[t]', '\\centering', '\\scriptsize', '\\setlength{\\tabcolsep}{4pt}',
        '\\caption{Relative loss differences of RiskAwareTaylor against each comparator, '
        '$100(\\bar L_{\\text{RAT}}-\\bar L_{\\text{comp}})/\\bar L_{\\text{comp}}$, pooled with equal weight over 7 '
        'architectures $\\times$ 3 seeds at 20\\% sparsity. Brackets: 95\\% circular moving-block bootstrap percentile '
        'intervals of the ratio of resampled mean losses ($B=5000$, block length 20, one index set per replication '
        'shared by all methods, architectures, seeds, losses and subsets). RW $p$: Romano--Wolf step-down adjusted '
        '$p$-value for $H_0\\colon E[d_t]=0$, family = the 18 pooled hypotheses of the dataset. $^{*}$: RW $p<0.05$. '
        'Negative values favour RiskAwareTaylor. Inference is conditional on the trained and pruned networks.}',
        '\\label{tab:block_bootstrap_relative}',
        '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{llrlrlr}', '\\toprule',
        'Comparator & Subset & $n$ & $\\Delta$MSE \\% [95\\% CI] & RW $p$ & $\\Delta$MAE \\% [95\\% CI] & RW $p$ \\\\',
        '\\midrule']
    for di, (ds, title) in enumerate(DATASETS):
        lines.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\')
        for ci, comp in enumerate(COMPS):
            for si, (sub, slab) in enumerate(SUBSETS):
                sq, ab = p.loc[(ds, comp, 'squared', sub)], p.loc[(ds, comp, 'absolute', sub)]
                lead = comp if si == 0 else ''
                lines.append(f'{lead} & {slab} & {int(sq.n_obs)} & {rel_cell(sq)} & {pval(sq.p_romano_wolf)} & '
                             f'{rel_cell(ab)} & {pval(ab.p_romano_wolf)} \\\\')
            if ci < len(COMPS) - 1:
                lines.append('\\addlinespace[2pt]')
        if di == 0:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    return '\n'.join(lines) + '\n'


def table_sensitivity(pooled: pd.DataFrame) -> str:
    idx = pooled.set_index(['dataset', 'comparator', 'loss', 'subset', 'block_length'])
    head = ' & '.join(f'$L={b}$' for b in BLOCKS)
    lines = [
        '% Requires \\usepackage{booktabs,graphicx}',
        '\\begin{table}[t]', '\\centering', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
        '\\caption{Block-length sensitivity of the pooled RiskAwareTaylor contrasts. Point estimates (relative loss '
        'difference, \\%) do not depend on the block length; cells give the 95\\% percentile interval for block length '
        '$L$ (trading days for S\\&P 500, calendar days for BTC--USD), $B=5000$. $^{*}$: Romano--Wolf adjusted $p<0.05$ '
        'at that $L$. Each $L$ uses its own random-number seed.}',
        '\\label{tab:block_bootstrap_sensitivity}',
        '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{llr' + 'l' * len(BLOCKS) + 'r' + 'l' * len(BLOCKS) + '}',
        '\\toprule',
        f' & & \\multicolumn{{{len(BLOCKS) + 1}}}{{c}}{{Squared loss}} & \\multicolumn{{{len(BLOCKS) + 1}}}{{c}}{{Absolute loss}} \\\\',
        f'\\cmidrule(lr){{3-{len(BLOCKS) + 3}}}\\cmidrule(lr){{{len(BLOCKS) + 4}-{2 * len(BLOCKS) + 4}}}',
        f'Comparator & Subset & $\\Delta$\\% & {head} & $\\Delta$\\% & {head} \\\\', '\\midrule']
    ncol = 2 * len(BLOCKS) + 4
    for di, (ds, title) in enumerate(DATASETS):
        lines.append(f'\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{title}}}}} \\\\')
        for comp in COMPS:
            for si, (sub, slab) in enumerate(SUBSETS):
                cells = []
                for loss in ('squared', 'absolute'):
                    est = idx.loc[(ds, comp, loss, sub, 20)].rel_diff_pct
                    cells.append(num(est))
                    for b in BLOCKS:
                        r = idx.loc[(ds, comp, loss, sub, b)]
                        star = '$^{*}$' if r.p_romano_wolf < 0.05 else ''
                        cells.append(f'[{num(r.rel_ci_low)}, {num(r.rel_ci_high)}]{star}')
                lines.append(f'{comp if si == 0 else ""} & {slab} & ' + ' & '.join(cells) + ' \\\\')
        if di == 0:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=INFERENCE_DIR / 'bootstrap_all.csv')
    parser.add_argument('--output_dir', type=Path, default=INFERENCE_DIR / 'tables')
    args = parser.parse_args()
    if not args.input.exists():
        raise SystemExit(f'{args.input} not found; run scripts/prediction_loss_inference.py first.')
    results = pd.read_csv(args.input)
    pooled = results[results.level == 'pooled']
    missing = set(BLOCKS) - set(pooled.block_length)
    if missing:
        raise SystemExit(f'Block lengths {sorted(missing)} missing from {args.input}.')
    # Point estimates must not depend on the block length.
    spread = pooled.groupby(['dataset', 'comparator', 'loss', 'subset']).rel_diff_pct.agg(lambda s: s.max() - s.min()).max()
    assert spread < 1e-9, spread
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, build in (('relative', table_relative), ('block_length', table_sensitivity)):
        path = args.output_dir / f'prediction_loss_{name}.tex'
        path.write_text(build(pooled), encoding='utf-8')
        print(f'Wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
