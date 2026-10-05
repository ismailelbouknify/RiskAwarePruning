"""Reports derived from the row-based `outputs/all_model_results_pruning.csv`.

The main CSV has one row per (dataset, model, method): Dense is its own
method row per model and all rows share one metric schema.

Writes, under `outputs/reports/`:
- `pruning_comparison.csv`: the paper table, completed rows only, ordered as
  one model block with Dense first then each pruning method.
- `pruning_comparison.md` / `pruning_comparison.tex`: the same table rendered
  for reading / for the paper (model name shown once per block).
- `pruning_completeness.csv`: one row per experiment with its status and reason.
- `pruning_skipped.csv`: skipped experiments with reasons.
- `pruning_failed.csv`: failed experiments with reasons.
- `pruning_summary.csv`: per (dataset, method, pruning_rate) aggregates with
  ratios against each model's Dense row.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from riskaware_pruning.pruning.results import DENSE_METHOD, MAIN_RESULT_FIELDNAMES

#: The paper's main comparison table: exactly these methods, in this order.
#: Every other completed method (RiskAwareTaylorV1/V2 ablations, the
#: RiskAwareTaylor-*Only/-Full component variants, DepGraph, legacy names)
#: goes to the separate ablations table instead.
MAIN_METHOD_ORDER = [DENSE_METHOD, 'Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']

#: Preferred method order inside one model block; unknown methods sort after
#: these, alphabetically. Dense always comes first.
METHOD_ORDER = [
    *MAIN_METHOD_ORDER,
    'RiskAwareTaylor-Full', 'RiskAwareTaylor-StressOnly',
    'RiskAwareTaylor-DownsideOnly', 'RiskAwareTaylor-PnLOnly',
    'RiskAwareTaylorV1', 'RiskAware',
    'RiskAwareTaylorV2', 'RiskAwareTaylorV2-Full', 'RiskAwareTaylorV2-StressOnly',
    'RiskAwareTaylorV2-DownsideOnly', 'RiskAwareTaylorV2-PnLOnly',
    'RiskAwareTaylorV3', 'DepGraph',
]

COMPARISON_FIELDS = [
    'dataset', 'model', 'method', 'pruning_rate', 'seed', 'params',
    'mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown',
    'latency_ms', 'energy_kwh', 'co2_kg',
]
COMPLETENESS_FIELDS = ['dataset', 'model', 'method', 'pruning_rate', 'seed', 'device', 'status', 'reason']
SKIPPED_FIELDS = ['dataset', 'model', 'method', 'pruning_rate', 'seed', 'device', 'skipped_reason']
FAILED_FIELDS = ['dataset', 'model', 'method', 'pruning_rate', 'seed', 'device', 'failure_reason']
SUMMARY_FIELDS = [
    'dataset', 'method', 'pruning_rate',
    'n_completed', 'n_skipped', 'n_failed',
    'mean_mse', 'mean_mse_ratio_vs_dense',
    'mean_directional_accuracy',
    'mean_achieved_parameter_sparsity',
    'mean_latency_ratio_vs_dense',
]

#: Rendered (md/tex) comparison table: column header -> CSV field.
TABLE_COLUMNS = [
    ('Model', 'model'),
    ('Method', 'method'),
    ('Rate', 'pruning_rate'),
    ('Params', 'params'),
    ('MSE', 'mse'),
    ('MAE', 'mae'),
    ('DA', 'directional_accuracy'),
    ('Sortino', 'sortino_ratio'),
    ('MDD', 'max_drawdown'),
    ('Latency (ms)', 'latency_ms'),
    ('Energy (kWh)', 'energy_kwh'),
    ('CO2 (kg)', 'co2_kg'),
]


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan


def _method_rank(method: str) -> tuple[int, str]:
    try:
        return (METHOD_ORDER.index(method), '')
    except ValueError:
        return (len(METHOD_ORDER), method)


def _block_sorted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order rows as model blocks: dataset, then model (first appearance in
    the CSV, i.e. run order), then Dense/methods, then pruning rate."""
    dataset_order: dict[str, int] = {}
    model_order: dict[str, int] = {}
    for row in rows:
        dataset_order.setdefault(row.get('dataset', ''), len(dataset_order))
        model_order.setdefault(row.get('model', ''), len(model_order))
    return sorted(
        rows,
        key=lambda row: (
            dataset_order[row.get('dataset', '')],
            model_order[row.get('model', '')],
            _method_rank(row.get('method', '')),
            _to_float(row.get('pruning_rate')),
        ),
    )


def _cell(row: dict[str, Any], field: str) -> str:
    """Render one table cell; missing/NaN becomes an em-dash placeholder."""
    raw = (row.get(field) or '').strip()
    if field in {'model', 'method'}:
        return raw
    if raw in {'', 'NaN'}:
        return '--'
    value = _to_float(raw)
    if not math.isfinite(value):
        return raw
    if field == 'params':
        return str(int(value))
    return format(value, '.4g')


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown(rows: list[dict[str, Any]], title: str = 'Pruning comparison') -> str:
    """One markdown table per dataset; model name shown once per block."""
    lines = [f'# {title} (completed rows only)', '']
    for dataset in dict.fromkeys(row.get('dataset', '') for row in rows):
        dataset_rows = [row for row in rows if row.get('dataset') == dataset]
        lines += [f'## {dataset}', '']
        lines.append('| ' + ' | '.join(header for header, _ in TABLE_COLUMNS) + ' |')
        lines.append('|' + '|'.join('---' for _ in TABLE_COLUMNS) + '|')
        previous_model = None
        for row in dataset_rows:
            cells = [_cell(row, field) for _, field in TABLE_COLUMNS]
            if row.get('model') == previous_model:
                cells[0] = ''
            previous_model = row.get('model')
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def _render_latex(rows: list[dict[str, Any]]) -> str:
    """One booktabs table per dataset, model blocks separated by \\midrule."""
    column_spec = 'll' + 'r' * (len(TABLE_COLUMNS) - 2)
    lines = ['% Auto-generated by src/riskaware_pruning/pruning/report.py -- do not edit by hand.']
    for dataset in dict.fromkeys(row.get('dataset', '') for row in rows):
        dataset_rows = [row for row in rows if row.get('dataset') == dataset]
        lines += [
            '\\begin{table}[t]',
            '\\centering',
            f'\\caption{{Pruning comparison on {dataset}.}}',
            f'\\label{{tab:pruning_{dataset.lower()}}}',
            '\\resizebox{\\textwidth}{!}{%',
            f'\\begin{{tabular}}{{{column_spec}}}',
            '\\toprule',
            ' & '.join(header for header, _ in TABLE_COLUMNS) + ' \\\\',
            '\\midrule',
        ]
        previous_model = None
        for row in dataset_rows:
            cells = [_cell(row, field) for _, field in TABLE_COLUMNS]
            if row.get('model') == previous_model:
                cells[0] = ''
            elif previous_model is not None:
                lines.append('\\midrule')
            previous_model = row.get('model')
            lines.append(' & '.join(cells) + ' \\\\')
        lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table}', '']
    return '\n'.join(lines)


def generate_pruning_reports(output_root: str | Path) -> dict[str, Path]:
    """Regenerate all pruning reports from the main pruning CSV."""
    output_root = Path(output_root)
    reports_dir = output_root / 'reports'
    pruning_csv = output_root / 'all_model_results_pruning.csv'
    rows: list[dict[str, Any]] = []
    if pruning_csv.exists():
        with pruning_csv.open('r', encoding='utf-8', newline='') as fh:
            rows = [{field: row.get(field) for field in MAIN_RESULT_FIELDNAMES} for row in csv.DictReader(fh)]
    rows = _block_sorted(rows)

    completed = [row for row in rows if row.get('status') == 'completed']
    # Main paper table: Dense + the main methods only; every other completed
    # method (ablations, component variants, legacy names) is reported apart.
    comparison = [row for row in completed if row.get('method') in MAIN_METHOD_ORDER]
    ablations = [row for row in completed if row.get('method') not in MAIN_METHOD_ORDER]

    completeness = [
        {**row, 'reason': row.get('failure_reason') or row.get('skipped_reason') or ''}
        for row in rows
    ]
    skipped = [row for row in rows if row.get('status') == 'skipped']
    failed = [row for row in rows if row.get('status') == 'failed']

    # Dense baselines keyed by (dataset, model, seed) for ratio columns.
    dense_by_model = {
        (row.get('dataset'), row.get('model'), row.get('seed')): row
        for row in completed
        if row.get('method') == DENSE_METHOD
    }

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row.get('dataset', ''), row.get('method', ''), row.get('pruning_rate', '')), []).append(row)
    summary: list[dict[str, Any]] = []
    for (dataset, method, rate), group in sorted(groups.items()):
        group_completed = [row for row in group if row.get('status') == 'completed']
        mse_ratios: list[float] = []
        latency_ratios: list[float] = []
        for row in group_completed:
            dense = dense_by_model.get((row.get('dataset'), row.get('model'), row.get('seed')))
            if dense is None:
                continue
            dense_mse = _to_float(dense.get('mse'))
            row_mse = _to_float(row.get('mse'))
            if math.isfinite(row_mse) and math.isfinite(dense_mse) and dense_mse != 0:
                mse_ratios.append(row_mse / dense_mse)
            dense_latency = _to_float(dense.get('latency_ms'))
            row_latency = _to_float(row.get('latency_ms'))
            if math.isfinite(row_latency) and math.isfinite(dense_latency) and dense_latency != 0:
                latency_ratios.append(row_latency / dense_latency)
        summary.append(
            {
                'dataset': dataset,
                'method': method,
                'pruning_rate': rate,
                'n_completed': len(group_completed),
                'n_skipped': sum(1 for row in group if row.get('status') == 'skipped'),
                'n_failed': sum(1 for row in group if row.get('status') == 'failed'),
                'mean_mse': _mean([_to_float(row.get('mse')) for row in group_completed]),
                'mean_mse_ratio_vs_dense': _mean(mse_ratios),
                'mean_directional_accuracy': _mean(
                    [_to_float(row.get('directional_accuracy')) for row in group_completed]
                ),
                'mean_achieved_parameter_sparsity': _mean(
                    [_to_float(row.get('achieved_parameter_sparsity')) for row in group_completed]
                ),
                'mean_latency_ratio_vs_dense': _mean(latency_ratios),
            }
        )

    paths = {
        'comparison': reports_dir / 'pruning_comparison.csv',
        'comparison_md': reports_dir / 'pruning_comparison.md',
        'comparison_tex': reports_dir / 'pruning_comparison.tex',
        'comparison_ablations': reports_dir / 'pruning_comparison_ablations.csv',
        'comparison_ablations_md': reports_dir / 'pruning_comparison_ablations.md',
        'completeness': reports_dir / 'pruning_completeness.csv',
        'skipped': reports_dir / 'pruning_skipped.csv',
        'failed': reports_dir / 'pruning_failed.csv',
        'summary': reports_dir / 'pruning_summary.csv',
    }
    _write_csv(paths['comparison'], COMPARISON_FIELDS, comparison)
    reports_dir.mkdir(parents=True, exist_ok=True)
    paths['comparison_md'].write_text(_render_markdown(comparison), encoding='utf-8')
    paths['comparison_tex'].write_text(_render_latex(comparison), encoding='utf-8')
    _write_csv(paths['comparison_ablations'], COMPARISON_FIELDS, ablations)
    paths['comparison_ablations_md'].write_text(
        _render_markdown(ablations, title='Pruning comparison — ablation/experimental methods'), encoding='utf-8'
    )
    _write_csv(paths['completeness'], COMPLETENESS_FIELDS, completeness)
    _write_csv(paths['skipped'], SKIPPED_FIELDS, skipped)
    _write_csv(paths['failed'], FAILED_FIELDS, failed)
    _write_csv(paths['summary'], SUMMARY_FIELDS, summary)
    return paths
