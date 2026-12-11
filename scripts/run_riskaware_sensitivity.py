#!/usr/bin/env python
"""One-at-a-time (OAT) hyperparameter sensitivity study for RiskAwareTaylor.

Starting from the final global configuration in
`configs/pruning/risk_aware_taylor.yaml` (selected on validation metrics by
the sweep scripts), each hyperparameter is varied one at a time while every
other one stays at its default. For every (model, parameter, value) the
registered dense checkpoint is pruned with RiskAwareTaylor and the masked
model is evaluated on the test split, exactly like the main pipeline. This is
a robustness report of the already-fixed final method, not hyperparameter
selection: no configuration choice is made from these numbers.

All results are written under `outputs/sensitivity/` and figures under
`outputs/figures/sensitivity/`; the main results CSV
(`outputs/all_model_results_pruning.csv`) and the main pruned checkpoints are
never touched.

Writes:
- outputs/sensitivity/risk_aware_taylor_sensitivity.csv          (per model x run)
- outputs/sensitivity/risk_aware_taylor_sensitivity_summary.csv  (per param x value, across models)
- outputs/figures/sensitivity/sensitivity_<param>.png            (one figure per parameter)

Example:
    python scripts/run_riskaware_sensitivity.py --seed 42 --device cuda \
        --dataset SP500 --models TimeMixer TimesNet --pruning_rate 0.2 \
        --latency_repeats 30 --no_energy

Use --dry_run to only print the planned runs without executing anything.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
if _TSLIB_ROOT.exists() and str(_TSLIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSLIB_ROOT))

from train_all_models import DATASETS, MODELS  # noqa: E402

METHOD = 'RiskAwareTaylor'
EVAL_SPLIT = 'test'
BASELINE_PARAM = 'default_config'
BASELINE_VALUE = 'default'

#: Final-config default per varied hyperparameter (must match
#: configs/pruning/risk_aware_taylor.yaml, asserted at startup).
OAT_DEFAULTS: dict[str, Any] = {
    'calibration_batches': 32,
    'volatility_window': 20,
    'stress_percentile': 80,
    'lambda_stress': 2.0,
    'downside_quantile': 0.20,
    'lambda_downside': 2.0,
    'k_position': 25.0,
    'lambda_unique_risk': 1.0,
    'orthogonalization': 'difference',
}

#: Alternative values tried one at a time (the default itself comes from the
#: shared baseline run, so it is not repeated here).
OAT_GRID: dict[str, list[Any]] = {
    # The SP500 val split yields only ~24 batches at batch_size 32, so values
    # above the default cannot differ from it; vary downward only.
    'calibration_batches': [8, 16],
    'volatility_window': [10, 40],
    'stress_percentile': [70, 90],
    'lambda_stress': [1.0, 3.0],
    'downside_quantile': [0.10, 0.30],
    'lambda_downside': [1.0, 3.0],
    'k_position': [10.0, 50.0],
    'lambda_unique_risk': [0.5, 1.5],
    'orthogonalization': ['residual'],
}

RESULT_FIELDS = [
    'dataset', 'model', 'method', 'pruning_rate', 'seed', 'split', 'device',
    'param', 'value', 'is_default', 'status',
    'mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown',
    'mse_ratio_vs_default', 'sortino_delta_vs_default', 'max_drawdown_delta_vs_default',
    'latency_ms_dense', 'latency_ms_pruned', 'energy_kwh', 'co2_kg',
    'achieved_parameter_sparsity', 'budget_error_fraction',
    'pred_risk_spearman', 'pred_unique_risk_spearman', 'taylor_riskaware_jaccard',
    'risk_protected_group_count', 'failure_reason',
]

SUMMARY_FIELDS = [
    'param', 'value', 'is_default', 'n_models',
    'mean_mse', 'mean_sortino_ratio', 'mean_max_drawdown',
    'mean_mse_ratio_vs_default', 'mean_sortino_delta_vs_default',
    'mean_max_drawdown_delta_vs_default',
    'n_sortino_improved', 'n_max_drawdown_improved',
    'mean_taylor_riskaware_jaccard',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda', help='Pruning and evaluation device (CUDA needs CUBLAS_WORKSPACE_CONFIG=:4096:8).')
    parser.add_argument('--dataset', default='SP500')
    parser.add_argument('--models', nargs='+', default=[display for display, _ in MODELS])
    parser.add_argument('--pruning_rate', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--latency_repeats', type=int, default=30)
    parser.add_argument('--latency_warmup', type=int, default=20)
    parser.add_argument('--no_energy', action='store_true', help='Skip CodeCarbon energy/CO2 measurement.')
    parser.add_argument('--energy_batches', type=int, default=100)
    parser.add_argument(
        '--params', nargs='+', default=None,
        help=f'Only vary these hyperparameters (subset of {sorted(OAT_GRID)}); default: all.',
    )
    parser.add_argument('--dry_run', action='store_true', help='Only print the planned runs; execute nothing.')
    parser.add_argument('--output_root', default='outputs')
    return parser.parse_args()


def _resolve(requested: list[str], available: list[tuple[str, str]], kind: str) -> list[tuple[str, str]]:
    by_alias: dict[str, tuple[str, str]] = {}
    for display, key in available:
        by_alias[display.lower()] = (display, key)
        by_alias[key.lower()] = (display, key)
    selected: list[tuple[str, str]] = []
    for name in requested:
        alias = name.strip().lower()
        if alias not in by_alias:
            raise SystemExit(f'Unknown {kind} {name!r}. Available: {sorted({d for d, _ in available})}')
        if by_alias[alias] not in selected:
            selected.append(by_alias[alias])
    return selected


def _planned_runs(params: list[str]) -> list[tuple[str, Any]]:
    """(param, value) pairs in execution order; the shared baseline comes first."""
    runs: list[tuple[str, Any]] = [(BASELINE_PARAM, BASELINE_VALUE)]
    for param in params:
        for value in OAT_GRID[param]:
            runs.append((param, value))
    return runs


def _run_label(param: str, value: Any) -> str:
    return 'default' if param == BASELINE_PARAM else f'{param}_{value}'


def _prune_and_evaluate(
    config_overrides: dict[str, Any],
    dataset: str,
    model_display: str,
    model_key: str,
    dense_checkpoint: Path,
    args: argparse.Namespace,
    options: Any,
    work_dir: Path,
) -> dict[str, Any]:
    """Prune the dense checkpoint with one config; full test-split evaluation."""
    import torch

    from riskaware_pruning.evaluation.evaluate import evaluate_checkpoint, load_model_from_checkpoint
    from riskaware_pruning.evaluation.latency import benchmark_checkpoint_latency_pair
    from riskaware_pruning.pruning.methods import PruningContext
    from riskaware_pruning.pruning.pipeline import _calibration_batches
    from riskaware_pruning.pruning.registry import get_pruning_method, load_method_config
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    configure_deterministic_evaluation()
    torch.manual_seed(options.seed)
    model, dense_payload = load_model_from_checkpoint(
        dense_checkpoint, model_name=model_key, device=options.pruning_device, use_model_object=False
    )
    method_config = {**load_method_config(METHOD, options.config_dir), **config_overrides}
    context = PruningContext(
        dataset=dataset,
        model_display=model_display,
        model_key=model_key,
        seed=options.seed,
        device=options.pruning_device,
        method_config=method_config,
        calibration_batches=_calibration_batches(dense_payload, options, method_config),
    )
    outcome = get_pruning_method(METHOD)(model, args.pruning_rate, context)

    outcome.model.to('cpu')  # device-independent checkpoint
    work_dir.mkdir(parents=True, exist_ok=True)
    pruned_checkpoint = work_dir / 'model.pt'
    payload = {
        'model_state_dict': outcome.model.state_dict(),
        'model_object': outcome.model,
        'model_config': dense_payload.get('model_config'),
        'config': dense_payload.get('config'),
        'scaler_metadata': dense_payload.get('scaler_metadata'),
        'dataset_metadata': dense_payload.get('dataset_metadata'),
        'pruning_method': outcome.method,
        'target_sparsity': args.pruning_rate,
        'achieved_sparsity': outcome.budget.achieved_parameter_sparsity,
    }
    torch.save(payload, pruned_checkpoint)

    evaluation = evaluate_checkpoint(
        pruned_checkpoint,
        split=EVAL_SPLIT,
        model_name=model_key,
        device=options.device,
        batch_size=args.batch_size,
    )
    dense_latency, pruned_latency = benchmark_checkpoint_latency_pair(
        dense_checkpoint,
        pruned_checkpoint,
        model_name=model_key,
        batch_size=args.batch_size,
        warmup=args.latency_warmup,
        repeats=args.latency_repeats,
        device=options.device,
    )
    energy_kwh = math.nan
    co2_kg = math.nan
    if not args.no_energy:
        from riskaware_pruning.evaluation.energy import benchmark_checkpoint_energy

        energy = benchmark_checkpoint_energy(
            pruned_checkpoint,
            model_name=model_key,
            batch_size=args.batch_size,
            num_batches=args.energy_batches,
            device=options.device,
            emissions_output_dir=Path(args.output_root) / 'sensitivity' / 'codecarbon',
        )
        energy_kwh = energy.get('energy_kwh', math.nan)
        co2_kg = energy.get('co2_kg', math.nan)

    reporting = outcome.details.get('reporting') or {}
    return {
        'mse': evaluation.get('mse'),
        'mae': evaluation.get('mae'),
        'directional_accuracy': evaluation.get('directional_accuracy'),
        'sortino_ratio': evaluation.get('strategy_sortino_ratio'),
        'max_drawdown': evaluation.get('strategy_max_drawdown'),
        'latency_ms_dense': dense_latency.get('latency_median_ms'),
        'latency_ms_pruned': pruned_latency.get('latency_median_ms'),
        'energy_kwh': energy_kwh,
        'co2_kg': co2_kg,
        'achieved_parameter_sparsity': outcome.budget.achieved_parameter_sparsity,
        'budget_error_fraction': outcome.budget.budget_error_fraction,
        'pred_risk_spearman': reporting.get('pred_risk_spearman'),
        'pred_unique_risk_spearman': reporting.get('pred_unique_risk_spearman'),
        'taylor_riskaware_jaccard': reporting.get('taylor_riskaware_jaccard'),
        'risk_protected_group_count': reporting.get('risk_protected_group_count'),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fieldnames} for row in rows)


def _completed(rows: list[dict[str, Any]], param: str, value: Any) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if row.get('status') == 'completed' and row.get('param') == param and row.get('value') == value
    ]


def _mean(values: list[Any]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.mean(finite) if finite else None


def build_summary(rows: list[dict[str, Any]], params: list[str]) -> list[dict[str, Any]]:
    """Per (param, value) aggregate across models; the baseline run supplies
    each parameter's default-value row."""
    summary: list[dict[str, Any]] = []
    for param in params:
        values = [(OAT_DEFAULTS[param], True)] + [(value, False) for value in OAT_GRID[param]]
        for value, is_default in values:
            matching = (
                _completed(rows, BASELINE_PARAM, BASELINE_VALUE)
                if is_default
                else _completed(rows, param, value)
            )
            if not matching:
                continue
            sortino_deltas = [row.get('sortino_delta_vs_default') for row in matching]
            drawdown_deltas = [row.get('max_drawdown_delta_vs_default') for row in matching]
            summary.append(
                {
                    'param': param,
                    'value': value,
                    'is_default': is_default,
                    'n_models': len(matching),
                    'mean_mse': _mean([row.get('mse') for row in matching]),
                    'mean_sortino_ratio': _mean([row.get('sortino_ratio') for row in matching]),
                    'mean_max_drawdown': _mean([row.get('max_drawdown') for row in matching]),
                    'mean_mse_ratio_vs_default': _mean([row.get('mse_ratio_vs_default') for row in matching]),
                    'mean_sortino_delta_vs_default': _mean(sortino_deltas),
                    'mean_max_drawdown_delta_vs_default': _mean(drawdown_deltas),
                    'n_sortino_improved': sum(1 for v in sortino_deltas if v is not None and v > 0),
                    # strategy_max_drawdown is a positive magnitude: negative delta = shallower.
                    'n_max_drawdown_improved': sum(1 for v in drawdown_deltas if v is not None and v < 0),
                    'mean_taylor_riskaware_jaccard': _mean(
                        [row.get('taylor_riskaware_jaccard') for row in matching]
                    ),
                }
            )
    return summary


def generate_figures(
    rows: list[dict[str, Any]], params: list[str], fig_dir: Path, dataset: str, pruning_rate: float
) -> list[Path]:
    """One figure per hyperparameter: mean across models (bar) plus per-model
    points, for MSE ratio / Sortino delta / max-drawdown delta vs the default
    configuration."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('WARNING: matplotlib is not installed; skipping sensitivity figures.')
        return []

    bar_color = '#2a78d6'
    dot_color = '#5c6470'
    text_color = '#1f2430'
    panels = [
        ('mse_ratio_vs_default', 'Test MSE ratio vs default', 1.0),
        ('sortino_delta_vs_default', 'Sortino ratio Δ vs default', 0.0),
        ('max_drawdown_delta_vs_default', 'Max drawdown Δ vs default\n(negative = shallower)', 0.0),
    ]

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for param in params:
        values = [(OAT_DEFAULTS[param], True)] + [(value, False) for value in OAT_GRID[param]]
        try:
            values.sort(key=lambda item: float(item[0]))
        except (TypeError, ValueError):
            values.sort(key=lambda item: str(item[0]))
        per_value: list[tuple[str, list[dict[str, Any]]]] = []
        for value, is_default in values:
            matching = (
                _completed(rows, BASELINE_PARAM, BASELINE_VALUE)
                if is_default
                else _completed(rows, param, value)
            )
            label = f'{value:g}' if isinstance(value, (int, float)) else str(value)
            per_value.append((label + ('\n(default)' if is_default else ''), matching))
        if not any(matching for _, matching in per_value):
            continue

        fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.4))
        for ax, (metric, title, reference) in zip(axes, panels):
            positions = range(len(per_value))
            means = [_mean([row.get(metric) for row in matching]) for _, matching in per_value]
            ax.axhline(reference, color='#9aa1ab', linewidth=1, linestyle='--', zorder=1)
            ax.bar(
                positions,
                [0.0 if m is None else m - (reference if metric == 'mse_ratio_vs_default' else 0.0) for m in means],
                bottom=reference if metric == 'mse_ratio_vs_default' else 0.0,
                width=0.55,
                color=bar_color,
                zorder=2,
                label='mean across models',
            )
            for position, (_, matching) in zip(positions, per_value):
                points = [row.get(metric) for row in matching]
                points = [float(p) for p in points if p is not None and math.isfinite(float(p))]
                ax.scatter(
                    [position] * len(points), points, s=18, color=dot_color, zorder=3,
                    label='per model' if position == 0 else None,
                )
            ax.set_xticks(list(positions))
            ax.set_xticklabels([label for label, _ in per_value], color=text_color)
            ax.set_title(title, fontsize=10, color=text_color)
            ax.tick_params(colors=text_color, labelsize=9)
            ax.grid(axis='y', color='#e3e6ea', linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
        axes[0].legend(loc='best', fontsize=8, frameon=False)
        fig.suptitle(
            f'{METHOD} sensitivity: {param} ({dataset}, rate {pruning_rate:g}, split {EVAL_SPLIT})',
            fontsize=11, color=text_color,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        path = fig_dir / f'sensitivity_{param}.png'
        fig.savefig(path, dpi=200)
        plt.close(fig)
        saved.append(path)
    return saved


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)
    args = parse_args()

    if args.params:
        unknown = sorted(set(args.params) - set(OAT_GRID))
        if unknown:
            raise SystemExit(f'Unknown --params {unknown}. Available: {sorted(OAT_GRID)}')
        params = [param for param in OAT_GRID if param in set(args.params)]
    else:
        params = list(OAT_GRID)

    datasets = _resolve([args.dataset], DATASETS, 'dataset')
    models = _resolve(args.models, MODELS, 'model')
    dataset = datasets[0][0]
    runs = _planned_runs(params)

    print(
        f'{METHOD} OAT sensitivity: {len(runs)} run(s)/model x {len(models)} model(s) on {dataset}, '
        f'rate={args.pruning_rate:g}, split={EVAL_SPLIT!r}, device={args.device}, seed={args.seed}, '
        f'energy={"off" if args.no_energy else "on"}.'
    )
    if args.dry_run:
        print('\nDry run only; planned runs per model (baseline first):')
        for param, value in runs:
            print(f'  - {param} = {value}')
        print(f'\nModels: {[display for display, _ in models]}')
        print('Nothing was executed.')
        return 0

    from riskaware_pruning.pruning.pipeline import PipelineOptions, dense_checkpoint_path, prepare_dense_context
    from riskaware_pruning.pruning.registry import load_method_config
    from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device

    device = resolve_device(args.device)
    if device.type == 'cuda':
        require_cuda_determinism_env(device)

    options = PipelineOptions(
        output_root=Path(args.output_root),
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        config_dir=PROJECT_ROOT / 'configs' / 'pruning',
    )

    # The OAT defaults must be the shipped final config, otherwise the study
    # would report sensitivity around the wrong operating point.
    final_config = load_method_config(METHOD, options.config_dir)
    for param, default in OAT_DEFAULTS.items():
        configured = final_config.get(param)
        if configured != default:
            raise SystemExit(
                f'OAT_DEFAULTS[{param!r}] = {default!r} does not match '
                f'configs/pruning/risk_aware_taylor.yaml ({configured!r}); update OAT_DEFAULTS.'
            )

    sensitivity_dir = Path(args.output_root) / 'sensitivity'
    work_root = sensitivity_dir / 'work'
    results_csv = sensitivity_dir / 'risk_aware_taylor_sensitivity.csv'
    summary_csv = sensitivity_dir / 'risk_aware_taylor_sensitivity_summary.csv'
    fig_dir = Path(args.output_root) / 'figures' / 'sensitivity'

    rows: list[dict[str, Any]] = []
    for model_index, (model_display, model_key) in enumerate(models, start=1):
        print(f'\n=== [{model_index}/{len(models)}] {dataset}/{model_display} ===')
        base = {
            'dataset': dataset, 'model': model_display, 'method': METHOD,
            'pruning_rate': args.pruning_rate, 'seed': args.seed, 'split': EVAL_SPLIT,
            'device': device.type,
        }
        context = prepare_dense_context(dataset, model_display, model_key, options)
        if not context.consistent:
            print(f'[{dataset}/{model_display}] dense consistency FAILED -> skipping model: {context.reason}')
            rows.extend(
                {**base, 'param': param, 'value': value, 'is_default': param == BASELINE_PARAM,
                 'status': 'skipped', 'failure_reason': context.reason}
                for param, value in runs
            )
            _write_csv(results_csv, RESULT_FIELDS, rows)
            continue
        print(f'[{dataset}/{model_display}] dense consistency: {context.status}')

        dense_checkpoint = dense_checkpoint_path(args.output_root, dataset, model_display)
        baseline: dict[str, Any] | None = None
        for run_index, (param, value) in enumerate(runs, start=1):
            row = {**base, 'param': param, 'value': value, 'is_default': param == BASELINE_PARAM}
            overrides = {} if param == BASELINE_PARAM else {param: value}
            print(f'[{dataset}/{model_display}] run {run_index}/{len(runs)}: {param} = {value} ...')
            try:
                result = _prune_and_evaluate(
                    overrides, dataset, model_display, model_key, dense_checkpoint,
                    args, options, work_root / dataset / model_display / _run_label(param, value),
                )
                row.update(result)
                row['status'] = 'completed'
                if param == BASELINE_PARAM:
                    baseline = result
                if baseline is not None:
                    if result['mse'] is not None and baseline['mse']:
                        row['mse_ratio_vs_default'] = result['mse'] / baseline['mse']
                    if result['sortino_ratio'] is not None and baseline['sortino_ratio'] is not None:
                        row['sortino_delta_vs_default'] = result['sortino_ratio'] - baseline['sortino_ratio']
                    if result['max_drawdown'] is not None and baseline['max_drawdown'] is not None:
                        row['max_drawdown_delta_vs_default'] = result['max_drawdown'] - baseline['max_drawdown']
            except Exception as exc:  # noqa: BLE001 - one run must not stop the study
                traceback.print_exc()
                row.update({'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
                if param == BASELINE_PARAM:
                    print(
                        f'[{dataset}/{model_display}] baseline run failed; vs-default deltas '
                        'will be blank for this model.'
                    )
            rows.append(row)
            print(f'[{dataset}/{model_display}] {param} = {value}: {row["status"]}')
            _write_csv(results_csv, RESULT_FIELDS, rows)

    summary = build_summary(rows, params)
    _write_csv(summary_csv, SUMMARY_FIELDS, summary)
    figures = generate_figures(rows, params, fig_dir, dataset, args.pruning_rate)

    completed = sum(1 for row in rows if row.get('status') == 'completed')
    print(f'\nSensitivity study finished: {completed}/{len(rows)} runs completed.')
    print(f'Results: {results_csv} ({len(rows)} rows)')
    print(f'Summary: {summary_csv} ({len(summary)} rows)')
    for path in figures:
        print(f'Figure: {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
