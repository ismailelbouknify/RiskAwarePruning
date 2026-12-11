#!/usr/bin/env python
"""Validation-only hyperparameter sweep for RiskAwareTaylor (final method).

For every requested (dataset, model) and every hyperparameter combination,
prunes the registered dense checkpoint with RiskAwareTaylor and evaluates
the masked model on the VALIDATION split only. A Taylor baseline is pruned and
evaluated on the same validation split for reference. The test split is never
touched, so no test leakage can occur: selection among combos must be done on
these validation metrics (MSE should not degrade much vs Taylor; Sortino and
max drawdown should improve vs Taylor), with ONE global config for all models.

Writes:
- outputs/sweeps/risk_aware_taylor_val_sweep.csv        (per model x combo)
- outputs/sweeps/risk_aware_taylor_val_sweep_summary.csv (per combo, averaged)

Example:
    python scripts/sweep_risk_aware_taylor_val.py --seed 42 --device cuda \
        --datasets SP500 --models TimeMixer TimesNet --pruning_rate 0.2
"""

from __future__ import annotations

import argparse
import csv
import itertools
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

VAL_SPLIT = 'val'  # the whole point of this script: never the test split

METHOD = 'RiskAwareTaylor'

SWEEP_GRID: dict[str, list[Any]] = {
    'orthogonalization': ['difference', 'residual'],
    'lambda_unique_risk': [0.8, 1.0, 1.2, 1.5],
    'downside_quantile': [0.10, 0.20, 0.30],
    'stress_percentile': [70, 80, 90],
    'calibration_batches': [16, 32],
}

RESULT_FIELDS = [
    'dataset', 'model', 'method', 'pruning_rate', 'seed', 'split', 'status',
    *SWEEP_GRID.keys(),
    'val_mse', 'val_sortino_ratio', 'val_max_drawdown',
    'taylor_val_mse', 'taylor_val_sortino_ratio', 'taylor_val_max_drawdown',
    'val_mse_ratio_vs_taylor', 'val_sortino_delta_vs_taylor', 'val_max_drawdown_delta_vs_taylor',
    'achieved_parameter_sparsity', 'budget_error_fraction',
    'pred_risk_spearman', 'pred_unique_risk_spearman', 'taylor_riskaware_jaccard', 'failure_reason',
]

SUMMARY_FIELDS = [
    *SWEEP_GRID.keys(),
    'n_models',
    'mean_val_mse_ratio_vs_taylor',
    'mean_val_sortino_delta_vs_taylor',
    'mean_val_max_drawdown_delta_vs_taylor',
    'n_sortino_improved', 'n_max_drawdown_improved',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda', help='Pruning and evaluation device.')
    parser.add_argument('--datasets', nargs='+', default=['SP500'])
    parser.add_argument('--models', nargs='+', default=[display for display, _ in MODELS])
    parser.add_argument('--pruning_rate', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output_root', default='outputs')
    parser.add_argument(
        '--max_combos', type=int, default=0,
        help='If > 0, only run the first N grid combinations (for smoke-testing the sweep itself).',
    )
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


def _prune_and_evaluate_on_val(
    method: str,
    config_overrides: dict[str, Any],
    dataset: str,
    model_display: str,
    model_key: str,
    pruning_rate: float,
    options: Any,
    work_dir: Path,
) -> dict[str, Any]:
    """Prune the dense checkpoint with one method/config; evaluate on val only."""
    import torch

    from riskaware_pruning.evaluation.evaluate import evaluate_checkpoint, load_model_from_checkpoint
    from riskaware_pruning.pruning.methods import PruningContext
    from riskaware_pruning.pruning.pipeline import _calibration_batches, dense_checkpoint_path
    from riskaware_pruning.pruning.registry import get_pruning_method, load_method_config
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    configure_deterministic_evaluation()
    torch.manual_seed(options.seed)
    checkpoint = dense_checkpoint_path(options.output_root, dataset, model_display)
    model, dense_payload = load_model_from_checkpoint(
        checkpoint, model_name=model_key, device=options.pruning_device, use_model_object=False
    )
    method_config = {**load_method_config(method, options.config_dir), **config_overrides}
    context = PruningContext(
        dataset=dataset,
        model_display=model_display,
        model_key=model_key,
        seed=options.seed,
        device=options.pruning_device,
        method_config=method_config,
        calibration_batches=_calibration_batches(dense_payload, options, method_config),
    )
    outcome = get_pruning_method(method)(model, pruning_rate, context)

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
        'target_sparsity': pruning_rate,
        'achieved_sparsity': outcome.budget.achieved_parameter_sparsity,
    }
    torch.save(payload, pruned_checkpoint)
    evaluation = evaluate_checkpoint(
        pruned_checkpoint,
        split=VAL_SPLIT,
        model_name=model_key,
        device=options.device,
        batch_size=options.batch_size,
    )
    reporting = outcome.details.get('reporting') or {}
    return {
        'val_mse': evaluation.get('mse'),
        'val_sortino_ratio': evaluation.get('strategy_sortino_ratio'),
        'val_max_drawdown': evaluation.get('strategy_max_drawdown'),
        'achieved_parameter_sparsity': outcome.budget.achieved_parameter_sparsity,
        'budget_error_fraction': outcome.budget.budget_error_fraction,
        'pred_risk_spearman': reporting.get('pred_risk_spearman'),
        'pred_unique_risk_spearman': reporting.get('pred_unique_risk_spearman'),
        'taylor_riskaware_jaccard': reporting.get('taylor_riskaware_jaccard'),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fieldnames} for row in rows)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)
    args = parse_args()

    from riskaware_pruning.pruning.pipeline import PipelineOptions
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
    datasets = _resolve(args.datasets, DATASETS, 'dataset')
    models = _resolve(args.models, MODELS, 'model')

    combos = [dict(zip(SWEEP_GRID.keys(), values)) for values in itertools.product(*SWEEP_GRID.values())]
    if args.max_combos > 0:
        combos = combos[: args.max_combos]
    sweep_dir = Path(args.output_root) / 'sweeps'
    work_root = sweep_dir / 'risk_aware_taylor_val_work'
    print(
        f'Validation-only sweep: {len(combos)} combo(s) x {len(datasets)} dataset(s) x '
        f'{len(models)} model(s), split={VAL_SPLIT!r}, rate={args.pruning_rate:g}, device={device.type}.'
    )

    rows: list[dict[str, Any]] = []
    for dataset, _ in datasets:
        for model_display, model_key in models:
            base = {
                'dataset': dataset, 'model': model_display, 'pruning_rate': args.pruning_rate,
                'seed': args.seed, 'split': VAL_SPLIT,
            }
            try:
                taylor = _prune_and_evaluate_on_val(
                    'Taylor', {}, dataset, model_display, model_key, args.pruning_rate,
                    options, work_root / dataset / model_display / 'Taylor',
                )
            except Exception as exc:  # noqa: BLE001 - one model must not stop the sweep
                traceback.print_exc()
                rows.append({**base, 'method': 'Taylor', 'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
                continue
            print(
                f'[{dataset}/{model_display}] Taylor val baseline: mse={taylor["val_mse"]}, '
                f'sortino={taylor["val_sortino_ratio"]}, mdd={taylor["val_max_drawdown"]}'
            )
            taylor_reference = {
                'taylor_val_mse': taylor['val_mse'],
                'taylor_val_sortino_ratio': taylor['val_sortino_ratio'],
                'taylor_val_max_drawdown': taylor['val_max_drawdown'],
            }
            for index, combo in enumerate(combos):
                row = {**base, 'method': METHOD, **combo, **taylor_reference}
                try:
                    result = _prune_and_evaluate_on_val(
                        METHOD, dict(combo), dataset, model_display, model_key,
                        args.pruning_rate, options, work_root / dataset / model_display / f'combo_{index:03d}',
                    )
                    row.update(result)
                    row['status'] = 'completed'
                    if taylor['val_mse']:
                        row['val_mse_ratio_vs_taylor'] = result['val_mse'] / taylor['val_mse']
                    if result['val_sortino_ratio'] is not None and taylor['val_sortino_ratio'] is not None:
                        row['val_sortino_delta_vs_taylor'] = result['val_sortino_ratio'] - taylor['val_sortino_ratio']
                    if result['val_max_drawdown'] is not None and taylor['val_max_drawdown'] is not None:
                        # strategy_max_drawdown is a positive magnitude (smaller
                        # is better), so a negative delta = shallower drawdown.
                        row['val_max_drawdown_delta_vs_taylor'] = result['val_max_drawdown'] - taylor['val_max_drawdown']
                except Exception as exc:  # noqa: BLE001 - one combo must not stop the sweep
                    traceback.print_exc()
                    row.update({'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
                rows.append(row)
                print(f'[{dataset}/{model_display}] combo {index + 1}/{len(combos)} {combo}: {row["status"]}')
            _write_csv(sweep_dir / 'risk_aware_taylor_val_sweep.csv', RESULT_FIELDS, rows)

    # Per-combo aggregate across models: the global-config selection view.
    summary: list[dict[str, Any]] = []
    for combo in combos:
        matching = [
            row for row in rows
            if row.get('status') == 'completed' and all(row.get(key) == value for key, value in combo.items())
        ]
        if not matching:
            continue
        ratios = [row['val_mse_ratio_vs_taylor'] for row in matching if row.get('val_mse_ratio_vs_taylor') is not None]
        sortino = [row['val_sortino_delta_vs_taylor'] for row in matching if row.get('val_sortino_delta_vs_taylor') is not None]
        drawdown = [
            row['val_max_drawdown_delta_vs_taylor']
            for row in matching
            if row.get('val_max_drawdown_delta_vs_taylor') is not None
        ]
        summary.append(
            {
                **combo,
                'n_models': len(matching),
                'mean_val_mse_ratio_vs_taylor': statistics.mean(ratios) if ratios else None,
                'mean_val_sortino_delta_vs_taylor': statistics.mean(sortino) if sortino else None,
                'mean_val_max_drawdown_delta_vs_taylor': statistics.mean(drawdown) if drawdown else None,
                'n_sortino_improved': sum(1 for value in sortino if value > 0),
                'n_max_drawdown_improved': sum(1 for value in drawdown if value < 0),
            }
        )
    _write_csv(sweep_dir / 'risk_aware_taylor_val_sweep_summary.csv', SUMMARY_FIELDS, summary)
    print(f'Sweep rows: {sweep_dir / "risk_aware_taylor_val_sweep.csv"} ({len(rows)} rows)')
    print(f'Sweep summary: {sweep_dir / "risk_aware_taylor_val_sweep_summary.csv"} ({len(summary)} combos)')
    print(
        'Select ONE global config on validation metrics only (small MSE ratio, positive Sortino '
        'delta, negative max-drawdown delta vs Taylor); never select on test metrics.'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
