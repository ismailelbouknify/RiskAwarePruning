#!/usr/bin/env python
"""Sparsity sweep: Magnitude / Taylor / RiskAwareTaylor across pruning budgets.

For every (dataset, model, method, sparsity) the registered seed-42 dense
checkpoint is pruned once with the existing pipeline
(`riskaware_pruning.pruning.pipeline.run_experiment`: validation-split calibration,
parameter-matched masking, full test-split evaluation, no fine-tuning).
No pruning, metric, data, or model code is changed or reimplemented here.

The dense checkpoint of each (dataset, model) is first re-evaluated and
checked for strict dense consistency against the stored device-specific
reference (`prepare_dense_context`); if that fails, every run of that model is
recorded as failed.

Existing 20% rows in `outputs/all_model_results_pruning.csv` are reused
(not rerun) when they are provably compatible: completed, same seed, same
evaluation device, current protocol, pruned from the same dense checkpoint, and their stored
`metrics_pruned.json` matches the CSV row.

Results go only to `outputs/sparsity_sweep/sparsity_sweep_all_runs.csv`
(upserted after every run, so a rerun resumes); the main results CSV is never
touched. New pruned checkpoints are written to the standard
`outputs/pruned_checkpoints/{dataset}/{model}/{method}/rate_{r}_seed_{seed}/`.

Example:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/run_sparsity_sweep.py --device cuda
    python scripts/run_sparsity_sweep.py --device cuda --datasets SP500 --models LSTM \
        --methods RiskAwareTaylor --rates 0.3   # smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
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

from riskaware_pruning.study import EXPERIMENT_PROTOCOL, is_current_protocol  # noqa: E402
from train_all_models import MODELS  # noqa: E402

DATASETS = ['SP500', 'BTCUSD']
SWEEP_MODELS = ['TimeMixer', 'Informer', 'LSTM']
SWEEP_METHODS = ['Magnitude', 'Taylor', 'RiskAwareTaylor']
SWEEP_RATES = [0.1, 0.2, 0.3, 0.4, 0.5]
REUSE_RATE = 0.2

MAIN_CSV = PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv'
SWEEP_DIR = PROJECT_ROOT / 'outputs' / 'sparsity_sweep'
RUNS_CSV = SWEEP_DIR / 'sparsity_sweep_all_runs.csv'
LOG_PATH = SWEEP_DIR / 'sparsity_sweep_launch_log.jsonl'

#: Final paper RiskAwareTaylor configuration; asserted against the YAML at startup.
PAPER_RAT_CONFIG: dict[str, Any] = {
    'volatility_window': 20,
    'stress_percentile': 80,
    'downside_quantile': 0.20,
    'lambda_unique_risk': 1.0,
    'use_stress': True,
    'use_downside_tail': True,
    'use_pnl_downside': True,
    'aggregation': 'protective_unique_risk_max',
    'orthogonalization': 'difference',
    'calibration_split': 'val',
}

FIELDS = [
    'dataset', 'model', 'method', 'seed', 'target_sparsity',
    'achieved_parameter_sparsity', 'achieved_group_sparsity',
    'mse', 'mae', 'directional_accuracy', 'sortino_ratio', 'max_drawdown',
    'dense_mse', 'dense_mae', 'dense_directional_accuracy', 'dense_sortino_ratio', 'dense_max_drawdown',
    'status', 'source', 'failure_reason',
    'device', 'eval_split', 'dense_consistency', 'dense_checkpoint_path', 'pruned_checkpoint_path',
    'calibration_split', 'calibration_batches_requested',
    'total_prunable_parameters', 'target_parameter_budget', 'selected_parameter_budget',
    'budget_error_fraction', 'selected_group_count', 'total_group_count',
    'volatility_window', 'stress_percentile', 'downside_quantile', 'lambda_unique_risk',
    'use_stress', 'use_downside_tail', 'use_pnl_downside',
    'num_test_examples', 'fine_tuned', 'experiment_protocol', 'pruning_device', 'timestamp',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda', help='Must match the device of the reused 20%% rows (cuda).')
    parser.add_argument('--datasets', nargs='+', default=DATASETS)
    parser.add_argument('--models', nargs='+', default=SWEEP_MODELS)
    parser.add_argument('--methods', nargs='+', default=SWEEP_METHODS)
    parser.add_argument('--rates', nargs='+', type=float, default=SWEEP_RATES)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument(
        '--latency_repeats', type=int, default=5,
        help='Latency is not a sweep metric; the pipeline still benchmarks it, so keep it cheap.',
    )
    parser.add_argument('--latency_warmup', type=int, default=2)
    parser.add_argument('--no_reuse', action='store_true', help='Rerun the 20%% rows instead of reusing them.')
    parser.add_argument('--no_resume', action='store_true', help='Rerun rows already completed in the sweep CSV.')
    parser.add_argument('--output_root', default='outputs')
    return parser.parse_args()


def _rate_key(rate: float | str) -> str:
    return f'{float(rate):g}'


def _row_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (row['dataset'], row['model'], row['method'], str(row['seed']), _rate_key(row['target_sparsity']))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def _upsert(row: dict[str, Any]) -> None:
    """Replace-or-append one run row and rewrite the CSV atomically."""
    rows = {_row_key(r): r for r in _read_csv(RUNS_CSV)}
    rows[_row_key(row)] = {field: row.get(field) for field in FIELDS}
    order = {d: i for i, d in enumerate(DATASETS)}
    ordered = sorted(
        rows.values(),
        key=lambda r: (
            order.get(r['dataset'], 99),
            SWEEP_MODELS.index(r['model']) if r['model'] in SWEEP_MODELS else 99,
            SWEEP_METHODS.index(r['method']) if r['method'] in SWEEP_METHODS else 99,
            float(r['target_sparsity']),
        ),
    )
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RUNS_CSV.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    os.replace(tmp, RUNS_CSV)


def _log(record: dict[str, Any]) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(), **record}, default=str) + '\n')


def _assert_paper_rat_config(config_dir: Path) -> dict[str, Any]:
    from riskaware_pruning.pruning.registry import load_method_config
    from riskaware_pruning.pruning.risk_aware_taylor_v3 import DEFAULTS

    config = {**DEFAULTS, **load_method_config('RiskAwareTaylor', config_dir)}
    mismatches = {}
    for key, expected in PAPER_RAT_CONFIG.items():
        actual = config.get(key)
        same = math.isclose(float(actual), float(expected)) if isinstance(expected, float) else actual == expected
        if not same:
            mismatches[key] = (actual, expected)
    if mismatches:
        raise SystemExit(f'RiskAwareTaylor config differs from the paper configuration: {mismatches}')
    return config


def _dense_metrics(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        'dense_mse': evaluation.get('mse'),
        'dense_mae': evaluation.get('mae'),
        'dense_directional_accuracy': evaluation.get('directional_accuracy'),
        'dense_sortino_ratio': evaluation.get('strategy_sortino_ratio'),
        'dense_max_drawdown': evaluation.get('strategy_max_drawdown'),
    }


def _risk_columns(method: str, rat_config: dict[str, Any]) -> dict[str, Any]:
    if method != 'RiskAwareTaylor':
        return {}
    keys = ['volatility_window', 'stress_percentile', 'downside_quantile', 'lambda_unique_risk',
            'use_stress', 'use_downside_tail', 'use_pnl_downside']
    return {key: rat_config[key] for key in keys}


def _reusable_row(
    main_rows: list[dict[str, str]], context: Any, method: str, rate: float, options: Any
) -> tuple[dict[str, Any] | None, str]:
    """Return a sweep row built from a compatible existing 20% main-table row, else (None, reason)."""
    from riskaware_pruning.pruning.pipeline import pruned_checkpoint_dir

    seed, device = options.seed, options.device.type
    matches = [
        r for r in main_rows
        if r['dataset'] == context.dataset and r['model'] == context.model_display and r['method'] == method
        and _rate_key(r['pruning_rate']) == _rate_key(rate) and r['seed'].strip() == str(seed)
    ]
    if len(matches) != 1:
        return None, f'expected 1 main row, found {len(matches)}'
    row = matches[0]
    if row['status'] != 'completed':
        return None, f'main row status {row["status"]}'
    if row['device'] != device:
        return None, f'main row device {row["device"]} != {device}'

    out_dir = pruned_checkpoint_dir(options, context.dataset, context.model_display, method, rate, seed)
    meta_path, metrics_path = out_dir / 'pruning_metadata.json', out_dir / 'metrics_pruned.json'
    if not (meta_path.exists() and metrics_path.exists()):
        return None, f'missing stored metadata/metrics under {out_dir}'
    meta = json.loads(meta_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    if not is_current_protocol(meta, options.pruning_device.type):
        return None, 'stored run predates the current protocol or used another pruning device'
    if Path(meta['dense_checkpoint_path']).resolve() != Path(context.checkpoint_path).resolve():
        return None, f'dense checkpoint mismatch: {meta["dense_checkpoint_path"]}'
    if int(meta['seed']) != seed or meta['evaluation_device'] != device:
        return None, 'seed/device mismatch in pruning metadata'
    if float(meta['target_sparsity']) != rate:
        return None, 'target sparsity mismatch in pruning metadata'
    pairs = [('mse', 'mse'), ('mae', 'mae'), ('directional_accuracy', 'directional_accuracy'),
             ('sortino_ratio', 'strategy_sortino_ratio'), ('max_drawdown', 'strategy_max_drawdown')]
    for csv_key, json_key in pairs:
        if not math.isclose(float(row[csv_key]), float(metrics[json_key]), rel_tol=1e-9, abs_tol=1e-12):
            return None, f'{csv_key} in main CSV does not match stored metrics_pruned.json'
    if abs(float(meta['achieved_parameter_sparsity']) - float(row['achieved_parameter_sparsity'])) > 1e-9:
        return None, 'achieved sparsity mismatch between CSV and metadata'

    sweep_row = {
        'mse': metrics['mse'],
        'mae': metrics['mae'],
        'directional_accuracy': metrics['directional_accuracy'],
        'sortino_ratio': metrics['strategy_sortino_ratio'],
        'max_drawdown': metrics['strategy_max_drawdown'],
        'achieved_parameter_sparsity': meta['achieved_parameter_sparsity'],
        'achieved_group_sparsity': meta['achieved_group_sparsity'],
        'total_prunable_parameters': meta.get('total_prunable_parameters'),
        'target_parameter_budget': meta.get('target_parameter_budget'),
        'selected_parameter_budget': meta.get('selected_parameter_budget'),
        'budget_error_fraction': meta.get('budget_error_fraction'),
        'selected_group_count': meta.get('selected_group_count'),
        'total_group_count': meta.get('total_group_count'),
        'pruned_checkpoint_path': str(out_dir / 'model.pt'),
        'num_test_examples': metrics.get('num_test_examples'),
        'status': 'completed',
        'source': 'reused_main_20pct',
    }
    return sweep_row, 'ok'


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)
    args = parse_args()

    import torch

    from riskaware_pruning.pruning.pipeline import PipelineOptions, prepare_dense_context, run_experiment
    from riskaware_pruning.pruning.registry import canonical_method_name, load_method_config
    from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device

    device = resolve_device(args.device)
    if device.type == 'cuda':
        require_cuda_determinism_env(device)
        if not torch.cuda.is_available():
            raise SystemExit('CUDA requested but unavailable.')

    config_dir = PROJECT_ROOT / 'configs' / 'pruning'
    rat_config = _assert_paper_rat_config(config_dir)
    methods = [canonical_method_name(m) for m in args.methods]
    model_keys = {display: key for display, key in MODELS}
    for model in args.models:
        if model not in model_keys:
            raise SystemExit(f'Unknown model {model!r}; expected one of {sorted(model_keys)}')
    for rate in args.rates:
        if not 0.0 < rate < 1.0:
            raise SystemExit(f'rates must be in (0, 1); got {rate}')

    options = PipelineOptions(
        output_root=Path(args.output_root),
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        latency_repeats=args.latency_repeats,
        latency_warmup=args.latency_warmup,
        measure_energy=False,
        regenerate_dense_references=False,  # never overwrite: strict check against the stored reference
        config_dir=config_dir,
    )
    main_rows = _read_csv(MAIN_CSV)
    done = {} if args.no_resume else {
        _row_key(r): r for r in _read_csv(RUNS_CSV) if r['status'] == 'completed' and is_current_protocol(r, options.pruning_device.type)
    }
    counts = {'new': 0, 'reused': 0, 'resumed_skip': 0, 'failed': 0}
    _log({'event': 'start', 'args': vars(args), 'device': device.type, 'rat_config': rat_config})
    print(f'Sparsity sweep: device={device.type} seed={args.seed} datasets={args.datasets} '
          f'models={args.models} methods={methods} rates={args.rates}')

    for dataset in args.datasets:
        for model_display in args.models:
            keys = [(dataset, model_display, m, str(args.seed), _rate_key(r)) for m in methods for r in args.rates]
            if all(k in done for k in keys):
                counts['resumed_skip'] += len(keys)
                print(f'[{dataset}/{model_display}] all {len(keys)} runs already completed; skipping.')
                continue

            print(f'\n=== {dataset}/{model_display}: dense re-evaluation + strict consistency ({device.type}) ===')
            context = prepare_dense_context(dataset, model_display, model_keys[model_display], options)
            print(f'[{dataset}/{model_display}] dense consistency: {context.status} {context.reason or ""}')
            dense = _dense_metrics(context.evaluation or {})

            for method in methods:
                method_config = load_method_config(method, config_dir)
                for rate in args.rates:
                    key = (dataset, model_display, method, str(args.seed), _rate_key(rate))
                    if key in done:
                        counts['resumed_skip'] += 1
                        print(f'[{dataset}/{model_display}] {method} @ {rate:g}: already completed (resume).')
                        continue
                    base = {
                        'dataset': dataset, 'model': model_display, 'method': method, 'seed': args.seed,
                        'target_sparsity': rate, 'device': device.type, 'eval_split': 'test',
                        'dense_consistency': context.status, 'dense_checkpoint_path': str(context.checkpoint_path),
                        'calibration_split': method_config.get('calibration_split') if method != 'Magnitude' else 'n/a',
                        'calibration_batches_requested': method_config.get('calibration_batches'),
                        'experiment_protocol': EXPERIMENT_PROTOCOL, 'pruning_device': options.pruning_device.type,
                        'fine_tuned': False, 'timestamp': datetime.now(timezone.utc).isoformat(),
                        **dense, **_risk_columns(method, rat_config),
                    }
                    if not context.consistent:
                        _upsert({**base, 'status': 'failed', 'source': 'new',
                                 'failure_reason': f'dense_consistency: {context.reason}'})
                        counts['failed'] += 1
                        continue

                    if math.isclose(rate, REUSE_RATE) and not args.no_reuse:
                        reused, reason = _reusable_row(
                            main_rows, context, method, rate, options
                        )
                        if reused is not None:
                            _upsert({**base, **reused})
                            counts['reused'] += 1
                            print(f'[{dataset}/{model_display}] {method} @ {rate:g}: reused existing compatible row.')
                            continue
                        print(f'[{dataset}/{model_display}] {method} @ {rate:g}: not reusable ({reason}); rerunning.')

                    print(f'[{dataset}/{model_display}] {method} @ {rate:g}: pruning ...')
                    try:
                        row, _ = run_experiment(context, method, rate, options)
                    except Exception as exc:  # noqa: BLE001 - one run must not stop the sweep
                        traceback.print_exc()
                        row = {'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'}
                    if row.get('status') != 'completed':
                        _upsert({**base, 'status': row.get('status', 'failed'), 'source': 'new',
                                 'failure_reason': row.get('failure_reason') or row.get('skipped_reason')})
                        counts['failed'] += 1
                        print(f'[{dataset}/{model_display}] {method} @ {rate:g}: FAILED {row.get("failure_reason")}')
                        continue
                    _upsert({
                        **base,
                        'mse': row['pruned_mse'], 'mae': row['pruned_mae'],
                        'directional_accuracy': row['pruned_directional_accuracy'],
                        'sortino_ratio': row['pruned_sortino_ratio'], 'max_drawdown': row['pruned_max_drawdown'],
                        'achieved_parameter_sparsity': row['achieved_parameter_sparsity'],
                        'achieved_group_sparsity': row['achieved_group_sparsity'],
                        'total_prunable_parameters': row.get('total_prunable_parameters'),
                        'target_parameter_budget': row.get('target_parameter_budget'),
                        'selected_parameter_budget': row.get('selected_parameter_budget'),
                        'budget_error_fraction': row.get('budget_error_fraction'),
                        'selected_group_count': row.get('selected_group_count'),
                        'total_group_count': row.get('total_group_count'),
                        'pruned_checkpoint_path': row.get('pruned_checkpoint_path'),
                        'num_test_examples': row.get('num_test_examples'),
                        'status': 'completed', 'source': 'new',
                    })
                    counts['new'] += 1
                    print(f'[{dataset}/{model_display}] {method} @ {rate:g}: completed '
                          f'(param sparsity {float(row["achieved_parameter_sparsity"]):.4f}, '
                          f'mse {float(row["pruned_mse"]):.6g}, sortino {float(row["pruned_sortino_ratio"]):.4f})')

    _log({'event': 'finish', 'counts': counts})
    print(f'\nSweep finished: {counts}. Results: {RUNS_CSV}')
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
