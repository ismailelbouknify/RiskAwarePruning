#!/usr/bin/env python
"""Run one-shot pruning experiments from registered dense checkpoints.

For every requested (dataset, model), the dense checkpoint under
`outputs/checkpoints/` is re-evaluated and checked for full-precision dense
consistency; on success every requested (method, pruning_rate) is pruned,
evaluated on the full test split, and recorded in
`outputs/all_model_results_pruning.csv` plus the legacy raw CSVs and reports.

CPU (`--device cpu`) is the recommended device for final paper-quality
results. CUDA is supported but `CUBLAS_WORKSPACE_CONFIG=:4096:8` must be
exported before Python starts, and dense references are device-specific.

Example:
    python run_pruning_from_checkpoints.py --seed 42 --device cpu \
        --datasets SP500 --models TimeMixer \
        --methods Random Magnitude LAMP Taylor RiskAwareTaylor \
        --pruning_rates 0.2 --latency_repeats 100 --no_energy

RiskAwareTaylor is the final proposed method (unique-risk protective Taylor).
Ablation/experimental methods are also registered but excluded from the main
report tables: RiskAwareTaylorV1, RiskAwareTaylorV2 (+ -Full/-StressOnly/
-DownsideOnly/-PnLOnly), the RiskAwareTaylor-*Only/-Full component variants
(sharing configs/pruning/risk_aware_taylor.yaml), and DepGraph. Ablation
configs live under configs/pruning/ablations/.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
if _TSLIB_ROOT.exists() and str(_TSLIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSLIB_ROOT))

from train_all_models import DATASETS, MODELS  # noqa: E402

CUDA_DETERMINISM_WARNING = (
    'CUDA pruning requires CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic dense consistency.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu', help='cpu (recommended for final results) or cuda.')
    parser.add_argument('--datasets', nargs='+', default=['SP500'])
    parser.add_argument('--models', nargs='+', default=[display for display, _ in MODELS])
    parser.add_argument(
        '--methods', nargs='+', default=['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']
    )
    parser.add_argument('--pruning_rates', nargs='+', type=float, default=[0.2])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--latency_repeats', type=int, default=100)
    parser.add_argument('--latency_warmup', type=int, default=20)
    parser.add_argument('--no_energy', action='store_true', help='Skip CodeCarbon energy/CO2 measurement.')
    parser.add_argument(
        '--depgraph_timeout_seconds',
        type=float,
        default=120.0,
        help='Wall-clock budget for DepGraph surgery (subprocess incl. startup); on timeout the '
        'experiment is recorded as skipped (depgraph_timeout) and the run continues. <=0 disables '
        'the subprocess and runs DepGraph in-process without a timeout.',
    )
    parser.add_argument('--energy_batches', type=int, default=100)
    parser.add_argument('--verify_only', action='store_true', help='Only run dense-consistency checks; no pruning.')
    parser.add_argument(
        '--regenerate_dense_references',
        action='store_true',
        help='Overwrite the stored device-specific dense references with this run\'s dense evaluations.',
    )
    parser.add_argument('--output_root', default='outputs')
    return parser.parse_args()


def _resolve_selection(requested: list[str], available: list[tuple[str, str]], kind: str) -> list[tuple[str, str]]:
    """Map case-insensitive display or key names onto (display, key) pairs, in request order."""
    by_alias = {}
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


def _resolve_methods(requested: list[str]) -> list[str]:
    from riskaware_pruning.pruning.registry import canonical_method_name

    methods: list[str] = []
    for name in requested:
        try:
            method = canonical_method_name(name)
        except KeyError as exc:
            raise SystemExit(str(exc)) from exc
        if method not in methods:
            methods.append(method)
    return methods


def main() -> int:
    # Line-buffer stdout/stderr even when redirected to a file or pipe (SLURM
    # logs, notebook subprocess): progress lines must survive an external kill.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)

    args = parse_args()

    import torch

    from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device

    device = resolve_device(args.device)
    if device.type == 'cuda':
        print(f'CUBLAS_WORKSPACE_CONFIG={os.environ.get("CUBLAS_WORKSPACE_CONFIG")!r}')
        try:
            require_cuda_determinism_env(device)
        except RuntimeError as exc:
            print(f'WARNING: {CUDA_DETERMINISM_WARNING}')
            raise SystemExit(str(exc)) from exc
        if not torch.cuda.is_available():
            raise SystemExit('CUDA device requested but torch.cuda.is_available() is False.')

    from riskaware_pruning.pruning.pipeline import PipelineOptions, expected_pending_row, prepare_dense_context, run_model
    from riskaware_pruning.pruning.report import generate_pruning_reports
    from riskaware_pruning.pruning.results import DENSE_METHOD, PruningResultStore, pruning_row_key

    datasets = _resolve_selection(args.datasets, DATASETS, 'dataset')
    models = _resolve_selection(args.models, MODELS, 'model')
    methods = _resolve_methods(args.methods)
    rates = list(args.pruning_rates)
    for rate in rates:
        if not 0.0 < rate < 1.0:
            raise SystemExit(f'--pruning_rates values must be in (0, 1); got {rate}.')

    options = PipelineOptions(
        output_root=Path(args.output_root),
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        latency_repeats=args.latency_repeats,
        latency_warmup=args.latency_warmup,
        measure_energy=not args.no_energy,
        energy_batches=args.energy_batches,
        regenerate_dense_references=args.regenerate_dense_references,
        config_dir=PROJECT_ROOT / 'configs' / 'pruning',
        depgraph_timeout_seconds=args.depgraph_timeout_seconds,
    )

    print(
        f'Pruning run: seed={args.seed} device={device.type} datasets={[d for d, _ in datasets]} '
        f'models={[m for m, _ in models]} methods={methods} rates={rates} '
        f'energy={"on" if options.measure_energy else "off"} verify_only={args.verify_only} '
        f'depgraph_timeout={options.depgraph_timeout_seconds:g}s'
    )
    if device.type == 'cuda':
        print(
            'Note: CPU is the recommended device for final paper-quality results; CUDA results are '
            'only comparable against CUDA-generated dense references.'
        )

    if args.verify_only:
        failures = 0
        for dataset_display, _ in datasets:
            for model_display, model_key in models:
                context = prepare_dense_context(dataset_display, model_display, model_key, options)
                status = context.status if context.consistent else f'FAILED ({context.reason})'
                print(f'[verify] {dataset_display}/{model_display}: {status}')
                if context.advisory:
                    print(f'[verify] {dataset_display}/{model_display}: {context.advisory}')
                if not context.consistent:
                    failures += 1
        print(f'Verification finished: {len(datasets) * len(models) - failures} passed, {failures} failed.')
        return 1 if failures else 0

    store = PruningResultStore(options.output_root)

    # Register every expected experiment up front so a killed run (SLURM
    # walltime, notebook kernel interrupt, OOM kill) leaves visible 'pending'
    # rows for the work it never reached instead of silently omitting it.
    pending_rows = [
        expected_pending_row(dataset_display, model_display, DENSE_METHOD, 0, options)
        for dataset_display, _ in datasets
        for model_display, _ in models
    ] + [
        expected_pending_row(dataset_display, model_display, method, rate, options)
        for dataset_display, _ in datasets
        for model_display, _ in models
        for method in methods
        for rate in rates
    ]
    expected_keys = {pruning_row_key(row) for row in pending_rows}
    expected_total = len(pending_rows)
    inserted = store.register_pending(pending_rows)
    print(
        f'Expected rows: {len(datasets)} dataset(s) x {len(models)} model(s) x '
        f'({len(methods)} method(s) x {len(rates)} rate(s) + 1 Dense baseline) = {expected_total} '
        f'({inserted} newly registered as pending, {expected_total - inserted} already recorded).'
    )

    def print_progress(prefix: str) -> dict[str, int]:
        counts = store.status_counts(expected_keys)
        done = sum(count for status, count in counts.items() if status != 'pending')
        print(
            f'{prefix}: {done}/{expected_total} rows recorded '
            f'({counts.get("completed", 0)} completed, {counts.get("skipped", 0)} skipped, '
            f'{counts.get("failed", 0)} failed, {counts.get("pending", 0)} pending).'
        )
        return counts

    model_index = 0
    for dataset_display, _ in datasets:
        for model_display, model_key in models:
            model_index += 1
            print(f'\n=== [{model_index}/{len(datasets) * len(models)}] {dataset_display}/{model_display} ===')
            try:
                run_model(dataset_display, model_display, model_key, methods, rates, options, store)
            except Exception as exc:  # noqa: BLE001 - one model must not stop the others
                traceback.print_exc()
                reason = f'model_run_crashed: {type(exc).__name__}: {exc}'
                marked = store.fail_pending(dataset_display, model_display, reason)
                print(
                    f'[{dataset_display}/{model_display}] UNEXPECTED ERROR -> recorded {marked} '
                    f'remaining method(s) as failed and continuing: {reason}'
                )
            generate_pruning_reports(options.output_root)
            print_progress(f'Progress after {dataset_display}/{model_display}')

    report_paths = generate_pruning_reports(options.output_root)
    print('\nPruning run finished.')
    counts = print_progress('Final')
    total_rows = len(store.read_all())
    print(f'Main results: {store.pruning_csv} ({total_rows} rows total)')
    for name, path in report_paths.items():
        print(f'Report ({name}): {path}')
    if counts.get('pending', 0):
        print(
            f'WARNING: {counts["pending"]} expected row(s) still pending -- '
            'the run did not reach them (this should not happen in a run that finished normally).'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
