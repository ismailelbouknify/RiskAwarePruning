#!/usr/bin/env python
"""Prune one dense checkpoint with one method and evaluate the result.

Loads the registered dense checkpoint (never a fresh model), validates that it
matches the requested model and dataset, prunes once, evaluates on the full
test split, and saves `model.pt`, `config.yaml`, `metrics_pruned.json`, and
`pruning_metadata.json` under `outputs/pruned_checkpoints/`. Results are
upserted into `outputs/all_model_results_pruning.csv` and the legacy raw CSV.

Example:
    python scripts/prune.py --dataset SP500 --model TimeMixer \
        --method Magnitude --pruning_rate 0.2 --seed 42 --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
if _TSLIB_ROOT.exists() and str(_TSLIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSLIB_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--method', '--pruner', dest='method', required=True)
    parser.add_argument('--pruning_rate', '--sparsity', dest='pruning_rate', type=float, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda', help='Evaluation and profiling device: cuda (study protocol) or cpu.')
    parser.add_argument('--pruning_device', default=None, help='Device for scoring and masking (default: same as --device).')
    parser.add_argument('--checkpoint', default=None, help='Dense checkpoint path (default: registered checkpoint).')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--latency_repeats', type=int, default=100)
    parser.add_argument('--latency_warmup', type=int, default=20)
    parser.add_argument('--no_energy', action='store_true')
    parser.add_argument('--energy_batches', type=int, default=100)
    parser.add_argument('--regenerate_dense_references', action='store_true')
    parser.add_argument('--output_root', default='outputs')
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    from run_pruning_from_checkpoints import CUDA_DETERMINISM_WARNING, _resolve_selection
    from train_all_models import DATASETS, MODELS

    from riskaware_pruning.utils.device import resolve_run_devices

    try:
        device, pruning_device = resolve_run_devices(args.device, args.pruning_device)
    except RuntimeError as exc:
        print(f'WARNING: {CUDA_DETERMINISM_WARNING}')
        raise SystemExit(str(exc)) from exc

    from riskaware_pruning.pruning.pipeline import (
        PipelineOptions,
        dense_checkpoint_path,
        dense_result_row,
        prepare_dense_context,
        run_experiment,
    )
    from riskaware_pruning.pruning.registry import canonical_method_name
    from riskaware_pruning.pruning.report import generate_pruning_reports
    from riskaware_pruning.pruning.results import PruningResultStore

    ((dataset_display, _),) = _resolve_selection([args.dataset], DATASETS, 'dataset')
    ((model_display, model_key),) = _resolve_selection([args.model], MODELS, 'model')
    method = canonical_method_name(args.method)
    if not 0.0 < args.pruning_rate < 1.0:
        raise SystemExit(f'--pruning_rate must be in (0, 1); got {args.pruning_rate}.')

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
        pruning_device=pruning_device,
    )

    if args.checkpoint is not None:
        expected = dense_checkpoint_path(options.output_root, dataset_display, model_display)
        if Path(args.checkpoint).resolve() != expected.resolve():
            raise SystemExit(
                f'--checkpoint {args.checkpoint} is not the registered dense checkpoint {expected}. '
                'This pipeline always prunes the registered dense checkpoint.'
            )

    context = prepare_dense_context(dataset_display, model_display, model_key, options)
    if not context.consistent:
        print(f'Dense consistency FAILED for {dataset_display}/{model_display}: {context.reason}')

    row, legacy_row = run_experiment(context, method, args.pruning_rate, options)
    store = PruningResultStore(options.output_root)
    store.save_main(dense_result_row(context, options, latency_ms=row.get('latency_ms_dense')))
    store.save(row, legacy_row)
    generate_pruning_reports(options.output_root)

    detail = row.get('failure_reason') or row.get('skipped_reason') or ''
    print(f"{dataset_display}/{model_display} {method} @ {args.pruning_rate:g}: {row.get('status')}"
          f"{' - ' + detail if detail else ''}")
    return 0 if row.get('status') == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
