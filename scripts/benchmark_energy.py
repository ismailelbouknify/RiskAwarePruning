#!/usr/bin/env python
"""Benchmark inference energy and CO2 for dense or pruned checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
if DEFAULT_TSLIB_ROOT.exists() and str(DEFAULT_TSLIB_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_TSLIB_ROOT))

MODEL_CHOICES = ['timemixer', 'timesnet', 'informer', 'multipatchformer', 'tft', 'stockmixer', 'lstm']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Path to dense or pruned model.pt checkpoint.')
    parser.add_argument('--model', choices=MODEL_CHOICES, default=None)
    parser.add_argument('--data_path', default=None)
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--target_column', default=None)
    parser.add_argument('--lookback', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_batches', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--emissions_output_dir', default='outputs/metrics/codecarbon')
    parser.add_argument('--output_path', default=None)
    parser.add_argument('--strict_load', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use_model_object', action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _default_output_path(checkpoint: str | Path, split: str) -> Path:
    run_name = Path(checkpoint).parent.name
    return Path('outputs/metrics') / f'energy_{run_name}_{split}.json'


def _print_summary(metrics: dict[str, Any], output_path: Path) -> None:
    print(f'Saved energy metrics to {output_path}')
    print(
        f"source={metrics['input_source']} scope={metrics['benchmark_scope']} batches={metrics['num_batches']} "
        f"examples={metrics['num_examples']} energy_kwh={metrics.get('energy_kwh')} "
        f"energy_per_example_kwh={metrics.get('energy_per_example_kwh')} co2_kg={metrics.get('co2_kg')} "
        f"co2_per_example_kg={metrics.get('co2_per_example_kg')}"
    )


def main() -> None:
    args = parse_args()

    from riskaware_pruning.evaluation.energy import benchmark_checkpoint_energy

    output_path = Path(args.output_path) if args.output_path else _default_output_path(args.checkpoint, args.split)
    metrics = benchmark_checkpoint_energy(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        split=args.split,
        model_name=args.model,
        target_column=args.target_column,
        lookback=args.lookback,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        num_workers=args.num_workers,
        device=args.device,
        emissions_output_dir=args.emissions_output_dir,
        output_path=output_path,
        strict_load=args.strict_load,
        use_model_object=args.use_model_object,
    )
    _print_summary(metrics, output_path)


if __name__ == '__main__':
    main()
