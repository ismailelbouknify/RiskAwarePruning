#!/usr/bin/env python
"""Experiment B: physically realize the groups already selected by masking runs.

For each dataset x model x method this script loads the registered dense
checkpoint and the existing masked checkpoint (Experiment A), recovers the
selected groups from the stored mask, rebuilds the masked model from the dense
checkpoint with exactly those groups (and checks it matches the stored masked
weights bit for bit), removes the same groups physically, and accepts the
physical model only if all outputs are finite and max |y_masked - y_physical| <=
--atol (at most 1e-5) over the entire test set. Accepted cases are then evaluated and benchmarked as Dense, Masked and
Physical under one protocol (same test split, batch, device, warm-up,
repetitions, CodeCarbon settings). Nothing is re-scored, re-selected, retrained
or fine-tuned, and Experiment A outputs are never modified.

Outputs:
    outputs/pruned_checkpoints/{dataset}/{model}/{method}-Physical/rate_{r}_seed_{s}/
    outputs/physical_realization/experiment_b_results.csv (+ summary.md)

Example:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/physical_realization.py --datasets SP500 --models LSTM --methods Random
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import platform
import sys
import time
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

import torch
from torch import nn

EXPERIMENT = 'B_physical_realization'
#: Masked-vs-physical equivalence tolerance, enforced over every test batch.
EQUIVALENCE_ATOL = 1e-5


def equivalence_failure(max_abs_diff: float, atol: float) -> tuple[str, str] | None:
    """`(status, reason)` if a masked/physical pair must be rejected, else None."""
    if not math.isfinite(max_abs_diff):
        return 'non_finite_output', 'masked or physical output is non-finite (or mis-shaped) on the test set'
    if max_abs_diff > atol:
        return 'not_equivalent', f'max_abs_diff {max_abs_diff:.3e} > atol {atol:g} on the test set'
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=['SP500', 'BTCUSD'])
    parser.add_argument('--models', nargs='+', default=None, help='Default: all 7 models.')
    parser.add_argument('--methods', nargs='+', default=None, help='Default: the 5 main methods.')
    parser.add_argument('--pruning_rate', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda', help='Equivalence, evaluation and profiling device: cuda (study protocol) or cpu.')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--atol', type=float, default=EQUIVALENCE_ATOL, help='May tighten, never loosen, the 1e-5 tolerance.')
    parser.add_argument('--latency_warmup', type=int, default=20)
    parser.add_argument('--latency_repeats', type=int, default=100)
    parser.add_argument('--no_energy', action='store_true')
    parser.add_argument('--energy_batches', type=int, default=100)
    parser.add_argument(
        '--keep_mkldnn',
        action='store_true',
        help='Keep oneDNN enabled. By default it is disabled for all three versions: on this '
        "cluster's CPUs the oneDNN Conv1d kernel intermittently returns NaN for finite inputs "
        '(observed on Informer tokenConv).',
    )
    parser.add_argument('--output_root', default='outputs')
    parser.add_argument('--results_dir', default=None, help='Default: {output_root}/physical_realization')
    args = parser.parse_args()
    if not 0.0 <= args.atol <= EQUIVALENCE_ATOL:
        parser.error(f'--atol must be in [0, {EQUIVALENCE_ATOL:g}].')
    return args


def _state_dict_bytes(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _count_nonzero_parameters(model: nn.Module) -> int:
    return sum(int(torch.count_nonzero(p.detach())) for p in model.parameters())


@torch.no_grad()
def _layer_macs(model: nn.Module, batch: dict[str, Any], seed: int) -> int:
    """Analytic MACs of every Linear/Conv/LSTM call on one batch.

    Exact for parametric layers (where all pruned parameters live). Attention
    score/softmax and elementwise ops are excluded; their shapes are identical
    across Dense/Masked/Physical, so MAC differences are exact.
    """
    from riskaware_pruning.pruning.physical import seeded_forward

    total = 0

    def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        nonlocal total
        if isinstance(module, nn.Linear):
            y = output
            total += (y.numel() // module.out_features) * module.in_features * module.out_features
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            per_output = (module.in_channels // module.groups) * int(module.weight[0, 0].numel())
            total += output.numel() * per_output
        elif isinstance(module, nn.LSTM):
            x = inputs[0]
            steps = x.shape[0] * x.shape[1]
            input_size = module.input_size
            for layer in range(module.num_layers):
                total += steps * 4 * module.hidden_size * (input_size + module.hidden_size)
                input_size = module.hidden_size

    handles = [
        m.register_forward_hook(hook)
        for m in model.modules()
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.LSTM))
    ]
    try:
        seeded_forward(model, batch, seed)
    finally:
        for handle in handles:
            handle.remove()
    return total


def _interleaved_latency(
    models: dict[str, nn.Module], batch: dict[str, Any], warmup: int, repeats: int, device: torch.device
) -> dict[str, dict[str, Any]]:
    """Round-robin timing of several models on one batch, single-threaded
    (same protocol as `benchmark_checkpoint_latency_pair`, extended to 3 models)."""
    from riskaware_pruning.evaluation.latency import _summarize_latencies, _sync_if_needed

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    timings: dict[str, list[float]] = {name: [] for name in models}
    try:
        with torch.no_grad():
            for _ in range(warmup):
                for model in models.values():
                    model(batch)
            _sync_if_needed(device)
            for _ in range(repeats):
                for name, model in models.items():
                    start = time.perf_counter()
                    model(batch)
                    _sync_if_needed(device)
                    timings[name].append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    batch_size = int(batch['x'].shape[0])
    return {name: _summarize_latencies(values, batch_size, warmup, repeats, device) for name, values in timings.items()}


def _power_sources() -> str:
    """How CodeCarbon obtains each power reading on this node (measured vs estimated)."""
    try:
        import tempfile

        from codecarbon import EmissionsTracker
    except ModuleNotFoundError:
        return 'codecarbon_not_installed'
    tracker = EmissionsTracker(project_name='probe', output_dir=tempfile.mkdtemp(), log_level='error', save_to_file=False)
    parts = []
    for hardware in tracker._hardware:  # noqa: SLF001 - CodeCarbon exposes no public accessor
        mode = getattr(hardware, '_mode', None)
        kind = type(hardware).__name__
        if kind == 'CPU':
            label = 'measured_RAPL' if mode == 'intel_rapl' else f'estimated_{mode}'
        elif kind == 'GPU':
            label = 'measured_NVML'
        else:
            label = 'estimated'
        parts.append(f'{kind}:{label}')
    return ';'.join(parts) + f';tracking_mode={getattr(tracker, "_tracking_mode", "?")}'


def _energy(path: Path, model_key: str, options: Any, args: argparse.Namespace, emissions_dir: Path) -> dict[str, Any]:
    from riskaware_pruning.evaluation.energy import benchmark_checkpoint_energy

    result = benchmark_checkpoint_energy(
        path,
        model_name=model_key,
        batch_size=args.batch_size,
        num_batches=args.energy_batches,
        device=options.device,
        emissions_output_dir=emissions_dir,
    )
    codecarbon = result.get('codecarbon') or {}
    return {
        'energy_kwh': result.get('energy_kwh'),
        'co2_kg': result.get('co2_kg'),
        'energy_duration_s': codecarbon.get('duration'),
        'energy_scope': result.get('benchmark_scope'),
        'energy_examples': result.get('num_examples'),
    }


def _save_physical_checkpoint(
    out_dir: Path,
    physical: nn.Module,
    masked_payload: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    from riskaware_pruning.utils.io import ensure_dir, write_json, write_yaml

    ensure_dir(out_dir)
    run_config = dict(masked_payload.get('config', {}))
    run_config['pruning'] = {
        **dict(run_config.get('pruning', {})),
        'method': metadata['pruning_method'],
        'realization': metadata['realization'],
        'source_masked_checkpoint': metadata['source_masked_checkpoint'],
    }
    payload = {
        'model_state_dict': physical.state_dict(),
        'model_object': physical,
        'model_config': masked_payload.get('model_config'),
        'config': run_config,
        'scaler_metadata': masked_payload.get('scaler_metadata'),
        'dataset_metadata': masked_payload.get('dataset_metadata'),
        'pruning_method': metadata['pruning_method'],
        'target_sparsity': metadata['target_sparsity'],
        'achieved_sparsity': metadata['achieved_parameter_sparsity'],
        'pruning_metadata': metadata,
    }
    checkpoint = out_dir / 'model.pt'
    torch.save(payload, checkpoint)
    write_yaml(out_dir / 'config.yaml', run_config)
    write_json(out_dir / 'pruning_metadata.json', metadata)
    return checkpoint


def _metric_columns(prefix: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        f'{prefix}_mse': evaluation.get('mse'),
        f'{prefix}_mae': evaluation.get('mae'),
        f'{prefix}_da': evaluation.get('directional_accuracy'),
        f'{prefix}_sortino': evaluation.get('strategy_sortino_ratio'),
        f'{prefix}_mdd': evaluation.get('strategy_max_drawdown'),
    }


def run_case(
    dataset: str,
    model_display: str,
    model_key: str,
    method: str,
    dense: nn.Module,
    dense_payload: dict[str, Any],
    dense_eval: dict[str, Any],
    batch: dict[str, Any],
    test_batches: list[dict[str, Any]],
    args: argparse.Namespace,
    options: Any,
    results_dir: Path,
    power_sources: str,
) -> dict[str, Any]:
    from riskaware_pruning.evaluation.evaluate import evaluate_checkpoint, load_model_from_checkpoint
    from riskaware_pruning.pruning.groups import apply_group_masks, discover_prunable_groups
    from riskaware_pruning.pruning.physical import (
        REALIZATION,
        PhysicalRealizationUnsupportedError,
        max_output_difference,
        realize_physical,
        selected_groups_from_mask,
    )
    from riskaware_pruning.pruning.pipeline import dense_checkpoint_path, pruned_checkpoint_dir
    from riskaware_pruning.pruning.registry import load_method_config
    from riskaware_pruning.utils.io import write_json

    rate, seed = args.pruning_rate, args.seed
    dense_path = dense_checkpoint_path(options.output_root, dataset, model_display)
    masked_dir = pruned_checkpoint_dir(options, dataset, model_display, method, rate, seed)
    row: dict[str, Any] = {
        'experiment': EXPERIMENT,
        'dataset': dataset,
        'model': model_display,
        'method': method,
        'pruning_rate': rate,
        'seed': seed,
        'device': options.device.type,
        'batch_size': args.batch_size,
        'mkldnn_enabled': torch.backends.mkldnn.enabled,
        'atol': args.atol,
        'dense_checkpoint': str(dense_path),
        'masked_checkpoint': str(masked_dir / 'model.pt'),
        'target_sparsity': rate,
    }
    if not (masked_dir / 'model.pt').exists():
        row.update({'status': 'missing_masked_checkpoint'})
        return row

    stored_meta = json.loads((masked_dir / 'pruning_metadata.json').read_text(encoding='utf-8'))
    masked, masked_payload = load_model_from_checkpoint(masked_dir / 'model.pt', model_name=model_key, device=options.device)

    # 1-2. Recover the original selection from the stored mask and rebuild the
    # masked model from the dense checkpoint with exactly those groups.
    min_groups = int(load_method_config(method, options.config_dir).get('min_groups_per_module', 2))
    groups = discover_prunable_groups(dense, min_groups_per_module=min_groups)
    selected = selected_groups_from_mask(dense, masked, groups)
    selected_params = sum(g.parameter_count for g in selected)
    dense_params = _count_parameters(dense)
    reconstructed = copy.deepcopy(dense)
    apply_group_masks(reconstructed, selected)
    stored_state = masked.state_dict()
    reconstruction_exact = all(torch.equal(t, stored_state[k]) for k, t in reconstructed.state_dict().items())
    row.update(
        {
            'selected_group_count': len(selected),
            'total_group_count': len(groups),
            'selected_parameters': selected_params,
            'stored_selected_parameter_budget': stored_meta.get('selected_parameter_budget'),
            'achieved_masked_sparsity_prunable': stored_meta.get('achieved_parameter_sparsity'),
            'achieved_masked_sparsity_total': selected_params / dense_params,
            'selection_matches_stored_metadata': (
                selected_params == stored_meta.get('selected_parameter_budget')
                and len(selected) == stored_meta.get('selected_group_count')
            ),
            'masked_reconstruction_bitwise_equal': reconstruction_exact,
            'dense_parameters': dense_params,
            'masked_parameters': _count_parameters(masked),
            'masked_nonzero_parameters': _count_nonzero_parameters(masked),
        }
    )
    if not (row['selection_matches_stored_metadata'] and reconstruction_exact):
        row['status'] = 'selection_reconstruction_mismatch'
        return row

    # 3-6. Physical removal + masked-vs-physical equivalence over the entire test set.
    try:
        physical = realize_physical(reconstructed, groups, selected)
        if not test_batches:
            raise ValueError('equivalence check needs at least one test batch')
        first_batch_diff = max_output_difference(reconstructed, physical, [batch], seed)
        max_abs_diff = max_output_difference(reconstructed, physical, test_batches, seed)
    except PhysicalRealizationUnsupportedError as exc:
        row.update({'status': 'unsupported', 'reason': str(exc)})
        return row
    row['max_abs_diff'] = first_batch_diff  # first test batch, informational
    row['max_abs_diff_test_split'] = max_abs_diff
    row['equivalence_test_batches'] = len(test_batches)
    failure = equivalence_failure(max_abs_diff, args.atol)
    if failure:
        row.update({'status': failure[0], 'reason': failure[1]})
        return row

    physical_params = _count_parameters(physical)
    out_dir = pruned_checkpoint_dir(options, dataset, model_display, f'{method}-Physical', rate, seed)
    metadata = {
        'experiment': EXPERIMENT,
        'pruning_method': f'{method}-Physical',
        'source_method': method,
        'mode': 'structural',
        'structural_pruning_applied': True,
        'realization': REALIZATION,
        'source_masked_checkpoint': str(masked_dir / 'model.pt'),
        'dense_checkpoint_path': str(dense_path),
        'pruning_rate': rate,
        'target_sparsity': rate,
        'seed': seed,
        'achieved_parameter_sparsity': stored_meta.get('achieved_parameter_sparsity'),
        'selected_parameter_budget': selected_params,
        'selected_group_count': len(selected),
        'parameters_before': dense_params,
        'parameters_after': physical_params,
        'realized_physical_sparsity': 1.0 - physical_params / dense_params,
        'max_abs_diff': first_batch_diff,
        'max_abs_diff_test_split': max_abs_diff,
        'equivalence_scope': 'entire_test_set',
        'atol': args.atol,
        'mkldnn_enabled': torch.backends.mkldnn.enabled,
        'retraining': False,
    }
    physical_path = _save_physical_checkpoint(out_dir, physical, masked_payload, metadata)

    # Evaluation: identical evaluator, split and batch size for all versions.
    masked_eval = evaluate_checkpoint(masked_dir / 'model.pt', split='test', model_name=model_key, device=options.device, batch_size=args.batch_size)
    physical_eval = evaluate_checkpoint(physical_path, split='test', model_name=model_key, device=options.device, batch_size=args.batch_size)
    write_json(out_dir / 'metrics_pruned.json', physical_eval)

    versions = {'dense': dense, 'masked': masked, 'physical': physical}
    latency = _interleaved_latency(versions, batch, args.latency_warmup, args.latency_repeats, options.device)
    row.update(
        {
            'status': 'completed',
            'physical_checkpoint': str(physical_path),
            'physical_parameters': physical_params,
            'realized_physical_reduction': dense_params - physical_params,
            'realized_physical_sparsity': 1.0 - physical_params / dense_params,
            'extra_removed_by_dependency': (dense_params - physical_params) - selected_params,
            **{f'{name}_state_dict_bytes': _state_dict_bytes(model) for name, model in versions.items()},
            **{f'{name}_layer_macs': _layer_macs(model, batch, seed) for name, model in versions.items()},
            **_metric_columns('dense', dense_eval),
            **_metric_columns('masked', masked_eval),
            **_metric_columns('physical', physical_eval),
            **{f'{name}_latency_median_ms': latency[name]['latency_median_ms'] for name in versions},
            **{f'{name}_latency_iqr_ms': latency[name]['latency_iqr_ms'] for name in versions},
            'latency_warmup': args.latency_warmup,
            'latency_repeats': args.latency_repeats,
            'latency_threads': 1,
        }
    )
    for name in ('mse', 'mae', 'da', 'sortino', 'mdd'):
        masked_value, physical_value = row[f'masked_{name}'], row[f'physical_{name}']
        row[f'masked_vs_physical_{name}_absdiff'] = (
            abs(float(masked_value) - float(physical_value))
            if masked_value is not None and physical_value is not None
            else None
        )
    if not args.no_energy:
        emissions_dir = results_dir / 'codecarbon'
        for name, path in (('dense', dense_path), ('masked', masked_dir / 'model.pt'), ('physical', physical_path)):
            energy = _energy(path, model_key, options, args, emissions_dir)
            row.update({f'{name}_{key}': value for key, value in energy.items()})
        row['energy_power_source'] = power_sources
    return row


SUMMARY_COLUMNS = [
    ('Dataset', 'dataset'), ('Model', 'model'), ('Method', 'method'), ('Status', 'status'),
    ('Masked sp.', 'achieved_masked_sparsity_total'), ('Physical sp.', 'realized_physical_sparsity'),
    ('Phys. params', 'physical_parameters'), ('max|Δy| (test set)', 'max_abs_diff_test_split'),
    ('MSE D/M/P', ('dense_mse', 'masked_mse', 'physical_mse')),
    ('Lat. ms D/M/P', ('dense_latency_median_ms', 'masked_latency_median_ms', 'physical_latency_median_ms')),
    ('MACs D/P', ('dense_layer_macs', 'physical_layer_macs')),
    ('Energy kWh D/M/P', ('dense_energy_kwh', 'masked_energy_kwh', 'physical_energy_kwh')),
]


def _fmt(value: Any) -> str:
    if value is None or value == '':
        return '-'
    if isinstance(value, float):
        if math.isnan(value):
            return 'nan'
        return f'{value:.3e}' if (abs(value) < 1e-3 and value != 0) or abs(value) >= 1e5 else f'{value:.4f}'
    if isinstance(value, int):
        return f'{value:,}'
    return str(value)


def write_outputs(rows: list[dict[str, Any]], results_dir: Path, environment: dict[str, Any]) -> None:
    from riskaware_pruning.utils.io import ensure_dir, write_json

    ensure_dir(results_dir)
    fieldnames: list[str] = []
    for row in rows:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with (results_dir / 'experiment_b_results.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_json(results_dir / 'environment.json', environment)

    lines = ['# Experiment B — physical realization of existing masking selections', '']
    lines.append('| ' + ' | '.join(title for title, _ in SUMMARY_COLUMNS) + ' |')
    lines.append('|' + '---|' * len(SUMMARY_COLUMNS))
    for row in rows:
        cells = []
        for _, key in SUMMARY_COLUMNS:
            if isinstance(key, tuple):
                cells.append(' / '.join(_fmt(row.get(k)) for k in key))
            else:
                cells.append(_fmt(row.get(key)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    unsupported = [row for row in rows if row.get('status') != 'completed']
    lines += ['', '## Not realized', '']
    lines += [f"- {r['dataset']}/{r['model']}/{r['method']}: {r.get('status')} — {r.get('reason', '')}" for r in unsupported] or ['- none']
    (results_dir / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if not args.keep_mkldnn:
        torch.backends.mkldnn.enabled = False

    from train_all_models import DATASETS, MODELS

    from run_pruning_from_checkpoints import _resolve_selection
    from riskaware_pruning.evaluation.evaluate import (
        build_evaluation_loader,
        evaluate_checkpoint,
        load_model_from_checkpoint,
        resolve_checkpoint_evaluation_settings,
    )
    from riskaware_pruning.pruning.pipeline import PipelineOptions, _example_batch, dense_checkpoint_path
    from riskaware_pruning.pruning.registry import MAIN_METHODS, canonical_method_name
    from riskaware_pruning.training.trainer import move_batch_to_device
    from riskaware_pruning.utils.device import gpu_description, resolve_run_devices
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    try:
        device, _ = resolve_run_devices(args.device)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    configure_deterministic_evaluation()
    options = PipelineOptions(
        output_root=Path(args.output_root),
        device=device,
        seed=args.seed,
        batch_size=args.batch_size,
        config_dir=PROJECT_ROOT / 'configs' / 'pruning',
    )
    results_dir = Path(args.results_dir or Path(args.output_root) / 'physical_realization')
    datasets = _resolve_selection(args.datasets, DATASETS, 'dataset')
    models = _resolve_selection(args.models or [m for m, _ in MODELS], MODELS, 'model')
    methods = [canonical_method_name(m) for m in (args.methods or MAIN_METHODS)]
    power_sources = 'not_measured' if args.no_energy else _power_sources()
    environment = {
        'hostname': platform.node(),
        'processor': platform.processor(),
        'device': device.type,
        'gpu_name': gpu_description(device),
        'torch': torch.__version__,
        'torch_threads_default': torch.get_num_threads(),
        'mkldnn_enabled': torch.backends.mkldnn.enabled,
        'energy_power_source': power_sources,
        'args': vars(args),
    }
    print(json.dumps(environment, indent=2, default=str), flush=True)

    rows: list[dict[str, Any]] = []
    for dataset, _ in datasets:
        for model_display, model_key in models:
            dense_path = dense_checkpoint_path(options.output_root, dataset, model_display)
            dense, dense_payload = load_model_from_checkpoint(dense_path, model_name=model_key, device=device, use_model_object=False)
            batch = _example_batch(dense_payload, options)
            loader_settings = resolve_checkpoint_evaluation_settings(dense_payload, require_data_path=True)
            settings = loader_settings['data_settings']
            loader, _ = build_evaluation_loader(
                settings['data_path'],
                target_column=settings['target_column'],
                lookback=settings['lookback'],
                split='test',
                batch_size=args.batch_size,
                feature_columns=loader_settings['feature_columns'],
                window_config=loader_settings['window_config'],
            )
            test_batches = [move_batch_to_device(dict(b), device) for b in loader]
            dense_eval = evaluate_checkpoint(dense_path, split='test', model_name=model_key, device=device, batch_size=args.batch_size)
            for method in methods:
                started = time.time()
                try:
                    row = run_case(
                        dataset, model_display, model_key, method, dense, dense_payload, dense_eval,
                        batch, test_batches, args, options, results_dir, power_sources,
                    )
                except Exception as exc:  # noqa: BLE001 - one failed case must not stop the others
                    import traceback

                    traceback.print_exc()
                    row = {'experiment': EXPERIMENT, 'dataset': dataset, 'model': model_display, 'method': method,
                           'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}
                row['wall_time_s'] = round(time.time() - started, 1)
                rows.append(row)
                print(
                    f"[{dataset}/{model_display}/{method}] {row.get('status')} "
                    f"max_abs_diff_test_split={row.get('max_abs_diff_test_split')} physical_sparsity={row.get('realized_physical_sparsity')} "
                    f"{row.get('reason', '')}",
                    flush=True,
                )
                write_outputs(rows, results_dir, environment)
    return 0 if all(row.get('status') in {'completed', 'unsupported'} for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
