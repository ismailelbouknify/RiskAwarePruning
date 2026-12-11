"""One-shot pruning pipeline: dense checkpoint -> prune -> evaluate -> record.

Protocol per (dataset, model):
1. Load the registered dense checkpoint from `outputs/checkpoints/`.
2. Re-evaluate it and enforce full-precision dense consistency against the
   device-specific stored reference (created on first run, then strict).
3. If dense consistency fails, skip *all* pruning methods for that model.
4. Otherwise run each requested method x rate; one method failing never stops
   the remaining methods.

Post-pruning fine-tuning is deliberately not part of this pipeline.
"""

from __future__ import annotations

import math
import statistics
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from riskaware_pruning.evaluation.evaluate import (
    _target_inverse_transform,
    build_evaluation_loader,
    evaluate_checkpoint,
    first_batch,
    resolve_checkpoint_evaluation_settings,
)
from riskaware_pruning.evaluation.latency import benchmark_checkpoint_latency_pair
from riskaware_pruning.pruning.dense_reference import (
    assert_dense_reference_device_matches,
    build_dense_reference,
    check_dense_consistency,
    csv_advisory_check,
    dense_reference_path,
    explain_dense_consistency_failure,
    load_dense_reference,
    save_dense_reference,
)
from riskaware_pruning.pruning.depgraph import (
    DEFAULT_DEPGRAPH_TIMEOUT_SECONDS,
    DepGraphTimeoutError,
    DepGraphUnsupportedError,
    prune_depgraph_with_timeout,
)
from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome
from riskaware_pruning.pruning.registry import (
    CALIBRATION_METHODS,
    FINANCIAL_SELECTION_METHODS,
    MASKING_METHODS,
    canonical_method_name,
    get_pruning_method,
    load_method_config,
    method_config_filename,
)
from riskaware_pruning.pruning.results import DENSE_METHOD, PruningResultStore
from riskaware_pruning.study import EXPERIMENT_PROTOCOL
from riskaware_pruning.training.checkpointing import load_checkpoint
from riskaware_pruning.training.trainer import move_batch_to_device
from riskaware_pruning.utils.io import ensure_dir, write_json, write_yaml
from riskaware_pruning.utils.seed import configure_deterministic_evaluation

EVAL_SPLIT = 'test'


@dataclass
class PipelineOptions:
    output_root: Path = Path('outputs')
    device: torch.device = torch.device('cpu')
    seed: int = 42
    batch_size: int = 32
    latency_repeats: int = 100
    latency_warmup: int = 20
    measure_energy: bool = False
    energy_batches: int = 100
    regenerate_dense_references: bool = False
    config_dir: Path = Path('configs/pruning')
    depgraph_timeout_seconds: float = DEFAULT_DEPGRAPH_TIMEOUT_SECONDS
    #: Device for importance scoring and masking; None = same as `device`.
    pruning_device: torch.device | None = None

    def __post_init__(self) -> None:
        if self.pruning_device is None:
            self.pruning_device = self.device


@dataclass
class DenseContext:
    dataset: str
    model_display: str
    model_key: str
    checkpoint_path: Path
    status: str  # 'ok' | 'reference_created' | 'failed'
    reason: str | None = None
    evaluation: dict[str, Any] | None = None
    payload_summary: dict[str, Any] = field(default_factory=dict)
    advisory: str | None = None

    @property
    def consistent(self) -> bool:
        return self.status in {'ok', 'reference_created'}


def dense_checkpoint_path(output_root: str | Path, dataset: str, model_display: str) -> Path:
    return Path(output_root) / 'checkpoints' / f'{dataset}_{model_display}_dense.pt'


def _normalized(value: Any) -> str:
    return str(value or '').strip().lower()


def validate_checkpoint_identity(payload: dict[str, Any], dataset: str, model_key: str) -> None:
    """Ensure the dense checkpoint matches the requested dataset and model."""
    checkpoint_model = _normalized(payload.get('model_config', {}).get('name'))
    if checkpoint_model and checkpoint_model != _normalized(model_key):
        raise ValueError(f'Checkpoint model {checkpoint_model!r} does not match requested model {model_key!r}.')
    checkpoint_dataset = _normalized(payload.get('config', {}).get('data', {}).get('dataset_name'))
    aliases = {'sp500': {'sp500'}, 'btcusd': {'btc', 'btcusd'}}
    accepted = aliases.get(_normalized(dataset), {_normalized(dataset)})
    if checkpoint_dataset and checkpoint_dataset not in accepted:
        raise ValueError(f'Checkpoint dataset {checkpoint_dataset!r} does not match requested dataset {dataset!r}.')


def _dense_metric_columns(evaluation: dict[str, Any] | None) -> dict[str, Any]:
    if not evaluation:
        return {}
    return {
        'dense_mse': evaluation.get('mse'),
        'dense_mae': evaluation.get('mae'),
        'dense_directional_accuracy': evaluation.get('directional_accuracy'),
        'dense_sortino_ratio': evaluation.get('strategy_sortino_ratio'),
        'dense_max_drawdown': evaluation.get('strategy_max_drawdown'),
        'num_test_examples': evaluation.get('num_test_examples'),
        'num_test_batches': evaluation.get('num_test_batches'),
    }


def prepare_dense_context(
    dataset: str,
    model_display: str,
    model_key: str,
    options: PipelineOptions,
) -> DenseContext:
    """Evaluate the dense checkpoint and enforce dense consistency."""
    checkpoint = dense_checkpoint_path(options.output_root, dataset, model_display)
    context = DenseContext(dataset=dataset, model_display=model_display, model_key=model_key, checkpoint_path=checkpoint, status='failed')
    if not checkpoint.exists():
        context.reason = f'dense_checkpoint_missing: {checkpoint}'
        return context

    try:
        payload = load_checkpoint(checkpoint, map_location='cpu')
        validate_checkpoint_identity(payload, dataset, model_key)
        context.payload_summary = {
            'epochs': int(payload.get('config', {}).get('training', {}).get('epochs', 0) or 0),
            'best_epoch': int(payload.get('epoch', 0) or 0),
            'best_val_mse': float(payload.get('best_validation_metric', math.nan)),
        }
        del payload
        evaluation = evaluate_checkpoint(
            checkpoint,
            split=EVAL_SPLIT,
            model_name=model_key,
            device=options.device,
            batch_size=options.batch_size,
        )
    except Exception as exc:  # noqa: BLE001 - recorded per-model, run continues
        context.reason = f'dense_evaluation_failed: {exc}'
        return context

    context.evaluation = evaluation
    try:
        context.advisory = csv_advisory_check(
            evaluation, dataset, model_display, Path(options.output_root) / 'all_model_results.csv'
        )

        reference_path = dense_reference_path(options.output_root, dataset, model_display, options.device)
        reference = None if options.regenerate_dense_references else load_dense_reference(reference_path)
        if reference is None:
            reference = build_dense_reference(evaluation, dataset, model_display, options.device, checkpoint)
            save_dense_reference(reference_path, reference)
            # Prove in-run determinism immediately: a second evaluation must
            # reproduce the freshly created reference exactly.
            second = evaluate_checkpoint(
                checkpoint, split=EVAL_SPLIT, model_name=model_key, device=options.device, batch_size=options.batch_size
            )
            issues = check_dense_consistency(second, reference)
            if issues:
                context.status = 'failed'
                context.reason = 'dense_consistency_failed_on_reference_creation: ' + '; '.join(issues)
                print(explain_dense_consistency_failure(dataset, model_display, options.device, issues))
                return context
            context.status = 'reference_created'
            return context

        try:
            assert_dense_reference_device_matches(reference, options.device)
        except ValueError as exc:
            context.status = 'failed'
            context.reason = f'dense_reference_device_mismatch: {exc}'
            print(explain_dense_consistency_failure(dataset, model_display, options.device, [str(exc)]))
            return context

        issues = check_dense_consistency(evaluation, reference)
        if issues:
            context.status = 'failed'
            context.reason = 'dense_consistency_failed: ' + '; '.join(issues)
            print(explain_dense_consistency_failure(dataset, model_display, options.device, issues))
            return context
    except Exception as exc:  # noqa: BLE001 - recorded per-model, run continues
        context.status = 'failed'
        context.reason = f'dense_reference_check_failed: {exc}'
        return context

    context.status = 'ok'
    return context


# Scoring and masking run on `PipelineOptions.pruning_device` (the evaluation
# device unless set otherwise). Pruned checkpoints are always saved from CPU
# tensors so they load anywhere. DepGraph surgery alone stays on CPU: it runs
# in a spawned subprocess, and torch_pruning's device-side asserts would
# otherwise poison the parent's CUDA context.
DEPGRAPH_DEVICE = torch.device('cpu')
#: Fallback when a method config does not state its calibration budget.
DEFAULT_CALIBRATION_BATCHES = 32


def _pruning_device(method: str, options: PipelineOptions) -> torch.device:
    return DEPGRAPH_DEVICE if method == 'DepGraph' else options.pruning_device


def _load_model_for_pruning(
    context: DenseContext, options: PipelineOptions, device: torch.device | None = None
) -> tuple[torch.nn.Module, dict[str, Any]]:
    from riskaware_pruning.evaluation.evaluate import load_model_from_checkpoint

    return load_model_from_checkpoint(
        context.checkpoint_path,
        model_name=context.model_key,
        device=device or options.pruning_device,
        use_model_object=False,
    )


def _example_batch(payload: dict[str, Any], options: PipelineOptions, device: torch.device | None = None) -> dict[str, Any]:
    loader_settings = resolve_checkpoint_evaluation_settings(payload, require_data_path=True)
    settings = loader_settings['data_settings']
    loader, _ = build_evaluation_loader(
        settings['data_path'],
        target_column=settings['target_column'],
        lookback=settings['lookback'],
        split=EVAL_SPLIT,
        batch_size=options.batch_size,
        feature_columns=loader_settings['feature_columns'],
        window_config=loader_settings['window_config'],
    )
    return move_batch_to_device(dict(first_batch(loader)), device or options.pruning_device)


def _calibration_batches(payload: dict[str, Any], options: PipelineOptions, method_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic calibration batches for gradient-based pruners (Taylor):
    the first N batches of the configured chronological split. Defaults to the
    validation split so pruning scores never see test data."""
    split = str(method_config.get('calibration_split', 'val'))
    num_batches = int(method_config.get('calibration_batches', DEFAULT_CALIBRATION_BATCHES))
    loader_settings = resolve_checkpoint_evaluation_settings(payload, require_data_path=True)
    settings = loader_settings['data_settings']
    loader, _ = build_evaluation_loader(
        settings['data_path'],
        target_column=settings['target_column'],
        lookback=settings['lookback'],
        split=split,
        batch_size=options.batch_size,
        feature_columns=loader_settings['feature_columns'],
        window_config=loader_settings['window_config'],
    )
    batches: list[dict[str, Any]] = []
    for batch in loader:
        batches.append(move_batch_to_device(dict(batch), options.pruning_device))
        if len(batches) >= num_batches:
            break
    if not batches:
        raise ValueError(f'Calibration split {split!r} produced no batches.')
    return batches


def _calibration_target_inverse_transform(payload: dict[str, Any], options: PipelineOptions, method_config: dict[str, Any]) -> dict[str, Any]:
    """Model-space -> raw-return target mapping for the calibration split, as used
    by the reported financial metrics (for validation selection on Sortino / MDD)."""
    loader_settings = resolve_checkpoint_evaluation_settings(payload, require_data_path=True)
    settings = loader_settings['data_settings']
    _, dataset_spec = build_evaluation_loader(
        settings['data_path'],
        target_column=settings['target_column'],
        lookback=settings['lookback'],
        split=str(method_config.get('calibration_split', 'val')),
        batch_size=options.batch_size,
        feature_columns=loader_settings['feature_columns'],
        window_config=loader_settings['window_config'],
    )
    return _target_inverse_transform(payload, dataset_spec)


def pruned_checkpoint_dir(options: PipelineOptions, dataset: str, model_display: str, method: str, rate: float, seed: int) -> Path:
    return (
        Path(options.output_root)
        / 'pruned_checkpoints'
        / dataset
        / model_display
        / method
        / f'rate_{rate:g}_seed_{seed}'
    )


def _save_pruned_checkpoint(
    out_dir: Path,
    outcome: PruningOutcome,
    dense_payload: dict[str, Any],
    context: DenseContext,
    rate: float,
    options: PipelineOptions,
) -> Path:
    ensure_dir(out_dir)
    pruning_device = _pruning_device(outcome.method, options)
    outcome.model.to('cpu')  # device-independent checkpoint
    pruning_metadata = {
        'pruning_method': outcome.method,
        'mode': outcome.mode,
        'structural_pruning_applied': outcome.structural_pruning_applied,
        'pruning_rate': rate,
        'target_sparsity': rate,
        'seed': options.seed,
        'experiment_protocol': EXPERIMENT_PROTOCOL,
        'pruning_device': pruning_device.type,
        'calibration_batches': outcome.details.get('calibration_batches'),
        'evaluation_device': options.device.type,
        'dense_checkpoint_path': str(context.checkpoint_path),
        'parameters_before': outcome.parameters_before,
        'parameters_after': outcome.parameters_after,
        'parameter_reduction': outcome.parameter_reduction,
        'note': outcome.note,
        **outcome.budget.as_dict(),
        'details': outcome.details,
    }
    run_config = dict(dense_payload.get('config', {}))
    run_config['pruning'] = {
        'method': outcome.method,
        'pruning_rate': rate,
        'seed': options.seed,
        'selection_budget': 'parameter_matched' if outcome.method in MASKING_METHODS else 'depgraph_pruning_ratio',
        'config': f'configs/pruning/{method_config_filename(outcome.method)}',
    }
    payload = {
        'model_state_dict': outcome.model.state_dict(),
        # The full model object is required for structurally pruned models,
        # whose tensor shapes no longer match the dense config.
        'model_object': outcome.model,
        'model_config': dense_payload.get('model_config'),
        'config': run_config,
        'scaler_metadata': dense_payload.get('scaler_metadata'),
        'dataset_metadata': dense_payload.get('dataset_metadata'),
        'pruning_method': outcome.method,
        'target_sparsity': rate,
        'achieved_sparsity': outcome.budget.achieved_parameter_sparsity,
        'pruning_metadata': pruning_metadata,
    }
    checkpoint_path = out_dir / 'model.pt'
    torch.save(payload, checkpoint_path)
    write_yaml(out_dir / 'config.yaml', run_config)
    write_json(out_dir / 'pruning_metadata.json', pruning_metadata)
    return checkpoint_path


def _base_row(context: DenseContext, method: str, rate: float, options: PipelineOptions, mode: str) -> dict[str, Any]:
    return {
        'dataset': context.dataset,
        'model': context.model_display,
        'method': method,
        'seed': options.seed,
        'pruning_rate': rate,
        'target_sparsity': rate,
        'mode': mode,
        'device': options.device.type,
        'eval_split': EVAL_SPLIT,
        'dense_consistency': context.status,
        'experiment_protocol': EXPERIMENT_PROTOCOL,
        'pruning_device': _pruning_device(method, options).type,
        **_dense_metric_columns(context.evaluation),
    }


def _method_mode(method: str) -> str:
    return 'masking' if method in MASKING_METHODS else 'structural'


def expected_pending_row(dataset: str, model_display: str, method: str, rate: float, options: PipelineOptions) -> dict[str, Any]:
    """Placeholder row registered at run start, replaced when the experiment executes."""
    method = DENSE_METHOD if method == DENSE_METHOD else canonical_method_name(method)
    return {
        'dataset': dataset,
        'model': model_display,
        'method': method,
        'seed': options.seed,
        'pruning_rate': rate,
        'device': options.device.type,
        'experiment_protocol': EXPERIMENT_PROTOCOL,
        'status': 'pending',
    }


def dense_result_row(context: DenseContext, options: PipelineOptions, latency_ms: float | None = None) -> dict[str, Any]:
    """Main-schema row for the dense baseline of one (dataset, model).

    Dense is recorded as its own method row so the comparison CSV has one
    common metric schema instead of repeated `dense_*` columns. Energy/CO2 are
    left blank: this pipeline never benchmarks the dense checkpoint's energy.
    """
    evaluation = context.evaluation or {}
    return {
        'dataset': context.dataset,
        'model': context.model_display,
        'method': DENSE_METHOD,
        'seed': options.seed,
        'pruning_rate': 0,
        'device': options.device.type,
        'experiment_protocol': EXPERIMENT_PROTOCOL,
        'params': evaluation.get('parameter_count'),
        'mse': evaluation.get('mse'),
        'mae': evaluation.get('mae'),
        'directional_accuracy': evaluation.get('directional_accuracy'),
        'sortino_ratio': evaluation.get('strategy_sortino_ratio'),
        'max_drawdown': evaluation.get('strategy_max_drawdown'),
        'latency_ms': latency_ms,
        'achieved_group_sparsity': 0.0,
        'achieved_parameter_sparsity': 0.0,
        'structural_pruning_applied': False,
        'parameter_reduction': 0,
        'status': 'completed' if context.consistent else 'failed',
        'failure_reason': None if context.consistent else context.reason,
    }


def run_experiment(
    context: DenseContext,
    method_name: str,
    rate: float,
    options: PipelineOptions,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one (dataset, model, method, rate) experiment; returns CSV rows."""
    method = canonical_method_name(method_name)
    mode = _method_mode(method)
    row = _base_row(context, method, rate, options, mode)

    if not context.consistent:
        row.update({'status': 'skipped', 'skipped_reason': context.reason})
        return row, None

    try:
        configure_deterministic_evaluation()
        torch.manual_seed(options.seed)
        prune_device = _pruning_device(method, options)
        model, dense_payload = _load_model_for_pruning(context, options, prune_device)
        method_config = load_method_config(method, options.config_dir)
        pruning_context = PruningContext(
            dataset=context.dataset,
            model_display=context.model_display,
            model_key=context.model_key,
            seed=options.seed,
            device=prune_device,
            method_config=method_config,
            example_batch=_example_batch(dense_payload, options, prune_device) if method == 'DepGraph' else None,
            calibration_batches=(
                _calibration_batches(dense_payload, options, method_config)
                if method in CALIBRATION_METHODS
                else None
            ),
            target_inverse_transform=(
                _calibration_target_inverse_transform(dense_payload, options, method_config)
                if method in FINANCIAL_SELECTION_METHODS
                else None
            ),
        )
        if method == 'DepGraph':
            # DepGraph tracing can hang forever on some models (e.g. Informer);
            # the surgery runs in a killable subprocess with a wall-clock budget.
            outcome = prune_depgraph_with_timeout(model, rate, pruning_context, options.depgraph_timeout_seconds)
        else:
            outcome = get_pruning_method(method)(model, rate, pruning_context)

        out_dir = pruned_checkpoint_dir(options, context.dataset, context.model_display, method, rate, options.seed)
        pruned_checkpoint = _save_pruned_checkpoint(out_dir, outcome, dense_payload, context, rate, options)

        pruned_evaluation = evaluate_checkpoint(
            pruned_checkpoint,
            split=EVAL_SPLIT,
            model_name=context.model_key,
            device=options.device,
            batch_size=options.batch_size,
        )
        write_json(out_dir / 'metrics_pruned.json', pruned_evaluation)

        dense_latency, pruned_latency = benchmark_checkpoint_latency_pair(
            context.checkpoint_path,
            pruned_checkpoint,
            model_name=context.model_key,
            batch_size=options.batch_size,
            warmup=options.latency_warmup,
            repeats=options.latency_repeats,
            device=options.device,
        )

        energy_kwh = math.nan
        co2_kg = math.nan
        if options.measure_energy:
            from riskaware_pruning.evaluation.energy import benchmark_checkpoint_energy

            energy = benchmark_checkpoint_energy(
                pruned_checkpoint,
                model_name=context.model_key,
                batch_size=options.batch_size,
                num_batches=options.energy_batches,
                device=options.device,
                emissions_output_dir=Path(options.output_root) / 'metrics' / 'codecarbon',
            )
            energy_kwh = energy.get('energy_kwh', math.nan)
            co2_kg = energy.get('co2_kg', math.nan)
    except DepGraphTimeoutError as exc:
        row.update({'status': 'skipped', 'skipped_reason': f'depgraph_timeout: {exc}'})
        return row, None
    except DepGraphUnsupportedError as exc:
        row.update({'status': 'skipped', 'skipped_reason': f'depgraph_unsupported: {exc}'})
        return row, None
    except Exception as exc:  # noqa: BLE001 - one failed method must not stop the others
        traceback.print_exc()
        row.update({'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
        return row, None

    notes = [outcome.note]
    if context.advisory:
        notes.append(context.advisory)
    if pruned_latency.get('latency_measurement_suspect') and mode == 'masking':
        notes.append('latency_measurement_suspect')

    row.update(
        {
            'status': 'completed',
            'pruned_mse': pruned_evaluation.get('mse'),
            'pruned_mae': pruned_evaluation.get('mae'),
            'pruned_directional_accuracy': pruned_evaluation.get('directional_accuracy'),
            'pruned_sortino_ratio': pruned_evaluation.get('strategy_sortino_ratio'),
            'pruned_max_drawdown': pruned_evaluation.get('strategy_max_drawdown'),
            'latency_ms_dense': dense_latency.get('latency_median_ms'),
            'latency_ms_pruned': pruned_latency.get('latency_median_ms'),
            'num_test_examples': pruned_evaluation.get('num_test_examples'),
            'num_test_batches': pruned_evaluation.get('num_test_batches'),
            **outcome.budget.as_dict(),
            'structural_pruning_applied': outcome.structural_pruning_applied,
            'parameter_reduction': outcome.parameter_reduction,
            'parameters_before': outcome.parameters_before,
            'parameters_after': outcome.parameters_after,
            'energy_kwh_pruned': energy_kwh,
            'co2_kg_pruned': co2_kg,
            'pruned_checkpoint_path': str(pruned_checkpoint),
            'calibration_batches': outcome.details.get('calibration_batches') or None,
            'note': '; '.join(notes),
            # Method-specific metadata columns (e.g. RiskAwareTaylor's
            # alpha/beta/gamma and stress/downside fractions, or
            # RiskAwareTaylorV2's aggregation and Taylor-overlap diagnostics).
            **(outcome.details.get('reporting') or {}),
        }
    )

    legacy_row = {
        'dataset': context.dataset,
        'model': context.model_display,
        'method': method,
        'pruning_rate': rate,
        'seed': options.seed,
        'split': EVAL_SPLIT,
        'epochs': context.payload_summary.get('epochs'),
        'best_epoch': context.payload_summary.get('best_epoch'),
        'best_val_mse': context.payload_summary.get('best_val_mse'),
        'metric_scale': 'real_return',
        'parameters': outcome.parameters_after,
        'sparsity': outcome.budget.achieved_parameter_sparsity,
        'latency_ms_per_batch': pruned_latency.get('latency_median_ms'),
        'latency_ms_per_example': pruned_latency.get('latency_per_example_ms'),
        'energy_kwh': energy_kwh,
        'co2_kg': co2_kg,
        'mse': pruned_evaluation.get('mse'),
        'mae': pruned_evaluation.get('mae'),
        'directional_accuracy': pruned_evaluation.get('directional_accuracy'),
        'sortino_ratio': pruned_evaluation.get('strategy_sortino_ratio'),
        'max_drawdown': pruned_evaluation.get('strategy_max_drawdown'),
    }
    return row, legacy_row


def run_model(
    dataset: str,
    model_display: str,
    model_key: str,
    methods: list[str],
    rates: list[float],
    options: PipelineOptions,
    store: PruningResultStore,
) -> list[dict[str, Any]]:
    """Run all requested methods x rates for one model; returns saved rows."""
    print(f'[{dataset}/{model_display}] dense evaluation and consistency check on {options.device.type} ...')
    context = prepare_dense_context(dataset, model_display, model_key, options)
    if context.consistent:
        print(f'[{dataset}/{model_display}] dense consistency: {context.status}')
        if context.advisory:
            print(f'[{dataset}/{model_display}] {context.advisory}')
    else:
        print(f'[{dataset}/{model_display}] dense consistency FAILED -> skipping all methods: {context.reason}')

    # Record the dense baseline as its own method row up front (no latency
    # yet); refreshed with the measured dense latency after the method loop.
    store.save_main(dense_result_row(context, options))

    rows: list[dict[str, Any]] = []
    for method in methods:
        for rate in rates:
            print(f'[{dataset}/{model_display}] {method} @ rate {rate:g} ...')
            row, legacy_row = run_experiment(context, method, rate, options)
            store.save(row, legacy_row)
            status = row.get('status')
            detail = row.get('failure_reason') or row.get('skipped_reason') or ''
            print(f'[{dataset}/{model_display}] {method} @ rate {rate:g}: {status}{" - " + detail if detail else ""}')
            rows.append(row)

    dense_latencies = [
        float(row['latency_ms_dense'])
        for row in rows
        if row.get('latency_ms_dense') is not None and math.isfinite(float(row['latency_ms_dense']))
    ]
    if dense_latencies:
        store.save_main(dense_result_row(context, options, latency_ms=statistics.median(dense_latencies)))
    return rows
