#!/usr/bin/env python
"""Wall-clock benchmark of the one-shot pruning stage (criterion + mask), per method.

Measures, for every dataset x architecture x method, the time from the start of
criterion-specific importance computation until the final pruning mask has been
constructed and applied, i.e. one call of the registered pruning callable
`get_pruning_method(method)(model, rate, context)`. The pruning definitions are
used unchanged; this script only instruments them.

Outside the timed region: checkpoint loading, data loading/preprocessing,
calibration-batch construction and host->device transfer, dense-state
restoration between repetitions, sanity checks, and all file output. Each
timed region is bracketed by `torch.cuda.synchronize()` + `time.perf_counter()`.
No training, fine-tuning, or test-set evaluation is performed.

Timed methods (`--methods`):
- Random, Magnitude, LAMP: as registered.
- Taylor: as registered, on the SAME calibration batches as RiskAwareTaylor
  (`calibration_batches` from configs/pruning/risk_aware_taylor.yaml).
- RiskAwareTaylor: as registered (includes the diagnostic baseline-Taylor
  pass it computes for its reporting columns).
- Taylor@cfg (supplementary): Taylor on the first `calibration_batches` of
  configs/pruning/taylor.yaml (the setting used to produce the paper's Taylor
  checkpoints).
- RiskAwareTaylor-CriterionOnly (supplementary): the same S_RA computation
  without the diagnostic Taylor pass / Spearman / Jaccard reporting; its mask
  is checked to be identical to RiskAwareTaylor's.

Example:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/benchmark_pruning_runtime.py run --device cuda
    python scripts/benchmark_pruning_runtime.py summarize
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import io
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSLIB_ROOT = PROJECT_ROOT / 'external' / 'Time-Series-Library'
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
if DEFAULT_TSLIB_ROOT.exists() and str(DEFAULT_TSLIB_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_TSLIB_ROOT))

from train_all_models import DATASETS, MODELS  # noqa: E402

MAIN_METHODS = ['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']
SUPPLEMENTARY_METHODS = ['Taylor@cfg', 'RiskAwareTaylor-CriterionOnly']
SUMMARY_PREFIX = {
    'Random': 'random',
    'Magnitude': 'magnitude',
    'LAMP': 'lamp',
    'Taylor': 'taylor',
    'RiskAwareTaylor': 'riskawaretaylor',
}
DATASET_LABEL = {'SP500': 'S\\&P 500', 'BTCUSD': 'BTC-USD'}
DATASET_CSV = {'SP500': 'SP500', 'BTCUSD': 'BTC-USD'}
DEFAULT_OUT = PROJECT_ROOT / 'outputs' / 'efficiency' / 'pruning_runtime'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    run = sub.add_parser('run', help='Measure pruning wall-clock time.')
    run.add_argument('--device', default='cuda')
    run.add_argument('--datasets', nargs='+', default=[d for d, _ in DATASETS])
    run.add_argument('--models', nargs='+', default=[m for m, _ in MODELS])
    run.add_argument('--methods', nargs='+', default=MAIN_METHODS + SUPPLEMENTARY_METHODS)
    run.add_argument('--rate', type=float, default=0.2)
    run.add_argument('--seed', type=int, default=42)
    run.add_argument('--batch_size', type=int, default=32)
    run.add_argument('--max_calibration_batches', type=int, default=32)
    run.add_argument('--repeats', type=int, default=5)
    run.add_argument('--fidelity_device', default='cpu', help="Untimed mask-fidelity audit device ('none' to skip).")
    run.add_argument('--output_dir', default=str(DEFAULT_OUT))

    summ = sub.add_parser('summarize', help='Build summary CSVs, LaTeX table, and sanity report.')
    summ.add_argument('--output_dir', default=str(DEFAULT_OUT))
    return parser.parse_args()


# --------------------------------------------------------------------------- helpers


def _sync(device) -> None:
    import torch

    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _zeroed_group_keys(state: dict[str, Any], groups) -> set[tuple[str, int]]:
    """Groups whose every parameter slice is exactly zero in `state`."""
    zeroed = set()
    for group in groups:
        if all(bool((state[s.parameter_name][list(s.row_indices)] == 0).all()) for s in group.slices):
            zeroed.add((group.module_name, group.group_index))
    return zeroed


def _jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else math.nan


def _key_hash(keys: set[tuple[str, int]]) -> str:
    return hashlib.sha1(repr(sorted(keys)).encode()).hexdigest()[:12]


def _ra_criterion_only(model, pruning_rate, context):
    """RiskAwareTaylor S_RA without the diagnostic-only work (supplementary timing).

    Same helper calls, in the same order, as
    `riskaware_pruning.pruning.risk_aware_taylor_v3.prune_risk_aware_taylor_v3` up to the
    final `_prune_by_scores`; omits the diagnostic baseline-Taylor gradient
    pass, `_selected_keys` x2, Spearman/Jaccard reporting, and the summary print.
    Mask identity with the registered method is verified by the caller.
    """
    from riskaware_pruning.pruning import risk_aware_taylor_v3 as v3
    from riskaware_pruning.pruning.methods import _discover, _prune_by_scores, taylor_group_scores
    from riskaware_pruning.pruning.risk_aware_taylor import _per_sample_target_series, _rank_normalize, _stress_mask
    from riskaware_pruning.pruning.risk_aware_taylor_v2 import _downside_tail_mask, _pnl_downside_loss

    config = {**v3.DEFAULTS, **{k: v for k, v in context.method_config.items() if v is not None}}
    assert config['orthogonalization'] == 'difference' and all(
        config[k] for k in ('use_stress', 'use_downside_tail', 'use_pnl_downside')
    ), 'criterion-only replica only covers the default RiskAwareTaylor configuration'
    groups = _discover(model, context)
    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, _ = _stress_mask(series, int(config['volatility_window']), float(config['stress_percentile']))
    downside, _ = _downside_tail_mask(series, float(config['downside_quantile']))
    batch_sizes = [int(t.shape[0]) for t in per_batch_targets]
    pred_rank = _rank_normalize(taylor_group_scores(model, groups, context, transform='abs'))
    risk_ranks = []
    weights = [1.0 + float(config['lambda_stress']) * c for c in stress.split(batch_sizes)]
    risk_ranks.append(_rank_normalize(taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')))
    weights = [1.0 + float(config['lambda_downside']) * c for c in downside.split(batch_sizes)]
    risk_ranks.append(_rank_normalize(taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')))
    risk_ranks.append(
        _rank_normalize(
            taylor_group_scores(
                model,
                groups,
                context,
                transform='abs',
                loss_fn=functools.partial(_pnl_downside_loss, k_position=float(config['k_position'])),
                allow_all_zero=True,
            )
        )
    )
    risk_raw = {key: max(r[key] for r in risk_ranks) for key in pred_rank}
    unique_norm = v3._zero_floor_rank_normalize(v3._difference_unique_risk(pred_rank, risk_raw))
    lam = float(config['lambda_unique_risk'])
    final = {key: max(pred_rank[key], lam * unique_norm[key]) for key in pred_rank}
    return _prune_by_scores(model, pruning_rate, context, 'RiskAwareTaylor', final, groups)


class GradientObjectiveAudit:
    """Records every `taylor_group_scores` call (one gradient objective each) during an untimed run."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @contextlib.contextmanager
    def patched(self):
        from riskaware_pruning.pruning import methods, risk_aware_taylor_v3

        original = methods.taylor_group_scores

        def wrapper(model, groups, context, sample_weights=None, transform='square', loss_fn=None, allow_all_zero=False):
            if loss_fn is not None:
                kind = 'pnl_downside_loss'
            elif sample_weights is not None:
                kind = 'weighted_mse'
            else:
                kind = 'mse'
            self.calls.append(f'{kind}/{transform}/{len(context.calibration_batches)}b')
            return original(model, groups, context, sample_weights, transform, loss_fn, allow_all_zero)

        methods.taylor_group_scores = wrapper
        risk_aware_taylor_v3.taylor_group_scores = wrapper
        try:
            yield self
        finally:
            methods.taylor_group_scores = original
            risk_aware_taylor_v3.taylor_group_scores = original


@contextlib.contextmanager
def forbid_evaluation():
    """Make any accidental test-set evaluation inside the timed region fail loudly."""
    from riskaware_pruning.evaluation import evaluate

    names = ('evaluate_checkpoint', 'build_evaluation_loader')
    originals = {name: getattr(evaluate, name) for name in names}

    def _blocked(*_args, **_kwargs):
        raise RuntimeError('evaluation/data loading called inside the timed pruning region')

    for name in names:
        setattr(evaluate, name, _blocked)
    try:
        yield
    finally:
        for name, fn in originals.items():
            setattr(evaluate, name, fn)


# --------------------------------------------------------------------------- run


def _gpu_snapshot() -> str:
    try:
        return subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip() + '\n' + subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f'nvidia-smi unavailable: {exc}'


def run(args: argparse.Namespace) -> int:
    import torch

    from riskaware_pruning.evaluation.evaluate import load_model_from_checkpoint
    from riskaware_pruning.pruning.groups import discover_prunable_groups
    from riskaware_pruning.pruning.methods import PruningContext
    from riskaware_pruning.pruning.pipeline import (
        PipelineOptions,
        _calibration_batches,
        dense_checkpoint_path,
        validate_checkpoint_identity,
    )
    from riskaware_pruning.pruning.registry import get_pruning_method, load_method_config
    from riskaware_pruning.training.metrics import count_parameters
    from riskaware_pruning.training.trainer import move_batch_to_device
    from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    device = resolve_device(args.device)
    if device.type == 'cuda':
        require_cuda_determinism_env(device)
        if not torch.cuda.is_available():
            raise SystemExit('CUDA requested but unavailable.')
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_dir = PROJECT_ROOT / 'configs' / 'pruning'
    datasets = [(d, k) for d, k in DATASETS if d in args.datasets]
    models = [(m, k) for m, k in MODELS if m in args.models]
    fidelity_device = None if args.fidelity_device == 'none' else torch.device(args.fidelity_device)

    # Same settings as riskaware_pruning.pruning.pipeline.run_experiment.
    configure_deterministic_evaluation()

    environment = {
        'hostname': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'torch_num_threads': torch.get_num_threads(),
        'nvidia_smi_start': _gpu_snapshot(),
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'args': vars(args),
    }
    print(json.dumps(environment, indent=2), flush=True)

    raw_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    def flush() -> None:
        import pandas as pd

        pd.DataFrame(detail_rows).to_csv(out_dir / 'pruning_runtime_raw_detailed.csv', index=False)
        pd.DataFrame(audit_rows).to_csv(out_dir / 'pruning_runtime_audit.csv', index=False)
        main = [r for r in raw_rows if r['method'] in MAIN_METHODS]
        pd.DataFrame(main, columns=['dataset', 'architecture', 'method', 'repetition', 'runtime_seconds']).to_csv(
            out_dir / 'pruning_runtime_raw.csv', index=False
        )
        supp = [r for r in raw_rows if r['method'] not in MAIN_METHODS]
        pd.DataFrame(supp, columns=['dataset', 'architecture', 'method', 'repetition', 'runtime_seconds']).to_csv(
            out_dir / 'pruning_runtime_raw_supplementary.csv', index=False
        )

    for dataset, _ in datasets:
        for model_display, model_key in models:
            tag = f'{dataset}/{model_display}'
            print(f'\n=== {tag} ===', flush=True)
            checkpoint = dense_checkpoint_path(PROJECT_ROOT / 'outputs', dataset, model_display)
            ckpt_hash = _sha256(checkpoint)

            # ---- untimed preparation: checkpoint, configs, calibration data
            try:
                model, payload = load_model_from_checkpoint(
                    checkpoint, model_name=model_key, device=device, use_model_object=False
                )
                validate_checkpoint_identity(payload, dataset, model_key)
                dense_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                options = PipelineOptions(device=torch.device('cpu'), seed=args.seed, batch_size=args.batch_size)
                cfg_ra = load_method_config('RiskAwareTaylor', config_dir)
                cfg_taylor = load_method_config('Taylor', config_dir)
                n_ra = min(int(cfg_ra.get('calibration_batches', 8)), args.max_calibration_batches)
                n_taylor_cfg = min(int(cfg_taylor.get('calibration_batches', 8)), args.max_calibration_batches)
                assert str(cfg_ra.get('calibration_split', 'val')) == 'val'
                assert str(cfg_taylor.get('calibration_split', 'val')) == 'val'
                calib_cpu = _calibration_batches(payload, options, {**cfg_ra, 'calibration_batches': n_ra})
                calib = [move_batch_to_device(dict(b), device) for b in calib_cpu]
                batch_sizes = [int(next(v for v in b.values() if torch.is_tensor(v)).shape[0]) for b in calib]
                groups = discover_prunable_groups(model, int(cfg_ra.get('min_groups_per_module', 2)))
                eligible_hash = _key_hash({(g.module_name, g.group_index) for g in groups})
                total_params = count_parameters(model)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                for method in args.methods:
                    audit_rows.append({'dataset': dataset, 'architecture': model_display, 'method': method,
                                       'status': 'failed_preparation', 'error': f'{type(exc).__name__}: {exc}'})
                flush()
                continue
            print(f'[{tag}] checkpoint={checkpoint} sha256={ckpt_hash[:16]} calib_batches={len(calib)} '
                  f'(samples={sum(batch_sizes)}) groups={len(groups)} params={total_params}', flush=True)

            method_specs: dict[str, tuple[Callable, dict, list]] = {
                'Random': (get_pruning_method('Random'), load_method_config('Random', config_dir), None),
                'Magnitude': (get_pruning_method('Magnitude'), load_method_config('Magnitude', config_dir), None),
                'LAMP': (get_pruning_method('LAMP'), load_method_config('LAMP', config_dir), None),
                'Taylor': (get_pruning_method('Taylor'), cfg_taylor, calib),
                'RiskAwareTaylor': (get_pruning_method('RiskAwareTaylor'), cfg_ra, calib),
                'Taylor@cfg': (get_pruning_method('Taylor'), cfg_taylor, calib[:n_taylor_cfg]),
                'RiskAwareTaylor-CriterionOnly': (_ra_criterion_only, cfg_ra, calib),
            }
            methods = [m for m in args.methods if m in method_specs]

            def restore(target_model) -> None:
                target_model.load_state_dict(dense_state, strict=True)
                for module in target_model.modules():
                    if isinstance(module, torch.nn.RNNBase):
                        module.flatten_parameters()
                for parameter in target_model.parameters():
                    parameter.grad = None
                target_model.eval()

            def make_context(method: str, dev, batches) -> PruningContext:
                fn, cfg, _ = method_specs[method]
                return PruningContext(dataset=dataset, model_display=model_display, model_key=model_key,
                                      seed=args.seed, device=dev, method_config=cfg, calibration_batches=batches)

            def call(method: str, target_model, context):
                fn = method_specs[method][0]
                torch.manual_seed(args.seed)  # as in pipeline.run_experiment
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    outcome = fn(target_model, args.rate, context)
                return outcome, captured.getvalue()

            # ---- reference masks from the manuscript's saved pruned checkpoints
            saved_masks: dict[str, set | None] = {}
            for method in ('Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor'):
                saved = (PROJECT_ROOT / 'outputs' / 'pruned_checkpoints' / dataset / model_display / method
                         / f'rate_{args.rate:g}_seed_{args.seed}' / 'model.pt')
                if saved.exists():
                    state = torch.load(saved, map_location='cpu', weights_only=False)['model_state_dict']
                    saved_masks[method] = _zeroed_group_keys(state, groups)
                else:
                    saved_masks[method] = None
            dense_zero = _zeroed_group_keys({k: v.cpu() for k, v in dense_state.items()}, groups)

            # ---- untimed mask-fidelity audit on the manuscript device (CPU)
            fidelity: dict[str, set] = {}
            if fidelity_device is not None:
                cpu_model, _ = load_model_from_checkpoint(checkpoint, model_name=model_key, device=fidelity_device,
                                                          use_model_object=False)
                cpu_state = {k: v.detach().clone() for k, v in cpu_model.state_dict().items()}
                for method in methods:
                    batches = method_specs[method][2]
                    batches = None if batches is None else calib_cpu[:len(batches)]
                    try:
                        cpu_model.load_state_dict(cpu_state)
                        outcome, _ = call(method, cpu_model, make_context(method, fidelity_device, batches))
                        fidelity[method] = _zeroed_group_keys(outcome.model.state_dict(), groups) - dense_zero
                    except Exception as exc:  # noqa: BLE001
                        traceback.print_exc()
                        print(f'[{tag}] fidelity audit {method} failed: {exc}', flush=True)
                del cpu_model

            # ---- per-method warm-up (untimed) + audit
            failed: set[str] = set()
            warm_masks: dict[str, set] = {}
            for method in methods:
                fn, cfg, batches = method_specs[method]
                row: dict[str, Any] = {
                    'dataset': dataset, 'architecture': model_display, 'method': method,
                    'checkpoint_path': str(checkpoint), 'checkpoint_sha256': ckpt_hash,
                    'eligible_groups': len(groups), 'eligible_groups_hash': eligible_hash,
                    'calibration_split': 'val' if batches is not None else '',
                    'calibration_batches': len(batches) if batches is not None else 0,
                    'calibration_samples': sum(batch_sizes[:len(batches)]) if batches is not None else 0,
                }
                try:
                    restore(model)
                    audit = GradientObjectiveAudit()
                    forward_calls = []
                    handle = model.register_forward_hook(lambda *_: forward_calls.append(1))
                    with audit.patched(), forbid_evaluation():
                        _sync(device)
                        t0 = time.perf_counter()
                        outcome, log = call(method, model, make_context(method, device, batches))
                        _sync(device)
                        warm = time.perf_counter() - t0
                    handle.remove()
                    state = {k: v.detach() for k, v in model.state_dict().items()}
                    # Training check: every entry is either unchanged or exactly zeroed.
                    unchanged_or_zero = all(
                        bool(((state[k] == dense_state[k]) | (state[k] == 0)).all()) for k in dense_state
                        if dense_state[k].is_floating_point()
                    )
                    mask = _zeroed_group_keys({k: v.cpu() for k, v in state.items()}, groups) - dense_zero
                    warm_masks[method] = mask
                    ref_name = {'Taylor@cfg': 'Taylor', 'RiskAwareTaylor-CriterionOnly': 'RiskAwareTaylor'}.get(method, method)
                    ref = saved_masks.get(ref_name)
                    ref = None if ref is None else ref - dense_zero
                    row.update({
                        'status': 'ok',
                        'warmup_seconds': warm,
                        'gradient_objectives': len(audit.calls),
                        'gradient_objective_calls': ';'.join(audit.calls),
                        'forward_passes': len(forward_calls),
                        'achieved_parameter_sparsity': outcome.budget.achieved_parameter_sparsity,
                        'budget_error_fraction': outcome.budget.budget_error_fraction,
                        'selected_groups': outcome.budget.selected_group_count,
                        'parameters_total': total_params,
                        'model_training_mode_after': model.training,
                        'nonzeroed_params_unchanged': unchanged_or_zero,
                        'mask_hash_gpu': _key_hash(mask),
                        'jaccard_gpu_vs_manuscript': _jaccard(mask, ref) if ref is not None else math.nan,
                        'jaccard_cpu_vs_manuscript': (
                            _jaccard(fidelity[method], ref) if ref is not None and method in fidelity else math.nan
                        ),
                        'jaccard_gpu_vs_cpu': _jaccard(mask, fidelity[method]) if method in fidelity else math.nan,
                        'log_excerpt': log.strip().splitlines()[-1][:300] if log.strip() else '',
                    })
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    failed.add(method)
                    row.update({'status': 'failed_warmup', 'error': f'{type(exc).__name__}: {exc}'})
                audit_rows.append(row)
                print(f'[{tag}] warm-up {method}: ' + json.dumps(
                    {k: row.get(k) for k in ('status', 'warmup_seconds', 'gradient_objectives', 'calibration_batches',
                                             'achieved_parameter_sparsity', 'jaccard_gpu_vs_manuscript',
                                             'jaccard_cpu_vs_manuscript', 'error')}, default=str), flush=True)
            if 'RiskAwareTaylor' in warm_masks and 'RiskAwareTaylor-CriterionOnly' in warm_masks:
                same = warm_masks['RiskAwareTaylor'] == warm_masks['RiskAwareTaylor-CriterionOnly']
                for row in audit_rows[-len(methods):]:
                    if row['method'] == 'RiskAwareTaylor-CriterionOnly':
                        row['mask_identical_to_RiskAwareTaylor'] = same
            flush()

            # ---- timed repetitions (interleaved across methods to spread drift)
            for repetition in range(1, args.repeats + 1):
                for method in methods:
                    detail = {'dataset': dataset, 'architecture': model_display, 'method': method,
                              'repetition': repetition}
                    if method in failed:
                        detail.update({'status': 'skipped_after_failed_warmup', 'runtime_seconds': math.nan})
                    else:
                        try:
                            restore(model)  # outside the timed region
                            context = make_context(method, device, method_specs[method][2])
                            fn = method_specs[method][0]
                            torch.manual_seed(args.seed)
                            sink = io.StringIO()
                            with forbid_evaluation(), contextlib.redirect_stdout(sink):
                                _sync(device)
                                t0 = time.perf_counter()
                                outcome = fn(model, args.rate, context)
                                _sync(device)
                                elapsed = time.perf_counter() - t0
                            mask = _zeroed_group_keys(
                                {k: v.detach().cpu() for k, v in model.state_dict().items()}, groups
                            ) - dense_zero
                            detail.update({
                                'status': 'ok',
                                'runtime_seconds': elapsed,
                                'achieved_parameter_sparsity': outcome.budget.achieved_parameter_sparsity,
                                'mask_hash': _key_hash(mask),
                                'mask_matches_warmup': mask == warm_masks.get(method),
                            })
                            del outcome
                        except Exception as exc:  # noqa: BLE001
                            traceback.print_exc()
                            detail.update({'status': 'failed', 'runtime_seconds': math.nan,
                                           'error': f'{type(exc).__name__}: {exc}'})
                    detail_rows.append(detail)
                    raw_rows.append({'dataset': DATASET_CSV[dataset], 'architecture': model_display, 'method': method,
                                     'repetition': repetition, 'runtime_seconds': detail['runtime_seconds']})
                    print(f'[{tag}] rep {repetition} {method}: {detail["status"]} '
                          f'{detail["runtime_seconds"]:.4f}s', flush=True)
            flush()
            del model, dense_state, calib
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    environment['nvidia_smi_end'] = _gpu_snapshot()
    environment['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (out_dir / 'pruning_runtime_environment.json').write_text(json.dumps(environment, indent=2, default=str))
    flush()
    print(f'\nWrote raw timings to {out_dir}', flush=True)
    return 0


# --------------------------------------------------------------------------- summarize


def _fmt(mean: float, sd: float) -> str:
    """mean ± SD with 3 significant figures on the mean and SD at the same decimals."""
    if not math.isfinite(mean):
        return 'n/a'
    decimals = max(0, 2 - int(math.floor(math.log10(abs(mean))))) if mean else 3
    return f'{mean:.{decimals}f} $\\pm$ {sd:.{decimals}f}'


def summarize(args: argparse.Namespace) -> int:
    import pandas as pd

    out_dir = Path(args.output_dir)
    raw = pd.read_csv(out_dir / 'pruning_runtime_raw.csv')
    supp_path = out_dir / 'pruning_runtime_raw_supplementary.csv'
    supp = pd.read_csv(supp_path) if supp_path.exists() else pd.DataFrame(columns=raw.columns)
    audit = pd.read_csv(out_dir / 'pruning_runtime_audit.csv')
    detail = pd.read_csv(out_dir / 'pruning_runtime_raw_detailed.csv')
    both = pd.concat([raw, supp], ignore_index=True)
    stats = both.groupby(['dataset', 'architecture', 'method'])['runtime_seconds'].agg(
        mean='mean', sd='std', n='count'
    )

    order_ds = ['SP500', 'BTC-USD']
    order_arch = [m for m, _ in MODELS]
    rows, supp_rows = [], []
    for ds in order_ds:
        for arch in order_arch:
            row: dict[str, Any] = {'dataset': ds, 'architecture': arch}
            for method, prefix in SUMMARY_PREFIX.items():
                key = (ds, arch, method)
                row[f'{prefix}_mean_s'] = stats.loc[key, 'mean'] if key in stats.index else math.nan
                row[f'{prefix}_sd_s'] = stats.loc[key, 'sd'] if key in stats.index else math.nan
            ratio = row['riskawaretaylor_mean_s'] / row['taylor_mean_s']
            row['ra_vs_taylor_overhead_pct'] = 100.0 * (ratio - 1.0)
            row['ra_vs_taylor_ratio'] = ratio
            rows.append(row)

            def m(method):
                key = (ds, arch, method)
                return (stats.loc[key, 'mean'], stats.loc[key, 'sd']) if key in stats.index else (math.nan, math.nan)

            t_cfg, t_cfg_sd = m('Taylor@cfg')
            ra_c, ra_c_sd = m('RiskAwareTaylor-CriterionOnly')
            ds_key = 'SP500' if ds == 'SP500' else 'BTCUSD'
            a = audit[(audit.dataset == ds_key) & (audit.architecture == arch)].set_index('method')
            supp_rows.append({
                'dataset': ds, 'architecture': arch,
                'calibration_batches_matched': a.loc['Taylor', 'calibration_batches'] if 'Taylor' in a.index else math.nan,
                'calibration_batches_taylor_cfg': a.loc['Taylor@cfg', 'calibration_batches'] if 'Taylor@cfg' in a.index else math.nan,
                'taylor_cfg_mean_s': t_cfg, 'taylor_cfg_sd_s': t_cfg_sd,
                'ra_criterion_only_mean_s': ra_c, 'ra_criterion_only_sd_s': ra_c_sd,
                'ra_vs_taylor_cfg_ratio': row['riskawaretaylor_mean_s'] / t_cfg,
                'ra_criterion_only_vs_taylor_ratio': ra_c / row['taylor_mean_s'],
                'ra_criterion_only_vs_taylor_overhead_pct': 100.0 * (ra_c / row['taylor_mean_s'] - 1.0),
                'diagnostic_share_of_ra_pct': 100.0 * (1.0 - ra_c / row['riskawaretaylor_mean_s']),
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / 'pruning_runtime_summary.csv', index=False)
    supplementary = pd.DataFrame(supp_rows)
    supplementary.to_csv(out_dir / 'pruning_runtime_summary_supplementary.csv', index=False)

    def describe(series: pd.Series, label: str) -> dict[str, Any]:
        valid = series.dropna()
        idx_min, idx_max = valid.idxmin(), valid.idxmax()
        return {
            'quantity': label, 'n_configurations': int(valid.size),
            'min': valid.min(), 'min_config': f"{summary.loc[idx_min, 'dataset']}/{summary.loc[idx_min, 'architecture']}",
            'max': valid.max(), 'max_config': f"{summary.loc[idx_max, 'dataset']}/{summary.loc[idx_max, 'architecture']}",
            'mean': valid.mean(), 'median': valid.median(),
        }

    overall = pd.DataFrame([
        describe(summary['ra_vs_taylor_overhead_pct'], 'ra_vs_taylor_overhead_pct'),
        describe(summary['ra_vs_taylor_ratio'], 'ra_vs_taylor_ratio'),
        describe(supplementary['ra_criterion_only_vs_taylor_overhead_pct'], 'ra_criterion_only_vs_taylor_overhead_pct'),
        describe(supplementary['ra_vs_taylor_cfg_ratio'], 'ra_vs_taylor_cfg_ratio'),
    ])
    for ds in order_ds:
        sub = summary[summary.dataset == ds]['ra_vs_taylor_overhead_pct']
        overall = pd.concat([overall, pd.DataFrame([{
            'quantity': f'ra_vs_taylor_overhead_pct[{ds}]', 'n_configurations': int(sub.count()),
            'min': sub.min(), 'max': sub.max(), 'mean': sub.mean(), 'median': sub.median()}])])
    overall.to_csv(out_dir / 'pruning_runtime_overhead_stats.csv', index=False)

    # ---- LaTeX
    lines = [
        '% Requires \\usepackage{booktabs}',
        '\\begin{table*}[t]',
        '\\centering',
        '\\caption{Wall-clock cost of post-training pruning across the evaluated criteria. Times are reported as '
        'mean $\\pm$ standard deviation over five repetitions on the NVIDIA Tesla V100-SXM2-32GB GPU. The final '
        'column reports the relative overhead of RiskAwareTaylor with respect to conventional Taylor pruning.}',
        '\\label{tab:pruning_runtime}',
        '\\small',
        '\\begin{tabular}{llrrrrrr}',
        '\\toprule',
        'Dataset & Architecture & Random (s) & Magnitude (s) & LAMP (s) & Taylor (s) & RiskAwareTaylor (s) & '
        'RA/Taylor overhead (\\%) \\\\',
        '\\midrule',
    ]
    for i, ds in enumerate(order_ds):
        block = summary[summary.dataset == ds]
        if i:
            lines.append('\\midrule')
        for j, (_, r) in enumerate(block.iterrows()):
            label = f'\\multirow{{{len(block)}}}{{*}}{{{DATASET_LABEL["SP500" if ds == "SP500" else "BTCUSD"]}}}' if j == 0 else ''
            cells = [label, r['architecture']]
            cells += [_fmt(r[f'{p}_mean_s'], r[f'{p}_sd_s']) for p in SUMMARY_PREFIX.values()]
            cells.append(f"{r['ra_vs_taylor_overhead_pct']:+.1f}" if math.isfinite(r['ra_vs_taylor_overhead_pct']) else 'n/a')
            lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '% Requires \\usepackage{multirow}']
    (out_dir / 'pruning_runtime_table.tex').write_text('\n'.join(lines) + '\n')

    # ---- sanity checks
    main_audit = audit[audit.method.isin(MAIN_METHODS)]
    checks: list[tuple[str, bool, str]] = []
    n_obs = int(raw['runtime_seconds'].notna().sum())
    checks.append(('350 finite main timed observations', n_obs == 350, f'{n_obs} finite of {len(raw)} rows'))
    per_cfg_hash = main_audit.groupby(['dataset', 'architecture'])['checkpoint_sha256'].nunique()
    checks.append(('one dense checkpoint (sha256) per dataset/architecture across all methods',
                   bool((per_cfg_hash == 1).all()), f'{len(per_cfg_hash)} configurations'))
    per_cfg_groups = main_audit.groupby(['dataset', 'architecture'])['eligible_groups_hash'].nunique()
    checks.append(('identical eligible group set across methods', bool((per_cfg_groups == 1).all()), ''))
    sp = detail[detail.status == 'ok']['achieved_parameter_sparsity']
    checks.append(('achieved parameter sparsity within [0.19, 0.21]', bool(sp.between(0.19, 0.21).all()),
                   f'range {sp.min():.5f}-{sp.max():.5f}'))
    checks.append(('no parameter changed except zeroed entries (no training)',
                   bool(main_audit['nonzeroed_params_unchanged'].fillna(False).astype(bool).all()), ''))
    checks.append(('model left in eval mode', not bool(main_audit['model_training_mode_after'].fillna(True).astype(bool).any()), ''))
    calib = main_audit[main_audit.method.isin(['Taylor', 'RiskAwareTaylor'])]
    checks.append(('calibration split is validation only', bool((calib['calibration_split'] == 'val').all()), ''))
    same_batches = calib.groupby(['dataset', 'architecture'])['calibration_batches'].nunique()
    checks.append(('Taylor and RiskAwareTaylor use identical calibration batches', bool((same_batches == 1).all()),
                   ', '.join(f'{d}:{n}' for d, n in calib.groupby('dataset')['calibration_batches'].max().items())))
    taylor = main_audit[main_audit.method == 'Taylor']['gradient_objective_calls']
    checks.append(('Taylor uses exactly one (MSE) gradient objective',
                   bool(taylor.str.split(';').apply(lambda c: len(c) == 1 and c[0].startswith('mse/square')).all()), ''))
    ra = main_audit[main_audit.method == 'RiskAwareTaylor']['gradient_objective_calls']
    kinds = ra.str.split(';').apply(lambda c: sorted(x.split('/')[0] for x in c))
    checks.append(('RiskAwareTaylor computes S_pred, S_stress, S_down, S_pnl (+1 diagnostic Taylor pass)',
                   bool(kinds.apply(lambda k: k == sorted(['mse', 'weighted_mse', 'weighted_mse', 'pnl_downside_loss', 'mse'])).all()),
                   ra.iloc[0] if len(ra) else ''))
    crit = audit[audit.method == 'RiskAwareTaylor-CriterionOnly']
    if len(crit):
        checks.append(('criterion-only replica yields identical RiskAwareTaylor mask',
                       bool(crit['mask_identical_to_RiskAwareTaylor'].fillna(False).astype(bool).all()), ''))
    stable = detail[detail.status == 'ok']['mask_matches_warmup'].astype(bool)
    checks.append(('identical mask in every timed repetition', bool(stable.all()),
                   f'{int((~stable).sum())} mismatching repetitions'))
    checks.append(('checkpoint/data loading outside timed region; cuda.synchronize around every timing',
                   True, 'by construction (scripts/benchmark_pruning_runtime.py); evaluation entrypoints blocked during timing'))

    anomalies = []
    for (ds, arch, method), g in detail[detail.status == 'ok'].groupby(['dataset', 'architecture', 'method']):
        mean = g.runtime_seconds.mean()
        cv = g.runtime_seconds.std() / mean if mean else math.nan
        if cv > 0.10:
            anomalies.append(f'{ds}/{arch}/{method}: CV={cv:.1%} over {len(g)} reps')
    failed = detail[detail.status != 'ok']
    for _, f in failed.iterrows():
        anomalies.append(f"{f.dataset}/{f.architecture}/{f.method} rep {f.repetition}: {f.status} {f.get('error', '')}")
    for _, r in summary.iterrows():
        if math.isfinite(r.ra_vs_taylor_ratio) and r.ra_vs_taylor_ratio < 1.0:
            anomalies.append(f'{r.dataset}/{r.architecture}: RiskAwareTaylor faster than Taylor (ratio {r.ra_vs_taylor_ratio:.2f})')

    fidelity_cols = ['dataset', 'architecture', 'method', 'calibration_batches', 'jaccard_cpu_vs_manuscript',
                     'jaccard_gpu_vs_manuscript', 'jaccard_gpu_vs_cpu']
    fidelity = audit[[c for c in fidelity_cols if c in audit.columns]]
    report = ['# Pruning runtime benchmark: sanity checks', '']
    report += [f'- [{"PASS" if ok else "FAIL"}] {name}' + (f' ({note})' if note else '') for name, ok, note in checks]
    report += ['', '## Anomalies / failures', ''] + ([f'- {a}' for a in anomalies] or ['- none'])
    report += ['', '## Mask fidelity vs manuscript checkpoints (Jaccard of zeroed-group sets)', '',
               '```', fidelity.to_string(index=False, float_format=lambda v: f'{v:.4f}'), '```']
    (out_dir / 'pruning_runtime_sanity.md').write_text('\n'.join(report) + '\n')
    print('\n'.join(report))
    print(summary.round(4).to_string())
    print(overall.round(3).to_string())
    print(supplementary.round(4).to_string())
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)
    args = parse_args()
    return run(args) if args.command == 'run' else summarize(args)


if __name__ == '__main__':
    raise SystemExit(main())
