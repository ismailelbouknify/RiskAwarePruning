"""Structural pruning via torch-pruning's dependency graph (DepGraph).

DepGraph physically removes parameters (tensor shapes change), so it is kept
strictly separate from the masking methods: there is no masking fallback. A
preflight forward pass validates that pruning preserved the output contract
(same shape, finite values) before the pruned model is accepted; any failure
raises `DepGraphUnsupportedError`, which the pipeline records as a safe skip.

Dependency tracing can hang forever on some architectures (e.g. Informer),
inside loops that no in-process timer or signal can interrupt, so the pipeline
runs the whole surgery through `prune_depgraph_with_timeout`: a spawned
subprocess that is killed on timeout, raising `DepGraphTimeoutError` for the
pipeline to record as a safe skip.
"""

from __future__ import annotations

import math
import multiprocessing
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import Any

import torch
from torch import nn

from riskaware_pruning.pruning.groups import BudgetReport
from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome
from riskaware_pruning.training.metrics import count_parameters

DEFAULT_DEPGRAPH_TIMEOUT_SECONDS = 120.0


class DepGraphUnsupportedError(RuntimeError):
    """DepGraph cannot structurally prune this model; skip it safely."""


class DepGraphTimeoutError(RuntimeError):
    """DepGraph exceeded its wall-clock budget; skip it safely."""


def _ignored_layers(model: nn.Module) -> list[nn.Module]:
    """Protect output heads whose width defines the model's output contract."""
    output_dim = int(getattr(model, 'config', {}).get('output_dim', 1) or 1)
    protected_names = {'projection', 'projection_layer', 'head', 'output_layer', 'output_projection'}
    ignored: list[nn.Module] = []
    last_parameterized: nn.Module | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features in {1, output_dim}:
            ignored.append(module)
        if name.split('.')[-1] in protected_names:
            ignored.append(module)
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)) and next(module.parameters(), None) is not None:
            last_parameterized = module
    if last_parameterized is not None:
        ignored.append(last_parameterized)
    return ignored


def _forward_fn(model: nn.Module, example_inputs: Any) -> torch.Tensor:
    return model(example_inputs)


def _example_output(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    with torch.no_grad():
        output = model(batch)
    if not isinstance(output, torch.Tensor):
        raise DepGraphUnsupportedError(f'Model output is {type(output).__name__}, expected a tensor.')
    return output


def prune_depgraph(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """One-shot DepGraph magnitude pruning with built-in preflight validation."""
    try:
        import torch_pruning as tp
    except ModuleNotFoundError as exc:
        raise DepGraphUnsupportedError(f'torch_pruning is not installed: {exc}') from exc

    if context.example_batch is None:
        raise DepGraphUnsupportedError('DepGraph requires an example batch for dependency tracing.')

    model.eval()
    parameters_before = count_parameters(model)
    dense_output = _example_output(model, context.example_batch)

    try:
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs=context.example_batch,
            importance=tp.importance.MagnitudeImportance(p=2),
            pruning_ratio=float(pruning_rate),
            global_pruning=bool(context.method_config.get('global_pruning', False)),
            ignored_layers=_ignored_layers(model),
            forward_fn=_forward_fn,
        )
    except Exception as exc:  # noqa: BLE001 - tracing failures must become clean skips
        raise DepGraphUnsupportedError(f'DepGraph preflight failed while building the dependency graph: {exc}') from exc

    try:
        total_group_count = sum(
            1 for _ in pruner.DG.get_all_groups(
                ignored_layers=pruner.ignored_layers,
                root_module_types=pruner.root_module_types,
            )
        )
    except Exception:  # noqa: BLE001 - group counting is reporting-only
        total_group_count = 0

    try:
        pruned_group_count = 0
        for group in pruner.step(interactive=True):
            group.prune()
            pruned_group_count += 1
    except Exception as exc:  # noqa: BLE001 - shape/dependency failures must become clean skips
        raise DepGraphUnsupportedError(f'DepGraph preflight failed while executing pruning groups: {exc}') from exc

    parameters_after = count_parameters(model)
    removed = parameters_before - parameters_after
    if removed <= 0:
        raise DepGraphUnsupportedError(
            'DepGraph removed no parameters (all prunable layers are protected or unsupported for this model).'
        )

    try:
        pruned_output = _example_output(model, context.example_batch)
    except DepGraphUnsupportedError:
        raise
    except Exception as exc:  # noqa: BLE001 - broken forward means the pruned model is unusable
        raise DepGraphUnsupportedError(f'DepGraph preflight forward pass failed after pruning: {exc}') from exc
    if tuple(pruned_output.shape) != tuple(dense_output.shape):
        raise DepGraphUnsupportedError(
            f'DepGraph broke the output contract: dense output shape {tuple(dense_output.shape)} '
            f'vs pruned output shape {tuple(pruned_output.shape)}.'
        )
    if not bool(torch.isfinite(pruned_output).all()):
        raise DepGraphUnsupportedError('DepGraph preflight produced non-finite outputs on the example batch.')

    target_budget = int(round(pruning_rate * parameters_before))
    budget = BudgetReport(
        total_prunable_parameters=parameters_before,
        target_parameter_budget=target_budget,
        selected_parameter_budget=removed,
        achieved_parameter_sparsity=removed / parameters_before if parameters_before else math.nan,
        achieved_group_sparsity=pruned_group_count / total_group_count if total_group_count else math.nan,
        budget_error=target_budget - removed,
        budget_error_fraction=(target_budget - removed) / target_budget if target_budget else math.nan,
        selected_group_count=pruned_group_count,
        total_group_count=total_group_count,
    )
    return PruningOutcome(
        model=model,
        method='DepGraph',
        mode='structural',
        structural_pruning_applied=True,
        parameters_before=parameters_before,
        parameters_after=parameters_after,
        budget=budget,
        note='structural_pruning_with_physical_parameter_removal',
        details={
            'library': 'torch_pruning',
            'importance': 'magnitude_l2',
            'global_pruning': bool(context.method_config.get('global_pruning', False)),
            'preflight': 'forward_shape_and_finiteness_validated',
        },
    )


_WORKER_UNSUPPORTED = 'unsupported'
_WORKER_CRASHED = 'crashed'


def _depgraph_worker(input_path: str, output_path: str, error_path: str) -> None:
    """Spawned-subprocess entry point: run `prune_depgraph` on a saved payload.

    Communicates through files so a SIGKILLed worker leaves nothing behind:
    `output_path` holds the pruned outcome on success, `error_path` a tagged
    reason on failure. The worker itself always exits 0 when it got far enough
    to write either file.
    """
    payload = torch.load(input_path, map_location='cpu', weights_only=False)
    torch.manual_seed(int(payload['context_kwargs']['seed']))
    context = PruningContext(**payload['context_kwargs'], example_batch=payload['example_batch'])
    try:
        outcome = prune_depgraph(payload['model'], payload['pruning_rate'], context)
        torch.save({'outcome': outcome}, output_path)
    except DepGraphUnsupportedError as exc:
        Path(error_path).write_text(f'{_WORKER_UNSUPPORTED}\n{exc}', encoding='utf-8')
    except Exception:  # noqa: BLE001 - reported to the parent, which decides how to record it
        Path(error_path).write_text(f'{_WORKER_CRASHED}\n{traceback.format_exc()}', encoding='utf-8')


def prune_depgraph_with_timeout(
    model: nn.Module,
    pruning_rate: float,
    context: PruningContext,
    timeout_seconds: float = DEFAULT_DEPGRAPH_TIMEOUT_SECONDS,
) -> PruningOutcome:
    """Run DepGraph surgery in a killable spawned subprocess.

    torch_pruning's dependency tracing hangs on some models inside loops that
    never return to the interpreter, so neither `signal.alarm` nor a watchdog
    thread can interrupt it; only killing the process works. Surgery is pure
    CPU tensor manipulation (see `DEPGRAPH_DEVICE` in the pipeline), so a
    'spawn' child never touches the parent's CUDA context. The timeout covers
    the whole subprocess including interpreter startup and torch import.

    `timeout_seconds <= 0` disables the subprocess and runs in-process.
    """
    if timeout_seconds <= 0:
        return prune_depgraph(model, pruning_rate, context)

    tmp_dir = Path(tempfile.mkdtemp(prefix='depgraph_'))
    input_path = tmp_dir / 'input.pt'
    output_path = tmp_dir / 'outcome.pt'
    error_path = tmp_dir / 'error.txt'
    try:
        torch.save(
            {
                'model': model,
                'example_batch': context.example_batch,
                'pruning_rate': float(pruning_rate),
                'context_kwargs': {
                    'dataset': context.dataset,
                    'model_display': context.model_display,
                    'model_key': context.model_key,
                    'seed': context.seed,
                    'device': context.device,
                    'method_config': context.method_config,
                },
            },
            input_path,
        )
        spawn = multiprocessing.get_context('spawn')
        worker = spawn.Process(
            target=_depgraph_worker,
            args=(str(input_path), str(output_path), str(error_path)),
            daemon=True,
        )
        worker.start()
        worker.join(timeout_seconds)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
            if worker.is_alive():
                worker.kill()
                worker.join(5)
            raise DepGraphTimeoutError(
                f'DepGraph did not finish within {timeout_seconds:g}s; subprocess killed.'
            )
        if error_path.exists():
            kind, _, message = error_path.read_text(encoding='utf-8').partition('\n')
            if kind == _WORKER_UNSUPPORTED:
                raise DepGraphUnsupportedError(message)
            raise RuntimeError(f'DepGraph subprocess crashed:\n{message}')
        if not output_path.exists():
            # Died without reporting (segfault, OOM kill): the model cannot be
            # structurally pruned by this torch_pruning version -> clean skip.
            raise DepGraphUnsupportedError(
                f'DepGraph subprocess died with exit code {worker.exitcode} before producing a result.'
            )
        return torch.load(output_path, map_location='cpu', weights_only=False)['outcome']
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
