#!/usr/bin/env python
"""WeightedRiskTaylor baseline + lambda-sensitivity experiment.

Question: does RiskAwareTaylor's unique-risk protective aggregation
`max(S_pred, lambda * rank0([S_risk - S_pred]_+))` beat the simpler weighted
sum `S_pred + lambda * S_risk` built from the *same* rank-normalized signals?

Experiment A (broad baseline): 2 datasets x 7 models x seeds {42, 123, 2026},
Taylor / WeightedRiskTaylor / RiskAwareTaylor at lambda = 1 and PredictiveOnly
(RiskAwareTaylor at lambda = 0), 20% sparsity.
Experiment B (sensitivity): TimeMixer / Informer / LSTM, same datasets and
seeds, WeightedRiskTaylor and RiskAwareTaylor at lambda in {0, .25, .5, 1, 2, 4}.

Nothing is retrained. Every run loads the EXISTING dense checkpoint for its
(dataset, model, seed) -- seed 42 from `outputs/checkpoints/`, other seeds from
`outputs/multiseed_runs/seed_<seed>/checkpoints/` -- re-checks full-precision
dense consistency against that tree's stored device reference (never creating
or overwriting one), prunes once with the registered method, and evaluates the
pruned model on the test split with the pipeline's `evaluate_checkpoint`.
Taylor and RiskAwareTaylor(lambda=1) are re-run only to verify that the
existing paper results reproduce before they are reused.

Resume-safe (archived-protocol runs are recomputed): each run writes `result.json` atomically under
`outputs/weighted_risk_sensitivity/runs/{dataset}/{model}/seed_{seed}/{run}/`
and completed runs are skipped. Paper results are never touched.

Example (one SLURM job per seed/dataset):
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/run_weighted_risk_sensitivity.py \\
        --device cuda --seeds 123 --datasets SP500

Smoke test (lambda = 0 sanity check on one model):
    ... --smoke --datasets SP500 --models TimeMixer --seeds 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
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

from riskaware_pruning.study import EXPERIMENT_PROTOCOL, is_current_protocol  # noqa: E402
from train_all_models import DATASETS, MODELS  # noqa: E402

OUT_ROOT = PROJECT_ROOT / 'outputs' / 'weighted_risk_sensitivity'
RUNS_ROOT = OUT_ROOT / 'runs'
PRUNING_RATE = 0.2
EVAL_SPLIT = 'test'
SEEDS = (42, 123, 2026)
BROAD_MODELS = tuple(display for display, _ in MODELS)
SENSITIVITY_MODELS = ('TimeMixer', 'Informer', 'LSTM')
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_LAMBDA = 1.0
FORMULATIONS = ('WeightedRiskTaylor', 'RiskAwareTaylor')
#: Config key holding each formulation's lambda.
LAMBDA_KEY = {'WeightedRiskTaylor': 'lambda_risk', 'RiskAwareTaylor': 'lambda_unique_risk'}
#: Reproduction-only runs: their checkpoints already exist in the paper tree.
REPRODUCTION_RUNS = {('Taylor', None), ('RiskAwareTaylor', DEFAULT_LAMBDA)}


def seed_root(seed: int) -> Path:
    """Output tree holding the existing dense checkpoint for a training seed."""
    return PROJECT_ROOT / 'outputs' if seed == 42 else PROJECT_ROOT / 'outputs' / 'multiseed_runs' / f'seed_{seed}'


def run_name(method: str, lam: float | None) -> str:
    return method if lam is None else f'{method}_lambda_{lam:g}'


def planned_runs(model: str, lambdas: tuple[float, ...], experiments: set[str], smoke: bool) -> list[tuple[str, float | None]]:
    """(method, lambda) runs for one (dataset, model, seed), in execution order."""
    if smoke:
        return [('Taylor', None), ('WeightedRiskTaylor', 0.0), ('RiskAwareTaylor', 0.0)]
    runs: list[tuple[str, float | None]] = []
    if 'A' in experiments:
        runs += [('Taylor', None), ('WeightedRiskTaylor', DEFAULT_LAMBDA), ('RiskAwareTaylor', DEFAULT_LAMBDA)]
        runs.append(('RiskAwareTaylor', 0.0))  # PredictiveOnly, for the architecture-wide comparison
    if 'B' in experiments and model in SENSITIVITY_MODELS:
        if 'A' not in experiments:
            runs.append(('Taylor', None))
        for lam in lambdas:
            for method in FORMULATIONS:
                if (method, lam) not in runs:
                    runs.append((method, lam))
    return runs


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default), encoding='utf-8')
    os.replace(tmp, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def masked_group_keys(model: Any) -> list[list[Any]]:
    """Groups whose parameters are all exactly zero (method-agnostic selection readout)."""
    from riskaware_pruning.pruning.groups import discover_prunable_groups, group_parameter_tensor

    return sorted(
        [group.module_name, group.group_index]
        for group in discover_prunable_groups(model, min_groups_per_module=2)
        if bool((group_parameter_tensor(model, group) == 0).all())
    )


class TripleRunner:
    """All runs for one (dataset, model, seed), sharing one dense context."""

    def __init__(self, dataset: str, model_display: str, model_key: str, seed: int, args: argparse.Namespace) -> None:
        import torch

        from riskaware_pruning.pruning.pipeline import PipelineOptions

        self.dataset = dataset
        self.model_display = model_display
        self.model_key = model_key
        self.seed = seed
        self.args = args
        self.options = PipelineOptions(
            output_root=seed_root(seed),
            device=torch.device(args.device),
            seed=seed,
            batch_size=args.batch_size,
            config_dir=PROJECT_ROOT / 'configs' / 'pruning',
        )
        self.dir = Path(args.runs_root) / dataset / model_display / f'seed_{seed}'
        self._calibration_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.dense_context = None

    # -- dense ---------------------------------------------------------------
    def prepare_dense(self) -> bool:
        from riskaware_pruning.pruning.dense_reference import dense_reference_path
        from riskaware_pruning.pruning.pipeline import prepare_dense_context

        reference = dense_reference_path(self.options.output_root, self.dataset, self.model_display, self.options.device)
        record: dict[str, Any] = {
            'dataset': self.dataset,
            'model': self.model_display,
            'seed': self.seed,
            'device': self.options.device.type,
            'dense_reference_path': str(reference),
        }
        if not reference.exists():
            # Never create references inside the paper/multiseed trees.
            record.update({'status': 'failed', 'reason': f'dense_reference_missing: {reference}'})
            _write_json_atomic(self.dir / 'dense.json', record)
            print(f'[{self._tag()}] dense reference missing -> skipping triple: {reference}')
            return False
        context = prepare_dense_context(self.dataset, self.model_display, self.model_key, self.options)
        self.dense_context = context
        evaluation = context.evaluation or {}
        record.update(
            {
                'status': context.status,
                'reason': context.reason,
                'dense_checkpoint_path': str(context.checkpoint_path),
                'dense_checkpoint_mtime': context.checkpoint_path.stat().st_mtime if context.checkpoint_path.exists() else None,
                'mse': evaluation.get('mse'),
                'mae': evaluation.get('mae'),
                'directional_accuracy': evaluation.get('directional_accuracy'),
                'sortino_ratio': evaluation.get('strategy_sortino_ratio'),
                'max_drawdown': evaluation.get('strategy_max_drawdown'),
                'num_test_examples': evaluation.get('num_test_examples'),
                'payload_summary': context.payload_summary,
            }
        )
        _write_json_atomic(self.dir / 'dense.json', record)
        print(f'[{self._tag()}] dense consistency: {context.status}{" - " + str(context.reason) if context.reason else ""}')
        return context.consistent

    def _tag(self) -> str:
        return f'{self.dataset}/{self.model_display}/seed{self.seed}'

    def _calibration(self, dense_payload: dict[str, Any], method_config: dict[str, Any]) -> list[dict[str, Any]]:
        from riskaware_pruning.pruning.pipeline import _calibration_batches

        key = (str(method_config.get('calibration_split', 'val')), int(method_config.get('calibration_batches', 32)))
        if key not in self._calibration_cache:
            self._calibration_cache[key] = _calibration_batches(dense_payload, self.options, method_config)
        return self._calibration_cache[key]

    def _method_config(self, method: str, lam: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        from riskaware_pruning.pruning.registry import load_method_config

        overrides = {} if lam is None else {LAMBDA_KEY[method]: float(lam)}
        return {**load_method_config(method, self.options.config_dir), **overrides}, overrides

    # -- one pruning run ------------------------------------------------------
    def run(self, method: str, lam: float | None) -> dict[str, Any]:
        import torch

        from riskaware_pruning.evaluation.evaluate import evaluate_checkpoint
        from riskaware_pruning.pruning.methods import PruningContext
        from riskaware_pruning.pruning.pipeline import _load_model_for_pruning, _save_pruned_checkpoint
        from riskaware_pruning.pruning.registry import get_pruning_method
        from riskaware_pruning.utils.io import write_json
        from riskaware_pruning.utils.seed import configure_deterministic_evaluation

        name = run_name(method, lam)
        out_dir = self.dir / name
        result_path = out_dir / 'result.json'
        previous = _read_json(result_path)
        if previous and previous.get('status') == 'completed' and not self.args.force and is_current_protocol(previous, self.options.pruning_device.type):
            print(f'[{self._tag()}] {name}: already completed -> skip (resume)')
            return previous

        context = self.dense_context
        record: dict[str, Any] = {
            'dataset': self.dataset,
            'model': self.model_display,
            'seed': self.seed,
            'method': method,
            'lambda': lam,
            'pruning_rate': PRUNING_RATE,
            'device': self.options.device.type,
            'experiment_protocol': EXPERIMENT_PROTOCOL,
            'pruning_device': self.options.pruning_device.type,
            'eval_split': EVAL_SPLIT,
            'dense_checkpoint_path': str(context.checkpoint_path),
            'dense_consistency': context.status,
            'reproduction_only': (method, lam) in REPRODUCTION_RUNS,
        }
        started = time.time()
        try:
            configure_deterministic_evaluation()
            torch.manual_seed(self.seed)
            model, dense_payload = _load_model_for_pruning(context, self.options)
            method_config, overrides = self._method_config(method, lam)
            pruning_context = PruningContext(
                dataset=self.dataset,
                model_display=self.model_display,
                model_key=self.model_key,
                seed=self.seed,
                device=self.options.pruning_device,
                method_config=method_config,
                calibration_batches=self._calibration(dense_payload, method_config),
            )
            outcome = get_pruning_method(method)(model, PRUNING_RATE, pruning_context)
            outcome.details['method_config_overrides'] = overrides
            outcome.details['experiment'] = 'weighted_risk_sensitivity'
            selected = masked_group_keys(outcome.model)

            pruned_checkpoint = _save_pruned_checkpoint(out_dir, outcome, dense_payload, context, PRUNING_RATE, self.options)
            evaluation = evaluate_checkpoint(
                pruned_checkpoint,
                split=EVAL_SPLIT,
                model_name=self.model_key,
                device=self.options.device,
                batch_size=self.options.batch_size,
            )
            write_json(out_dir / 'metrics_pruned.json', evaluation)
            _write_json_atomic(out_dir / 'selection.json', {'selected_groups': selected})
            if (method, lam) in REPRODUCTION_RUNS and not self.args.keep_reproduction_checkpoints:
                pruned_checkpoint.unlink()  # identical checkpoint already exists in the paper tree
        except Exception as exc:  # noqa: BLE001 - one failed run must not stop the others
            traceback.print_exc()
            record.update({'status': 'failed', 'failure_reason': f'{type(exc).__name__}: {exc}'})
            _write_json_atomic(result_path, record)
            return record

        record.update(
            {
                'status': 'completed',
                'calibration_split': str(method_config.get('calibration_split', 'val')),
                'calibration_batches_config': int(method_config.get('calibration_batches', 32)),
                'calibration_batches_used': len(pruning_context.calibration_batches),
                'method_config_overrides': overrides,
                'mse': evaluation.get('mse'),
                'mae': evaluation.get('mae'),
                'directional_accuracy': evaluation.get('directional_accuracy'),
                'sortino_ratio': evaluation.get('strategy_sortino_ratio'),
                'max_drawdown': evaluation.get('strategy_max_drawdown'),
                'num_test_examples': evaluation.get('num_test_examples'),
                **outcome.budget.as_dict(),
                'selected_group_count_masked': len(selected),
                'reporting': outcome.details.get('reporting') or {},
                'seconds': round(time.time() - started, 2),
            }
        )
        _write_json_atomic(result_path, record)
        print(
            f'[{self._tag()}] {name}: mse={record["mse"]:.6g} mae={record["mae"]:.6g} '
            f'da={record["directional_accuracy"]:.4f} sortino={record["sortino_ratio"]:.4f} '
            f'mdd={record["max_drawdown"]:.4f} sparsity={record["achieved_parameter_sparsity"]:.4f} '
            f'({record["seconds"]:.0f}s)'
        )
        return record

    # -- score-level diagnostics ---------------------------------------------
    def diagnostics(self, lambdas: tuple[float, ...]) -> None:
        """Selections/rankings of every formulation from ONE set of component
        scores, plus a decomposition of baseline Taylor vs S_pred (transform
        and calibration-batch count). Score-only: no evaluation."""
        from riskaware_pruning.pruning.groups import select_groups_parameter_matched
        from riskaware_pruning.pruning.methods import PruningContext, _discover, taylor_group_scores
        from riskaware_pruning.pruning.pipeline import _load_model_for_pruning
        from riskaware_pruning.pruning.risk_aware_taylor_v2 import _jaccard, _spearman
        from riskaware_pruning.pruning.risk_aware_taylor_v3 import _difference_unique_risk, _zero_floor_rank_normalize
        from riskaware_pruning.pruning.weighted_risk_taylor import DEFAULTS as WEIGHTED_DEFAULTS
        from riskaware_pruning.pruning.weighted_risk_taylor import risk_aware_component_ranks, weighted_risk_scores
        from riskaware_pruning.utils.seed import configure_deterministic_evaluation

        path = self.dir / 'diagnostics.json'
        previous = _read_json(path)
        if previous and previous.get('status') == 'completed' and sorted(previous.get('lambdas', [])) == sorted(lambdas) and not self.args.force and is_current_protocol(previous, self.options.pruning_device.type):
            print(f'[{self._tag()}] diagnostics: already completed -> skip (resume)')
            return
        import torch

        configure_deterministic_evaluation()
        torch.manual_seed(self.seed)
        model, dense_payload = _load_model_for_pruning(self.dense_context, self.options)
        ra_config, _ = self._method_config('RiskAwareTaylor', None)
        taylor_config, _ = self._method_config('Taylor', None)

        def ctx(config: dict[str, Any]) -> PruningContext:
            return PruningContext(
                dataset=self.dataset, model_display=self.model_display, model_key=self.model_key, seed=self.seed,
                device=self.options.pruning_device, method_config=config, calibration_batches=self._calibration(dense_payload, config),
            )

        ra_ctx, taylor_ctx = ctx(ra_config), ctx(taylor_config)
        groups = _discover(model, ra_ctx)
        assert groups == _discover(model, taylor_ctx), 'Taylor and RiskAwareTaylor configs must share groups'
        dense_zero_groups = masked_group_keys(model)
        comp = risk_aware_component_ranks(
            model, groups, ra_ctx, {**WEIGHTED_DEFAULTS, **{k: v for k, v in ra_config.items() if v is not None}}
        )
        pred_rank, risk_raw = comp['pred_rank'], comp['risk_raw']
        unique_norm = _zero_floor_rank_normalize(_difference_unique_risk(pred_rank, risk_raw))
        # Baseline Taylor exactly as prune_taylor scores it (squared, taylor.yaml batches),
        # plus the two one-factor decompositions for the lambda=0 check.
        taylor_scores = taylor_group_scores(model, groups, taylor_ctx, transform='square')
        taylor_abs_taylor_batches = taylor_group_scores(model, groups, taylor_ctx, transform='abs')
        taylor_square_ra_batches = taylor_group_scores(model, groups, ra_ctx, transform='square')

        def select(scores: dict) -> set:
            chosen, _ = select_groups_parameter_matched(groups, scores, PRUNING_RATE, keep_one_group_per_module=True)
            return {(g.module_name, g.group_index) for g in chosen}

        taylor_sel = select(taylor_scores)
        pred_sel = select(pred_rank)
        record: dict[str, Any] = {
            'dataset': self.dataset, 'model': self.model_display, 'seed': self.seed, 'status': 'completed',
            'experiment_protocol': EXPERIMENT_PROTOCOL, 'pruning_device': self.options.pruning_device.type,
            'lambdas': list(lambdas), 'total_groups': len(groups), 'dense_all_zero_groups': len(dense_zero_groups),
            'taylor_calibration_batches': len(taylor_ctx.calibration_batches),
            'riskaware_calibration_batches': len(ra_ctx.calibration_batches),
            'pred_risk_spearman': _spearman(pred_rank, risk_raw),
            'pred_unique_risk_spearman': _spearman(pred_rank, unique_norm),
            'taylor_vs_pred_jaccard': _jaccard(taylor_sel, pred_sel),
            'taylor_vs_pred_spearman': _spearman(taylor_scores, pred_rank),
            'taylor_vs_taylor_abs_same_batches_jaccard': _jaccard(taylor_sel, select(taylor_abs_taylor_batches)),
            'taylor_vs_taylor_square_ra_batches_jaccard': _jaccard(taylor_sel, select(taylor_square_ra_batches)),
            'pred_rank_ties': len(pred_rank) - len(set(pred_rank.values())),
            'taylor_score_ties': len(taylor_scores) - len(set(taylor_scores.values())),
            'taylor_selected': sorted(map(list, taylor_sel)),
            'per_lambda': [],
        }
        for lam in lambdas:
            weighted = weighted_risk_scores(pred_rank, risk_raw, lam)
            riskaware = {key: max(pred_rank[key], lam * unique_norm[key]) for key in pred_rank}
            w_sel, r_sel = select(weighted), select(riskaware)
            record['per_lambda'].append(
                {
                    'lambda': lam,
                    'taylor_vs_weighted_jaccard': _jaccard(taylor_sel, w_sel),
                    'taylor_vs_riskaware_jaccard': _jaccard(taylor_sel, r_sel),
                    'weighted_vs_riskaware_jaccard': _jaccard(w_sel, r_sel),
                    'pred_vs_weighted_jaccard': _jaccard(pred_sel, w_sel),
                    'pred_vs_riskaware_jaccard': _jaccard(pred_sel, r_sel),
                    'taylor_vs_weighted_spearman': _spearman(taylor_scores, weighted),
                    'taylor_vs_riskaware_spearman': _spearman(taylor_scores, riskaware),
                    'weighted_vs_riskaware_spearman': _spearman(weighted, riskaware),
                    'weighted_final_score_ties': len(weighted) - len(set(weighted.values())),
                    'riskaware_final_score_ties': len(riskaware) - len(set(riskaware.values())),
                    'weighted_selected': sorted(map(list, w_sel)),
                    'riskaware_selected': sorted(map(list, r_sel)),
                }
            )
        _write_json_atomic(path, record)
        print(
            f'[{self._tag()}] diagnostics: pred_risk_spearman={record["pred_risk_spearman"]:.4f} '
            f'taylor_vs_pred_jaccard={record["taylor_vs_pred_jaccard"]:.4f} '
            f'(abs-only {record["taylor_vs_taylor_abs_same_batches_jaccard"]:.4f}, '
            f'batches-only {record["taylor_vs_taylor_square_ra_batches_jaccard"]:.4f})'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda', help='Pruning and evaluation device: cuda (study protocol) or cpu.')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--datasets', nargs='+', default=[d for d, _ in DATASETS])
    parser.add_argument('--models', nargs='+', default=list(BROAD_MODELS))
    parser.add_argument('--experiments', nargs='+', default=['A', 'B'], choices=['A', 'B'])
    parser.add_argument('--lambdas', nargs='+', type=float, default=list(LAMBDAS))
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--runs_root', default=str(RUNS_ROOT), help='Per-run result tree (default: the experiment tree).')
    parser.add_argument('--smoke', action='store_true', help='Only Taylor, WeightedRiskTaylor(0), RiskAwareTaylor(0).')
    parser.add_argument('--no_diagnostics', action='store_true')
    parser.add_argument('--force', action='store_true', help='Recompute completed runs (default: resume).')
    parser.add_argument('--keep_reproduction_checkpoints', action='store_true')
    return parser.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(line_buffering=True)
    args = parse_args()

    import torch

    from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device

    device = resolve_device(args.device)
    if device.type == 'cuda':
        require_cuda_determinism_env(device)
        if not torch.cuda.is_available():
            raise SystemExit('CUDA requested but unavailable.')
    args.device = device.type

    model_keys = dict(MODELS)
    datasets = [d for d, _ in DATASETS if d.lower() in {x.lower() for x in args.datasets}]
    models = [m for m in BROAD_MODELS if m.lower() in {x.lower() for x in args.models}]
    lambdas = tuple(sorted(set(args.lambdas)))
    experiments = set(args.experiments)
    print(
        f'WeightedRisk sensitivity: device={device.type} seeds={args.seeds} datasets={datasets} models={models} '
        f'experiments={sorted(experiments)} lambdas={lambdas} smoke={args.smoke}'
    )
    failures = 0
    for seed in args.seeds:
        for dataset in datasets:
            for model in models:
                runs = planned_runs(model, lambdas, experiments, args.smoke)
                if not runs:
                    continue
                print(f'\n=== {dataset}/{model}/seed{seed}: {len(runs)} run(s) ===')
                triple = TripleRunner(dataset, model, model_keys[model], seed, args)
                if not triple.prepare_dense():
                    failures += len(runs)
                    continue
                if not args.no_diagnostics:
                    diag_lambdas = (0.0,) if args.smoke else (lambdas if model in SENSITIVITY_MODELS and 'B' in experiments else (DEFAULT_LAMBDA,))
                    try:
                        triple.diagnostics(diag_lambdas)
                    except Exception:  # noqa: BLE001 - diagnostics are optional
                        traceback.print_exc()
                for method, lam in runs:
                    record = triple.run(method, lam)
                    failures += record.get('status') != 'completed'
    print(f'\nFinished with {failures} failed/skipped run(s).')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
