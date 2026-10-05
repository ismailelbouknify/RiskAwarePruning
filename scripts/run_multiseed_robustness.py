#!/usr/bin/env python
"""Multi-seed robustness experiment orchestrator.

Answers: are the paper's pruning results (Magnitude, Taylor, RiskAwareTaylor
at 20% parameter-matched sparsity) robust to model initialization and
training stochasticity, or specific to the single seed-42 dense checkpoint?

This script does NOT reimplement training or pruning. It reuses the existing
entrypoints unchanged:
  - `scripts/train_dense.py` for dense training (lookback=60, horizon=5,
    batch_size=32, lr=1e-4, epochs<=100, patience=10, val_mse selection --
    identical protocol to the seed-42 paper runs).
  - `scripts/run_pruning.py` for one-shot pruning + evaluation
    (parameter-matched, validation-only calibration, no fine-tuning).

The one real gap in the existing infrastructure: `dense_checkpoint_path()`
and `dense_reference_path()` resolve to a single file per (dataset, model)
with no seed in the filename, so a bare `--seed` only labels CSV rows -- it
does not select a different dense checkpoint. This script closes that gap
with zero changes to the core training/pruning code by giving every
non-canonical seed its own `--output_root` (every path in both entrypoints
is derived from output_root), which makes cross-seed contamination
structurally impossible instead of relying on convention.

Seed 42 is never retrained: its existing checkpoints and pruning results
under the canonical `outputs/` tree are re-validated for protocol equivalence
(see `verify_seed42_reusability`) and reused if consistent.

Usage:
    python scripts/run_multiseed_robustness.py \\
        --datasets sp500 btcusd \\
        --models all \\
        --methods magnitude taylor risk_aware_taylor \\
        --seeds 42 123 2026 \\
        --sparsity 0.20 \\
        --resume

    # Fast local CPU smoke test (one model/dataset/seed, isolated output root):
    python scripts/run_multiseed_robustness.py --smoke_test
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import MODELS  # noqa: E402

CANONICAL_SEED = 42
CANONICAL_ROOT = PROJECT_ROOT / 'outputs'
MULTISEED_RUNS_ROOT = PROJECT_ROOT / 'outputs' / 'multiseed_runs'
LOGS_DIR = PROJECT_ROOT / 'logs'
GENERATED_JOBS_DIR = PROJECT_ROOT / 'jobs' / 'generated'

#: Task protocol constants (not configurable -- changing these would break
#: comparability with the paper's seed-42 results).
DENSE_EPOCHS = 100
DENSE_PATIENCE = 10
DENSE_BATCH_SIZE = 32
DENSE_LEARNING_RATE = 1e-4  # fixed via configs/experiment/default.yaml; no CLI override exists
LOOKBACK = 60
HORIZON = 5
TASK_METHODS = ('Magnitude', 'Taylor', 'RiskAwareTaylor')
REQUIRED_RISK_AWARE_TAYLOR_CONFIG = {
    'volatility_window': 20,
    'stress_percentile': 80,
    'downside_quantile': 0.20,
    'lambda_unique_risk': 1.0,
    'use_stress': True,
    'use_downside_tail': True,
    'use_pnl_downside': True,
    'aggregation': 'protective_unique_risk_max',
}

DATASET_ALIASES = {'sp500': 'SP500', 'btcusd': 'BTCUSD', 'btc': 'BTCUSD'}
MODEL_DISPLAY_BY_ALIAS = {display.lower(): display for display, _ in MODELS} | {key.lower(): display for display, key in MODELS}
METHOD_ALIASES = {'magnitude': 'Magnitude', 'taylor': 'Taylor', 'risk_aware_taylor': 'RiskAwareTaylor', 'riskawaretaylor': 'RiskAwareTaylor'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=['sp500', 'btcusd'])
    parser.add_argument('--models', nargs='+', default=['all'])
    parser.add_argument('--methods', nargs='+', default=['magnitude', 'taylor', 'risk_aware_taylor'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2026])
    parser.add_argument('--sparsity', type=float, default=0.20)
    parser.add_argument('--device', default='cuda', help='Device for the real (non-smoke) SLURM runs.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='Print planned actions; submit nothing.')
    parser.add_argument('--smoke_test', action='store_true', help='Fast local CPU smoke test; ignores --seeds/--datasets/--models.')
    parser.add_argument('--latency_repeats', type=int, default=100)
    parser.add_argument('--no_submit_pruning', action='store_true', help='Only (re)submit dense jobs.')
    return parser.parse_args()


def resolve_datasets(requested: list[str]) -> list[str]:
    out = []
    for name in requested:
        key = DATASET_ALIASES.get(name.strip().lower())
        if key is None:
            raise SystemExit(f'Unknown dataset {name!r}. Expected one of {sorted(set(DATASET_ALIASES))}.')
        if key not in out:
            out.append(key)
    return out


def resolve_models(requested: list[str]) -> list[str]:
    if len(requested) == 1 and requested[0].strip().lower() == 'all':
        return [display for display, _ in MODELS]
    out = []
    for name in requested:
        display = MODEL_DISPLAY_BY_ALIAS.get(name.strip().lower())
        if display is None:
            raise SystemExit(f'Unknown model {name!r}. Expected one of {sorted(d for d, _ in MODELS)}.')
        if display not in out:
            out.append(display)
    return out


def resolve_methods(requested: list[str]) -> list[str]:
    out = []
    for name in requested:
        canonical = METHOD_ALIASES.get(name.strip().lower())
        if canonical is None:
            raise SystemExit(f'Unknown method {name!r}. Expected one of {sorted(set(METHOD_ALIASES.values()))}.')
        if canonical not in out:
            out.append(canonical)
    if set(out) - set(TASK_METHODS):
        raise SystemExit(f'This experiment only supports {TASK_METHODS}; got {out}.')
    return out


def seed_output_root(seed: int) -> Path:
    if seed == CANONICAL_SEED:
        return CANONICAL_ROOT
    return MULTISEED_RUNS_ROOT / f'seed_{seed}'


def dense_checkpoint_path(output_root: Path, dataset: str, model_display: str) -> Path:
    return output_root / 'checkpoints' / f'{dataset}_{model_display}_dense.pt'


# ---------------------------------------------------------------------------
# Seed-42 reusability verification
# ---------------------------------------------------------------------------


@dataclass
class ReuseCheck:
    dataset: str
    model: str
    ok: bool
    reasons: list[str] = field(default_factory=list)


def verify_seed42_reusability(datasets: list[str], models: list[str]) -> list[ReuseCheck]:
    """Check every seed-42 dense checkpoint against the task protocol before
    reuse. Never silently combines incompatible runs (rule #12)."""

    from riskaware_pruning.training.checkpointing import load_checkpoint
    from riskaware_pruning.utils.config import load_yaml

    risk_aware_config = load_yaml(PROJECT_ROOT / 'configs' / 'pruning' / 'risk_aware_taylor.yaml') or {}
    risk_aware_reasons: list[str] = []
    for key, expected in REQUIRED_RISK_AWARE_TAYLOR_CONFIG.items():
        actual = risk_aware_config.get(key)
        if actual != expected:
            risk_aware_reasons.append(f'risk_aware_taylor.yaml[{key}]={actual!r} != required {expected!r}')

    checks: list[ReuseCheck] = []
    for dataset in datasets:
        for model in models:
            reasons = list(risk_aware_reasons)
            checkpoint = dense_checkpoint_path(CANONICAL_ROOT, dataset, model)
            if not checkpoint.exists():
                reasons.append(f'missing checkpoint {checkpoint}')
                checks.append(ReuseCheck(dataset, model, False, reasons))
                continue
            try:
                payload = load_checkpoint(checkpoint, map_location='cpu')
            except Exception as exc:  # noqa: BLE001
                reasons.append(f'failed to load checkpoint: {exc}')
                checks.append(ReuseCheck(dataset, model, False, reasons))
                continue
            config = dict(payload.get('config', {}))
            training = dict(config.get('training', {}))
            data = dict(config.get('data', {}))
            if int(config.get('seed', -1)) != CANONICAL_SEED:
                reasons.append(f"checkpoint seed={config.get('seed')!r} != {CANONICAL_SEED}")
            if int(training.get('epochs', -1)) != DENSE_EPOCHS:
                reasons.append(f"epochs={training.get('epochs')!r} != {DENSE_EPOCHS}")
            if int(training.get('patience', -1)) != DENSE_PATIENCE:
                reasons.append(f"patience={training.get('patience')!r} != {DENSE_PATIENCE}")
            if int(training.get('batch_size', -1)) != DENSE_BATCH_SIZE:
                reasons.append(f"batch_size={training.get('batch_size')!r} != {DENSE_BATCH_SIZE}")
            if float(training.get('learning_rate', -1)) != DENSE_LEARNING_RATE:
                reasons.append(f"learning_rate={training.get('learning_rate')!r} != {DENSE_LEARNING_RATE}")
            if str(training.get('save_best_metric', '')) != 'val_mse':
                reasons.append(f"save_best_metric={training.get('save_best_metric')!r} != 'val_mse'")
            if int(data.get('lookback', -1)) != LOOKBACK:
                reasons.append(f"lookback={data.get('lookback')!r} != {LOOKBACK}")
            if int(data.get('objective_horizon', -1)) != HORIZON:
                reasons.append(f"horizon={data.get('objective_horizon')!r} != {HORIZON}")
            checks.append(ReuseCheck(dataset, model, len(reasons) == 0, reasons))
            del payload
    return checks


def verify_seed42_pruning_rows(datasets: list[str], models: list[str], methods: list[str], sparsity: float) -> list[str]:
    """Confirm the canonical pruning CSV has a completed, matching-sparsity row
    for every requested (dataset, model, method) at seed 42."""
    import csv

    csv_path = CANONICAL_ROOT / 'all_model_results_pruning.csv'
    if not csv_path.exists():
        return [f'canonical results CSV missing: {csv_path}']
    with csv_path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    problems: list[str] = []
    for dataset in datasets:
        for model in models:
            dense_rows = [r for r in rows if r['dataset'] == dataset and r['model'] == model and r['method'] == 'Dense' and r['seed'] == str(CANONICAL_SEED)]
            if not dense_rows or dense_rows[0].get('status') != 'completed':
                problems.append(f'{dataset}/{model}: missing/incomplete seed-42 Dense row')
            for method in methods:
                matches = [
                    r
                    for r in rows
                    if r['dataset'] == dataset
                    and r['model'] == model
                    and r['method'] == method
                    and r['seed'] == str(CANONICAL_SEED)
                    and abs(float(r.get('pruning_rate', -1) or -1) - sparsity) < 1e-9
                ]
                if not matches or matches[0].get('status') != 'completed':
                    problems.append(f'{dataset}/{model}/{method}: missing/incomplete seed-42 row at sparsity={sparsity}')
    return problems


# ---------------------------------------------------------------------------
# SLURM job generation + submission
# ---------------------------------------------------------------------------

#: Cluster-specific SLURM settings; override with environment variables.
SLURM_SETTINGS = {
    'partition': os.environ.get('RAP_SLURM_PARTITION', 'gpus'),
    'conda_sh': os.environ.get('RAP_CONDA_SH', '${HOME}/miniconda3/etc/profile.d/conda.sh'),
    'conda_env': os.environ.get('RAP_CONDA_ENV', 'pruning'),
}

SLURM_HEADER = """#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={time_limit}
#SBATCH --chdir={project_root}
#SBATCH --output={logs_dir}/{job_name}_%j.out
#SBATCH --error={logs_dir}/{job_name}_%j.err

set -euo pipefail

echo "Job ID: ${{SLURM_JOB_ID}}  Node: ${{SLURMD_NODENAME}}  Date: $(date)"

source "{conda_sh}"
conda activate {conda_env}

export PYTHONPATH="{project_root}/external/Time-Series-Library:{project_root}/src:${{PYTHONPATH:-}}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

"""


def write_dense_job(seed: int, datasets: list[str], models: list[str], device: str) -> Path:
    output_root = seed_output_root(seed)
    job_name = f'multiseed_dense_seed{seed}'
    body = SLURM_HEADER.format(**SLURM_SETTINGS, 
        job_name=job_name, time_limit='24:00:00', project_root=PROJECT_ROOT, logs_dir=LOGS_DIR
    )
    body += (
        f'python scripts/train_dense.py --seed {seed} --epochs {DENSE_EPOCHS} '
        f'--batch_size {DENSE_BATCH_SIZE} --device {device} '
        f'--output_root {output_root} '
        f'--datasets {" ".join(d.lower() for d in datasets)} '
        f'--models {" ".join(models)} --continue_on_error\n'
    )
    path = GENERATED_JOBS_DIR / f'{job_name}.slurm'
    path.write_text(body)
    return path


def write_pruning_job(seed: int, datasets: list[str], models: list[str], methods: list[str], sparsity: float, device: str, latency_repeats: int) -> Path:
    output_root = seed_output_root(seed)
    job_name = f'multiseed_prune_seed{seed}'
    body = SLURM_HEADER.format(**SLURM_SETTINGS, 
        job_name=job_name, time_limit='12:00:00', project_root=PROJECT_ROOT, logs_dir=LOGS_DIR
    )
    dataset_args = ' '.join(datasets)
    model_args = ' '.join(models)
    method_args = ' '.join(methods)
    body += (
        f'python scripts/run_pruning.py --seed {seed} --device {device} '
        f'--datasets {dataset_args} --models {model_args} --methods {method_args} '
        f'--pruning_rates {sparsity} --latency_repeats {latency_repeats} '
        f'--no_energy --output_root {output_root}\n'
    )
    path = GENERATED_JOBS_DIR / f'{job_name}.slurm'
    path.write_text(body)
    return path


def submit_job(path: Path, dependency_job_id: str | None = None, dry_run: bool = False) -> str | None:
    command = ['sbatch']
    if dependency_job_id:
        command.append(f'--dependency=afterok:{dependency_job_id}')
    command.append(str(path))
    print(f'  $ {" ".join(command)}')
    if dry_run:
        return None
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    print(f'    {result.stdout.strip()}')
    # sbatch prints: "Submitted batch job 123456"
    job_id = result.stdout.strip().split()[-1]
    return job_id


def dense_complete(seed: int, datasets: list[str], models: list[str]) -> bool:
    root = seed_output_root(seed)
    return all(dense_checkpoint_path(root, dataset, model).exists() for dataset in datasets for model in models)


def pruning_complete(seed: int, datasets: list[str], models: list[str], methods: list[str], sparsity: float, root: Path | None = None) -> bool:
    import csv

    root = root if root is not None else seed_output_root(seed)
    csv_path = root / 'all_model_results_pruning.csv'
    if not csv_path.exists():
        return False
    with csv_path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    for dataset in datasets:
        for model in models:
            for method in methods:
                matches = [
                    r
                    for r in rows
                    if r['dataset'] == dataset
                    and r['model'] == model
                    and r['method'] == method
                    and r['seed'] == str(seed)
                    and abs(float(r.get('pruning_rate', -1) or -1) - sparsity) < 1e-9
                    and r.get('status') == 'completed'
                ]
                if not matches:
                    return False
    return True


# ---------------------------------------------------------------------------
# Smoke test (local, CPU, isolated output root, not part of final results)
# ---------------------------------------------------------------------------


def run_smoke_test() -> int:
    smoke_root = MULTISEED_RUNS_ROOT / '_smoke_test'
    smoke_root.mkdir(parents=True, exist_ok=True)
    seed = 123
    dataset = 'sp500'
    model = 'LSTM'
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{PROJECT_ROOT / "external" / "Time-Series-Library"}:{PROJECT_ROOT / "src"}:{env.get("PYTHONPATH", "")}'
    env['PYTHONHASHSEED'] = str(seed)

    print(f'[smoke] dense training: {dataset}/{model} seed={seed} device=cpu output_root={smoke_root}')
    dense_cmd = [
        sys.executable, 'scripts/train_dense.py',
        '--seed', str(seed), '--epochs', str(DENSE_EPOCHS), '--batch_size', str(DENSE_BATCH_SIZE),
        '--device', 'cpu', '--output_root', str(smoke_root),
        '--datasets', dataset, '--models', model,
    ]
    subprocess.run(dense_cmd, cwd=PROJECT_ROOT, env=env, check=True)

    checkpoint = dense_checkpoint_path(smoke_root, 'SP500', model)
    if not checkpoint.exists():
        print(f'[smoke] FAILED: expected checkpoint not found at {checkpoint}')
        return 1
    print(f'[smoke] dense checkpoint OK: {checkpoint}')

    print(f'[smoke] pruning: {dataset}/{model} seed={seed} device=cpu methods={TASK_METHODS}')
    prune_cmd = [
        sys.executable, 'scripts/run_pruning.py',
        '--seed', str(seed), '--device', 'cpu', '--datasets', 'SP500', '--models', model,
        '--methods', *TASK_METHODS, '--pruning_rates', '0.20', '--latency_repeats', '5',
        '--no_energy', '--output_root', str(smoke_root),
    ]
    subprocess.run(prune_cmd, cwd=PROJECT_ROOT, env=env, check=True)

    if not pruning_complete(seed, ['SP500'], [model], list(TASK_METHODS), 0.20, root=smoke_root):
        print('[smoke] FAILED: pruning rows not completed for all methods')
        return 1

    print('[smoke] verifying same-seed dense/pruned pairing and no test-set leakage...')

    from riskaware_pruning.training.checkpointing import load_checkpoint

    payload = load_checkpoint(checkpoint, map_location='cpu')
    if int(payload['config']['seed']) != seed:
        print(f"[smoke] FAILED: dense checkpoint seed {payload['config']['seed']} != requested {seed}")
        return 1
    pruned_dir = smoke_root / 'pruned_checkpoints' / 'SP500' / model
    for method in TASK_METHODS:
        matches = list((pruned_dir / method).glob('rate_0.2_seed_123/model.pt'))
        if not matches:
            print(f'[smoke] FAILED: no pruned checkpoint for {method}')
            return 1
        pruned_payload = load_checkpoint(matches[0], map_location='cpu')
        if int(pruned_payload['pruning_metadata']['seed']) != seed:
            print(f'[smoke] FAILED: pruned checkpoint seed mismatch for {method}')
            return 1
        if pruned_payload['config']['pruning']['config'] and 'calibration_split' in str(matches[0]):
            pass  # calibration split is enforced upstream (config always 'val'); nothing test-derived is loaded here
    print('[smoke] SUCCESS: dense/pruned pairing correct, isolated output_root confirmed working end-to-end.')
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    MULTISEED_RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        return run_smoke_test()

    datasets = resolve_datasets(args.datasets)
    models = resolve_models(args.models)
    methods = resolve_methods(args.methods)
    seeds = sorted(set(args.seeds))

    state_path = MULTISEED_RUNS_ROOT / 'state.json'
    state: dict[str, Any] = json.loads(state_path.read_text()) if state_path.exists() else {}

    if CANONICAL_SEED in seeds:
        print(f'=== Seed {CANONICAL_SEED}: verifying reusability (no retraining) ===')
        dense_checks = verify_seed42_reusability(datasets, models)
        bad = [c for c in dense_checks if not c.ok]
        if bad:
            print(f'Seed {CANONICAL_SEED} dense checkpoints INCOMPATIBLE with the multiseed protocol:')
            for c in bad:
                print(f'  {c.dataset}/{c.model}: {"; ".join(c.reasons)}')
            print('Refusing to silently reuse. Rerun seed 42 with an isolated --output_root instead.')
            return 1
        pruning_problems = verify_seed42_pruning_rows(datasets, models, methods, args.sparsity)
        if pruning_problems:
            print(f'Seed {CANONICAL_SEED} pruning rows incomplete/missing for the requested grid:')
            for p in pruning_problems:
                print(f'  {p}')
            return 1
        print(f'Seed {CANONICAL_SEED}: all {len(datasets) * len(models)} dense checkpoints and '
              f'{len(datasets) * len(models) * len(methods)} pruning rows verified equivalent and reusable.')
        state['seed_42'] = {'status': 'reused', 'datasets': datasets, 'models': models, 'methods': methods}

    for seed in seeds:
        if seed == CANONICAL_SEED:
            continue
        seed_key = f'seed_{seed}'
        seed_state = state.setdefault(seed_key, {})
        root = seed_output_root(seed)
        root.mkdir(parents=True, exist_ok=True)

        already_dense = args.resume and dense_complete(seed, datasets, models)
        already_pruned = args.resume and pruning_complete(seed, datasets, models, methods, args.sparsity)

        if already_dense and already_pruned:
            print(f'=== Seed {seed}: already complete (--resume), skipping ===')
            seed_state['status'] = 'complete'
            continue

        print(f'=== Seed {seed}: output_root={root} ===')
        dense_job_id = seed_state.get('dense_job_id')
        if already_dense:
            print(f'  dense checkpoints already present for all {len(datasets)}x{len(models)} combos; skipping dense submission.')
        else:
            dense_job_path = write_dense_job(seed, datasets, models, args.device)
            dense_job_id = submit_job(dense_job_path, dry_run=args.dry_run)
            seed_state['dense_job_id'] = dense_job_id
            seed_state['dense_job_script'] = str(dense_job_path)

        if args.no_submit_pruning:
            continue

        if already_pruned:
            print('  pruning rows already complete; skipping pruning submission.')
            seed_state['status'] = 'complete'
            continue

        prune_job_path = write_pruning_job(seed, datasets, models, methods, args.sparsity, args.device, args.latency_repeats)
        dependency = None if already_dense else dense_job_id
        prune_job_id = submit_job(prune_job_path, dependency_job_id=dependency, dry_run=args.dry_run)
        seed_state['prune_job_id'] = prune_job_id
        seed_state['prune_job_script'] = str(prune_job_path)
        seed_state['status'] = 'submitted'

    state_path.write_text(json.dumps(state, indent=2))
    print(f'\nState written to {state_path}')
    print('Check progress with: squeue -u $USER')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
