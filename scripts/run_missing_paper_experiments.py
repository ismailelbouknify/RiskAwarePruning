#!/usr/bin/env python
"""Launcher for the paper experiments missing from the current results.

This script does not implement any new pruning logic. It wraps the existing
`run_pruning_from_checkpoints.py` pipeline (dense-checkpoint loading, dense-
consistency checks, the shared parameter-matched masking budget, calibration
on the validation split only, and the crash-safe upserting result store) and
submits it to SLURM (`--mode slurm`, default) or runs it inline
(`--mode local`, e.g. for a `--dry_run` smoke check on a CPU-only node).

Experiments:
  component_ablation  SP500, all 7 models, the 3 missing RiskAwareTaylor
                       single-risk-component variants (RiskAwareTaylor-
                       StressOnly / -DownsideOnly / -PnLOnly). The Full
                       variant is the existing `RiskAwareTaylor` main-table
                       row and is reused, not rerun.
  btc_main             BTCUSD, all 7 models, the 5 main methods (Random,
                       Magnitude, LAMP, Taylor, RiskAwareTaylor). First run
                       per model bootstraps that model's device-specific
                       dense-consistency reference (no existing reference is
                       overwritten; SP500 is untouched).
  timemixer_energy_topup  SP500 TimeMixer only, the 5 main methods, energy
                       measurement on. Fills the one known energy/CO2 gap in
                       `outputs/all_model_results_pruning.csv` (the main run
                       used --no_energy and a later top-up pass covered every
                       model except TimeMixer).
  efficiency           Generic version of the above: scans the main CSV for
                       any completed non-Dense row with missing energy_kwh
                       and reruns only those (dataset, model, method) cells
                       with energy measurement on.
  sensitivity          Verification only, no SLURM job: rebuilds an inventory
                       of `outputs/sensitivity/*.csv` against the *current*
                       RiskAwareTaylor defaults and reports what is already
                       complete. Never reruns a completed sweep.
  all                  sensitivity, then efficiency, then component_ablation,
                       then btc_main (ablation waits on the efficiency top-up
                       finishing because both can touch SP500/TimeMixer rows
                       concurrently otherwise; BTC is a different dataset and
                       runs independently).

Every submitted job (and every skipped-because-already-complete decision) is
appended to `outputs/logs/missing_paper_experiments.jsonl` with a timestamp,
git commit (if any), the resolved configuration, dataset/model/method list,
seed, device, checkpoint root, and output CSV path.

Examples:
    python scripts/run_missing_paper_experiments.py --experiment component_ablation
    python scripts/run_missing_paper_experiments.py --experiment btc_main --device cuda
    python scripts/run_missing_paper_experiments.py --experiment sensitivity
    python scripts/run_missing_paper_experiments.py --experiment all --dry_run
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from riskaware_pruning.study import is_current_protocol  # noqa: E402

MAIN_CSV = PROJECT_ROOT / 'outputs' / 'all_model_results_pruning.csv'
LOG_PATH = PROJECT_ROOT / 'outputs' / 'logs' / 'missing_paper_experiments.jsonl'
JOBS_DIR = PROJECT_ROOT / 'jobs' / 'generated'
LOGS_DIR = PROJECT_ROOT / 'logs'

ALL_MODELS = ['TimeMixer', 'TimesNet', 'Informer', 'MultiPatchFormer', 'TFT', 'StockMixer', 'LSTM']
MAIN_METHODS = ['Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor']
ABLATION_VARIANTS = ['RiskAwareTaylor-StressOnly', 'RiskAwareTaylor-DownsideOnly', 'RiskAwareTaylor-PnLOnly']
DEFAULT_RATE = 0.2
DEFAULT_SEED = 42


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        commit = result.stdout.strip()
        return commit if result.returncode == 0 and commit else 'no_commits_in_repo'
    except Exception:
        return 'git_unavailable'


def _log(record: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {'timestamp': datetime.now(timezone.utc).isoformat(), 'git_commit': _git_commit(), **record}
    with LOG_PATH.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, default=str) + '\n')
    print(f'[launcher] logged: {json.dumps(payload, default=str)}')


def _read_main_csv() -> list[dict[str, str]]:
    if not MAIN_CSV.exists():
        return []
    with MAIN_CSV.open('r', encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def _is_complete(rows: list[dict[str, str]], dataset: str, model: str, method: str, rate: float, seed: int) -> bool:
    rate_str = f'{rate:g}'
    seed_str = str(seed)
    for row in rows:
        if (
            row.get('dataset') == dataset
            and row.get('model') == model
            and row.get('method') == method
            and row.get('pruning_rate', '').strip() in (rate_str, str(rate))
            and row.get('seed', '').strip() == seed_str
            and row.get('status') == 'completed'
            and is_current_protocol(row)
        ):
            return True
    return False


def _missing_by_method(
    rows: list[dict[str, str]], dataset: str, models: list[str], methods: list[str], rate: float, seed: int
) -> dict[str, list[str]]:
    """method -> models still needing a completed row, for --resume filtering."""
    missing: dict[str, list[str]] = {}
    for method in methods:
        needed = [model for model in models if not _is_complete(rows, dataset, model, method, rate, seed)]
        if needed:
            missing[method] = needed
    return missing


def _missing_energy(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[str]]:
    """(dataset, method) -> models with a completed row but no energy_kwh."""
    missing: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        if row.get('status') != 'completed' or row.get('method') == 'Dense':
            continue
        energy = (row.get('energy_kwh') or '').strip()
        if energy in ('', 'NaN', 'nan'):
            key = (row.get('dataset', ''), row.get('method', ''))
            missing.setdefault(key, []).append(row.get('model', ''))
    return missing


SLURM_TEMPLATE = """#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time={walltime}
#SBATCH --chdir={project_root}
#SBATCH --output={logs_dir}/{job_name}_%j.out
#SBATCH --error={logs_dir}/{job_name}_%j.err
{dependency_line}
set -euo pipefail

echo "Job ID: ${{SLURM_JOB_ID}}  Node: ${{SLURMD_NODENAME}}  Date: $(date)"

source "${{HOME}}/miniconda3/etc/profile.d/conda.sh"
conda activate pruning

export PYTHONPATH="{project_root}/external/Time-Series-Library:{project_root}:${{PYTHONPATH:-}}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

{command}
"""


def _build_command(
    dataset: str,
    models: list[str],
    methods: list[str],
    rate: float,
    seed: int,
    device: str,
    measure_energy: bool,
    latency_repeats: int,
) -> list[str]:
    cmd = [
        'python', 'run_pruning_from_checkpoints.py',
        '--seed', str(seed),
        '--device', device,
        '--datasets', dataset,
        '--models', *models,
        '--methods', *methods,
        '--pruning_rates', str(rate),
        '--latency_repeats', str(latency_repeats),
    ]
    if not measure_energy:
        cmd.append('--no_energy')
    return cmd


def _submit_slurm(
    job_name: str,
    command: list[str],
    walltime: str,
    dependency_job_id: str | None,
    dry_run: bool,
) -> str | None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    dependency_line = f'#SBATCH --dependency=afterany:{dependency_job_id}' if dependency_job_id else ''
    script = SLURM_TEMPLATE.format(
        job_name=job_name,
        walltime=walltime,
        project_root=PROJECT_ROOT,
        logs_dir=LOGS_DIR,
        dependency_line=dependency_line,
        command=' '.join(command),
    )
    script_path = JOBS_DIR / f'{job_name}.slurm'
    script_path.write_text(script, encoding='utf-8')
    print(f'[launcher] wrote {script_path}')
    if dry_run:
        print(f'[launcher] DRY RUN: would sbatch {script_path}')
        return None
    result = subprocess.run(['sbatch', str(script_path)], capture_output=True, text=True, cwd=PROJECT_ROOT)
    print(result.stdout.strip() or result.stderr.strip())
    if result.returncode != 0:
        raise RuntimeError(f'sbatch failed for {script_path}: {result.stderr}')
    # "Submitted batch job 12345"
    job_id = result.stdout.strip().split()[-1]
    return job_id


def _run_local(command: list[str], device: str) -> None:
    import os

    env = os.environ.copy()
    env['PYTHONPATH'] = f"{PROJECT_ROOT / 'external' / 'Time-Series-Library'}:{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    env['PYTHONHASHSEED'] = '0'
    if device == 'cuda':
        env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    print(f'[launcher] running locally: {" ".join(command)}')
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def _launch(
    experiment: str,
    dataset: str,
    method: str,
    models: list[str],
    rate: float,
    seed: int,
    device: str,
    measure_energy: bool,
    latency_repeats: int,
    mode: str,
    dry_run: bool,
    dependency_job_id: str | None,
) -> str | None:
    command = _build_command(dataset, models, [method], rate, seed, device, measure_energy, latency_repeats)
    job_name = f'{experiment}_{dataset}_{method}'.replace('/', '_')
    job_id = None
    if mode == 'slurm':
        job_id = _submit_slurm(job_name, command, walltime='16:00:00', dependency_job_id=dependency_job_id, dry_run=dry_run)
    else:
        if not dry_run:
            _run_local(command, device)
    _log(
        {
            'experiment': experiment,
            'dataset': dataset,
            'method': method,
            'models': models,
            'pruning_rate': rate,
            'seed': seed,
            'device': device,
            'measure_energy': measure_energy,
            'mode': mode,
            'dry_run': dry_run,
            'job_id': job_id,
            'dependency_job_id': dependency_job_id,
            'checkpoint_root': str(PROJECT_ROOT / 'outputs' / 'checkpoints'),
            'output_csv': str(MAIN_CSV),
            'config': 'configs/pruning/risk_aware_taylor.yaml' if 'RiskAwareTaylor' in method else f'configs/pruning/{method.lower()}.yaml',
        }
    )
    return job_id


def run_component_ablation(args: argparse.Namespace) -> list[str]:
    rows = _read_main_csv()
    models = args.models or ALL_MODELS
    methods = args.methods or ABLATION_VARIANTS
    missing = _missing_by_method(rows, 'SP500', models, methods, args.pruning_rate, args.seed) if args.resume else {
        method: models for method in methods
    }
    if not missing:
        print('[component_ablation] all requested (model, variant) rows already completed; nothing to submit.')
        return []
    job_ids = []
    for method, needed_models in missing.items():
        job_id = _launch(
            'ablation', 'SP500', method, needed_models, args.pruning_rate, args.seed, args.device,
            measure_energy=not args.no_energy, latency_repeats=args.latency_repeats,
            mode=args.mode, dry_run=args.dry_run, dependency_job_id=args.dependency_job_id,
        )
        if job_id:
            job_ids.append(job_id)
    return job_ids


def run_btc_main(args: argparse.Namespace) -> list[str]:
    rows = _read_main_csv()
    models = args.models or ALL_MODELS
    methods = args.methods or MAIN_METHODS
    missing = _missing_by_method(rows, 'BTCUSD', models, methods, args.pruning_rate, args.seed) if args.resume else {
        method: models for method in methods
    }
    if not missing:
        print('[btc_main] all requested (model, method) rows already completed; nothing to submit.')
        return []
    job_ids = []
    for method, needed_models in missing.items():
        job_id = _launch(
            'btc_main', 'BTCUSD', method, needed_models, args.pruning_rate, args.seed, args.device,
            measure_energy=not args.no_energy, latency_repeats=args.latency_repeats,
            mode=args.mode, dry_run=args.dry_run, dependency_job_id=None,
        )
        if job_id:
            job_ids.append(job_id)
    return job_ids


def run_timemixer_energy_topup(args: argparse.Namespace) -> list[str]:
    rows = _read_main_csv()
    missing = _missing_energy(rows)
    needed_methods = [method for (dataset, method) in missing if dataset == 'SP500'
                       and 'TimeMixer' in missing[(dataset, method)] and method in MAIN_METHODS]
    if not needed_methods:
        print('[timemixer_energy_topup] TimeMixer already has energy/CO2 recorded for every main method; nothing to submit.')
        return []
    # One job covering all missing methods together (cheap: single model).
    command = _build_command('SP500', ['TimeMixer'], needed_methods, args.pruning_rate, args.seed, args.device,
                              measure_energy=True, latency_repeats=args.latency_repeats)
    job_name = 'energy_topup_SP500_TimeMixer'
    if args.mode == 'slurm':
        job_id = _submit_slurm(job_name, command, walltime='02:00:00', dependency_job_id=None, dry_run=args.dry_run)
    else:
        job_id = None
        if not args.dry_run:
            _run_local(command, args.device)
    _log({
        'experiment': 'timemixer_energy_topup', 'dataset': 'SP500', 'methods': needed_methods,
        'models': ['TimeMixer'], 'pruning_rate': args.pruning_rate, 'seed': args.seed, 'device': args.device,
        'measure_energy': True, 'mode': args.mode, 'dry_run': args.dry_run, 'job_id': job_id,
        'checkpoint_root': str(PROJECT_ROOT / 'outputs' / 'checkpoints'), 'output_csv': str(MAIN_CSV),
        'config': 'configs/pruning/risk_aware_taylor.yaml + main method configs',
    })
    return [job_id] if job_id else []


def run_efficiency(args: argparse.Namespace) -> list[str]:
    rows = _read_main_csv()
    missing = _missing_energy(rows)
    if not missing:
        print('[efficiency] no completed non-Dense row is missing energy_kwh; nothing to submit.')
        return []
    job_ids = []
    for (dataset, method), models in missing.items():
        job_id = _launch(
            'efficiency_topup', dataset, method, sorted(set(models)), args.pruning_rate, args.seed, args.device,
            measure_energy=True, latency_repeats=args.latency_repeats, mode=args.mode, dry_run=args.dry_run,
            dependency_job_id=None,
        )
        if job_id:
            job_ids.append(job_id)
    return job_ids


def run_sensitivity(args: argparse.Namespace) -> list[str]:
    """Verification-only inventory of existing sensitivity outputs; never reruns."""
    from riskaware_pruning.pruning.risk_aware_taylor_v3 import DEFAULTS as FINAL_DEFAULTS  # noqa: E402

    sensitivity_csv = PROJECT_ROOT / 'outputs' / 'sensitivity' / 'risk_aware_taylor_sensitivity.csv'
    summary_csv = PROJECT_ROOT / 'outputs' / 'sensitivity' / 'risk_aware_taylor_sensitivity_summary.csv'
    inventory_path = PROJECT_ROOT / 'outputs' / 'sensitivity' / 'sensitivity_inventory.csv'
    inventory: list[dict[str, Any]] = []
    if not summary_csv.exists() or not sensitivity_csv.exists():
        print('[sensitivity] no existing sensitivity outputs found; a fresh sweep would be required.')
        _log({'experiment': 'sensitivity', 'status': 'missing_outputs', 'output_csv': str(sensitivity_csv)})
        return []

    with sensitivity_csv.open('r', encoding='utf-8', newline='') as fh:
        detail_rows = list(csv.DictReader(fh))
    with summary_csv.open('r', encoding='utf-8', newline='') as fh:
        summary_rows = list(csv.DictReader(fh))

    by_setting: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in detail_rows:
        by_setting.setdefault((row.get('param', ''), row.get('value', '')), []).append(row)

    # The is_default=True row for every param is the *same* single default
    # RiskAwareTaylor configuration -- it is not duplicated once per param in
    # the sensitivity detail CSV, it is the existing main-table SP500 row
    # (rate 0.2, seed 42). Completion for those rows is checked there instead.
    main_rows = _read_main_csv()
    default_models_completed = sorted({
        row.get('model') for row in main_rows
        if row.get('dataset') == 'SP500' and row.get('method') == 'RiskAwareTaylor' and row.get('status') == 'completed'
    })

    default_mismatch = []
    for row in summary_rows:
        param, value, is_default = row.get('param'), row.get('value'), row.get('is_default')
        if is_default == 'True':
            models_completed = default_models_completed
        else:
            rows_for_setting = by_setting.get((param, value), [])
            models_completed = sorted({r.get('model') for r in rows_for_setting if r.get('status') == 'completed'})
        status = 'completed' if len(models_completed) == len(ALL_MODELS) else (
            'incomplete' if models_completed else 'missing'
        )
        if is_default == 'True' and param in FINAL_DEFAULTS:
            try:
                if abs(float(value) - float(FINAL_DEFAULTS[param])) > 1e-9:
                    default_mismatch.append((param, value, FINAL_DEFAULTS[param]))
            except (TypeError, ValueError):
                pass
        inventory.append({
            'setting': f'{param}={value}' + (' (default)' if is_default == 'True' else ''),
            'status': status,
            'models_completed': len(models_completed),
            'models_total': len(ALL_MODELS),
            'output_path': str(sensitivity_csv),
        })

    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    with inventory_path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['setting', 'status', 'models_completed', 'models_total', 'output_path'])
        writer.writeheader()
        writer.writerows(inventory)

    print(f'[sensitivity] wrote inventory: {inventory_path} ({len(inventory)} settings)')
    for row in inventory:
        print(f"  {row['setting']:35s} {row['status']:10s} models={row['models_completed']}/{row['models_total']}")
    if default_mismatch:
        print(f'[sensitivity] WARNING: default value mismatch vs current RiskAwareTaylor DEFAULTS: {default_mismatch}')
    else:
        print('[sensitivity] default row values match the current final RiskAwareTaylor implementation defaults.')

    n_incomplete = sum(1 for row in inventory if row['status'] != 'completed')
    _log({
        'experiment': 'sensitivity', 'status': 'verified', 'n_settings': len(inventory),
        'n_incomplete': n_incomplete, 'default_mismatch': default_mismatch,
        'output_csv': str(inventory_path),
    })
    if n_incomplete:
        print(f'[sensitivity] {n_incomplete} setting(s) incomplete/missing -- rerun those explicitly if needed '
              '(not done automatically; see AGENTS-level instruction not to rerun completed sweeps).')
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--experiment', required=True,
        choices=['component_ablation', 'btc_main', 'timemixer_energy_topup', 'efficiency', 'sensitivity', 'all'],
    )
    parser.add_argument('--models', nargs='+', default=None)
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--pruning_rate', type=float, default=DEFAULT_RATE)
    parser.add_argument('--latency_repeats', type=int, default=100)
    parser.add_argument('--no_energy', action='store_true', help='Skip CodeCarbon energy/CO2 for the new runs.')
    parser.add_argument('--mode', choices=['slurm', 'local'], default='slurm')
    parser.add_argument('--dry_run', action='store_true', help='Write job scripts / print commands but do not execute.')
    parser.add_argument('--resume', dest='resume', action='store_true', default=True)
    parser.add_argument('--no-resume', dest='resume', action='store_false')
    parser.add_argument('--dependency_job_id', default=None, help='Internal: SLURM job id this job should wait on.')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_job_ids: list[str] = []

    if args.experiment in ('sensitivity', 'all'):
        run_sensitivity(args)

    if args.experiment in ('timemixer_energy_topup', 'all'):
        topup_ids = run_timemixer_energy_topup(args)
        all_job_ids += topup_ids
        if args.experiment == 'all' and topup_ids and not args.dependency_job_id:
            args.dependency_job_id = topup_ids[0]

    if args.experiment in ('efficiency',):
        all_job_ids += run_efficiency(args)

    if args.experiment in ('component_ablation', 'all'):
        all_job_ids += run_component_ablation(args)

    if args.experiment in ('btc_main', 'all'):
        all_job_ids += run_btc_main(args)

    if all_job_ids:
        print(f'[launcher] submitted/ran {len(all_job_ids)} job(s): {all_job_ids}')
    print(f'[launcher] launch log: {LOG_PATH}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
