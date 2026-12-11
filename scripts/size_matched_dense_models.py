#!/usr/bin/env python
"""Size the train-small baselines to the physically pruned RiskAwareTaylor models.

For TimeMixer, Informer and LSTM on each dataset, the target is the parameter
count of the physically realized RiskAwareTaylor model at 20% sparsity
(`outputs/physical_realization/experiment_b_results.csv`, seed 42; the masks
of seeds 123/2026 have the same parameter-matched budget). A width grid is
searched with the *same* TSLib/LSTM classes as the dense models (only the
width hyperparameters change: TimeMixer d_model/d_ff, Informer d_model with
d_ff = 4 d_model and 8 heads, LSTM hidden_dim); the width minimizing
max(|relative parameter error|, |relative Linear/Conv/LSTM MAC error|) is
kept (TimeMixer also searches e_layers). Configs are written to
`configs/model/size_matched/{dataset}/{model_key}.yaml` and a sizing table to
`outputs/statistical_analysis/train_small/sizing.csv`.

Usage:
    python scripts/size_matched_dense_models.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / 'src', PROJECT_ROOT / 'external' / 'Time-Series-Library'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402

PHYSICAL_CSV = PROJECT_ROOT / 'outputs' / 'physical_realization' / 'experiment_b_results.csv'
CONFIG_ROOT = PROJECT_ROOT / 'configs' / 'model' / 'size_matched'
SIZING_CSV = PROJECT_ROOT / 'outputs' / 'statistical_analysis' / 'train_small' / 'sizing.csv'
MODELS = {'TimeMixer': 'timemixer', 'Informer': 'informer', 'LSTM': 'lstm'}
DATASET_DIRS = {'SP500': 'sp500', 'BTCUSD': 'btcusd'}


def width_grid(model_key: str) -> list[dict[str, int]]:
    if model_key == 'timemixer':
        # Even d_model (sinusoidal embedding); e_layers too, since the time-axis mixing
        # Linears that hold most parameters do not depend on d_model.
        return [{'e_layers': e, 'd_model': d, 'd_ff': f} for e in (1, 2, 3) for d in range(6, 25, 2) for f in range(8, 49, 2)]
    if model_key == 'informer':
        return [{'d_model': d, 'd_ff': 4 * d} for d in range(256, 513, 8)]
    if model_key == 'lstm':
        return [{'hidden_dim': h} for h in range(24, 65)]
    raise KeyError(model_key)


def apply_width(config: dict[str, Any], width: dict[str, int]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    if 'hidden_dim' in width:
        config['hidden_dim'] = width['hidden_dim']
    else:
        config.setdefault('tslib', {}).update(width)
    return config


def measure(model_key: str, resolved: dict[str, Any], batch: dict[str, Any]) -> tuple[int, int]:
    from scripts.physical_realization import _layer_macs
    from riskaware_pruning.models.registry import build_model
    from riskaware_pruning.training.metrics import count_parameters

    torch.manual_seed(0)
    model = build_model(model_key, resolved).eval()
    return count_parameters(model), _layer_macs(model, batch, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--method', default='RiskAwareTaylor')
    args = parser.parse_args()

    import yaml

    from riskaware_pruning.evaluation.evaluate import build_evaluation_loader, resolve_checkpoint_evaluation_settings

    targets = {
        (row['dataset'], row['model']): row
        for row in csv.DictReader(PHYSICAL_CSV.open())
        if row['method'] == args.method and row['status'] == 'completed' and row['model'] in MODELS
    }
    rows = []
    for dataset, directory in DATASET_DIRS.items():
        for model, key in MODELS.items():
            target = targets[(dataset, model)]
            payload = torch.load(PROJECT_ROOT / 'outputs' / 'checkpoints' / f'{dataset}_{model}_dense.pt', map_location='cpu', weights_only=False)
            resolved = payload['config']['model']['resolved_config']
            settings = resolve_checkpoint_evaluation_settings(payload, require_data_path=True)
            data = settings['data_settings']
            loader, _ = build_evaluation_loader(
                data['data_path'], target_column=data['target_column'], lookback=data['lookback'], split='test',
                batch_size=32, feature_columns=settings['feature_columns'], window_config=settings['window_config'],
            )
            batch = next(iter(loader))
            dense_params, dense_macs = measure(key, resolved, batch)
            if dense_params != int(target['dense_parameters']):
                raise SystemExit(f'{dataset}/{model}: rebuilt dense has {dense_params} params, csv says {target["dense_parameters"]}.')
            goal_params, goal_macs = int(target['physical_parameters']), int(target['physical_layer_macs'])
            best = None
            for width in width_grid(key):
                try:
                    params, macs = measure(key, apply_width(resolved, width), batch)
                except RuntimeError as exc:  # invalid width for this architecture
                    print(f'  skip {width}: {str(exc)[-120:]}')
                    continue
                rel_p, rel_m = abs(params - goal_params) / goal_params, abs(macs - goal_macs) / goal_macs
                score = (max(rel_p, rel_m), rel_p)
                if best is None or score < best[0]:
                    best = (score, width, params, macs)
            _, width, params, macs = best
            base = yaml.safe_load((PROJECT_ROOT / 'configs' / 'model' / f'{key}.yaml').read_text())
            out = CONFIG_ROOT / directory / f'{key}.yaml'
            out.parent.mkdir(parents=True, exist_ok=True)
            header = (
                f'# Train-small baseline for {dataset}/{model}: same class and protocol as\n'
                f'# configs/model/{key}.yaml, width {width} chosen to match the physically pruned\n'
                f'# {args.method} model ({goal_params} params, {goal_macs} layer MACs per batch of 32).\n'
                f'# Generated by scripts/size_matched_dense_models.py -- do not edit by hand.\n'
            )
            out.write_text(header + yaml.safe_dump(apply_width(base, width), sort_keys=False))
            rows.append({
                'dataset': dataset, 'model': model, 'width': str(width),
                'dense_parameters': dense_params, 'dense_layer_macs': dense_macs,
                'pruned_physical_parameters': goal_params, 'pruned_physical_layer_macs': goal_macs,
                'small_parameters': params, 'small_layer_macs': macs,
                'param_rel_error': (params - goal_params) / goal_params, 'mac_rel_error': (macs - goal_macs) / goal_macs,
                'config': str(out.relative_to(PROJECT_ROOT)),
            })
            print(rows[-1], flush=True)
    SIZING_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SIZING_CSV.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {SIZING_CSV}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
