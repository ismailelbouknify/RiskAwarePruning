#!/usr/bin/env python
"""Group-cardinality audit of raw Taylor / RiskAwareTaylor importance scores.

Question: are the raw group-level saliencies

    S_r(g) = sum_{theta_i in g} |theta_i * grad_{r,i}|      (Eq. 16)

for r in {pred, stress, down, pnl} systematically driven by group size |g|?

Stages (all reuse the existing pipeline code unchanged; nothing is retrained):

  audit        For each dataset x model x seed, load the saved dense
               checkpoint, rebuild RiskAwareTaylor's calibration batches
               (validation split), recompute the four raw summed component
               scores *before* rank normalization exactly as
               `riskaware_pruning.pruning.risk_aware_taylor_v3` does, and write every
               eligible group's |g| and raw scores plus per-run Spearman
               rho(|g|, S_r). Baseline Taylor's own raw score
               (sum (theta*grad)^2, same calibration budget) is recorded
               as a supplementary column.

  sensitivity  Seed-42 one-shot pruning at 20% parameter-matched sparsity for
               Taylor and RiskAwareTaylor with (a) the original summed group
               scores and (b) mean-normalized scores S_r / |g|. Only the
               group reduction changes: same checkpoints, calibration
               batches, groups, budget, rank normalization and unique-risk
               aggregation. No fine-tuning. Dense and all variants are
               evaluated in the same process on the same device.

  report       Aggregate tables (CSV + LaTeX).

Outputs: outputs/sensitivity/group_size_dependence/

Example:
    python scripts/audit_group_size_dependence.py --stage audit --seeds 42 123 2026
    python scripts/audit_group_size_dependence.py --stage sensitivity --seeds 42
    python scripts/audit_group_size_dependence.py --stage report
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / 'src', PROJECT_ROOT / 'external' / 'Time-Series-Library'):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from riskaware_pruning.study import EXPERIMENT_PROTOCOL, is_current_protocol  # noqa: E402
from train_all_models import DATASETS, MODELS  # noqa: E402

OUT_ROOT = PROJECT_ROOT / 'outputs' / 'sensitivity' / 'group_size_dependence'
CANONICAL_SEED = 42
SEED_ROOTS = {
    42: PROJECT_ROOT / 'outputs',
    123: PROJECT_ROOT / 'outputs' / 'multiseed_runs' / 'seed_123',
    2026: PROJECT_ROOT / 'outputs' / 'multiseed_runs' / 'seed_2026',
}
#: Scoring, pruning and evaluation device, set from --device.
DEVICE = torch.device('cpu')
COMPONENTS = ('pred', 'stress', 'down', 'pnl')
RATE = 0.2
DATASET_LABELS = {'SP500': 'S\\&P 500', 'BTCUSD': 'BTC-USD'}
DATASET_LABELS_CSV = {'SP500': 'S&P 500', 'BTCUSD': 'BTC-USD'}


def _read_meta(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _load(dataset: str, model_display: str, model_key: str, seed: int):
    """Load the saved dense checkpoint for one seed and validate its identity."""
    from riskaware_pruning.evaluation.evaluate import load_model_from_checkpoint
    from riskaware_pruning.pruning.pipeline import dense_checkpoint_path, validate_checkpoint_identity

    checkpoint = dense_checkpoint_path(SEED_ROOTS[seed], dataset, model_display)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    model, payload = load_model_from_checkpoint(
        checkpoint, model_name=model_key, device=DEVICE, use_model_object=False
    )
    validate_checkpoint_identity(payload, dataset, model_key)
    return checkpoint, model, payload


def _context(dataset: str, model_display: str, model_key: str, seed: int, method: str, payload: dict[str, Any]):
    from riskaware_pruning.pruning.methods import PruningContext
    from riskaware_pruning.pruning.pipeline import PipelineOptions, _calibration_batches
    from riskaware_pruning.pruning.registry import load_method_config

    method_config = load_method_config(method, PROJECT_ROOT / 'configs' / 'pruning')
    options = PipelineOptions(output_root=SEED_ROOTS[seed], device=DEVICE, seed=seed)
    return PruningContext(
        dataset=dataset,
        model_display=model_display,
        model_key=model_key,
        seed=seed,
        device=DEVICE,
        method_config=method_config,
        calibration_batches=_calibration_batches(payload, options, method_config),
    )


def raw_component_scores(model: torch.nn.Module, context) -> tuple[list, dict[str, dict]]:
    """Raw summed |theta*grad| group scores per component, before rank normalization.

    Mirrors `prune_risk_aware_taylor_v3` step for step (same masks, weights,
    loss functions and `taylor_group_scores(..., transform='abs')` calls).
    """
    from riskaware_pruning.pruning.methods import _discover, taylor_group_scores
    from riskaware_pruning.pruning.risk_aware_taylor import _per_sample_target_series, _stress_mask
    from riskaware_pruning.pruning.risk_aware_taylor_v2 import _downside_tail_mask, _pnl_downside_loss
    from riskaware_pruning.pruning.risk_aware_taylor_v3 import DEFAULTS

    config = {**DEFAULTS, **{k: v for k, v in context.method_config.items() if v is not None}}
    groups = _discover(model, context)
    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, _ = _stress_mask(series, int(config['volatility_window']), float(config['stress_percentile']))
    downside, _ = _downside_tail_mask(series, float(config['downside_quantile']))
    sizes = [int(t.shape[0]) for t in per_batch_targets]

    scores = {'pred': taylor_group_scores(model, groups, context, transform='abs')}
    weights = [1.0 + float(config['lambda_stress']) * c for c in stress.split(sizes)]
    scores['stress'] = taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')
    weights = [1.0 + float(config['lambda_downside']) * c for c in downside.split(sizes)]
    scores['down'] = taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')
    scores['pnl'] = taylor_group_scores(
        model,
        groups,
        context,
        transform='abs',
        loss_fn=functools.partial(_pnl_downside_loss, k_position=float(config['k_position'])),
        allow_all_zero=True,
    )
    return groups, scores


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return math.nan
    return float(spearmanr(x, y).correlation)


def run_audit(seeds: list[int], datasets: list[tuple[str, str]], models: list[tuple[str, str]], force: bool) -> None:
    from riskaware_pruning.pruning.methods import taylor_group_scores
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    raw_dir = OUT_ROOT / 'raw_group_scores'
    raw_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for dataset, _ in datasets:
            for model_display, model_key in models:
                out = raw_dir / f'{dataset}_{model_display}_seed{seed}.csv'
                if out.exists() and not force and is_current_protocol(_read_meta(out.with_suffix('.json')), DEVICE.type):
                    print(f'[audit] skip existing {out.name}')
                    continue
                start = time.time()
                configure_deterministic_evaluation()
                torch.manual_seed(seed)
                checkpoint, model, payload = _load(dataset, model_display, model_key, seed)
                context = _context(dataset, model_display, model_key, seed, 'RiskAwareTaylor', payload)
                groups, scores = raw_component_scores(model, context)
                taylor_context = _context(dataset, model_display, model_key, seed, 'Taylor', payload)
                taylor_sq = taylor_group_scores(model, groups, taylor_context)
                rows = []
                for group in groups:
                    key = (group.module_name, group.group_index)
                    rows.append(
                        {
                            'module_name': group.module_name,
                            'module_type': group.module_type,
                            'group_index': group.group_index,
                            'group_size': group.parameter_count,
                            **{f'S_{r}': scores[r][key] for r in COMPONENTS},
                            'S_taylor_sq': taylor_sq[key],
                        }
                    )
                frame = pd.DataFrame(rows)
                frame.to_csv(out, index=False)
                meta = {
                    'dataset': dataset,
                    'model': model_display,
                    'seed': seed,
                    'checkpoint': str(checkpoint.relative_to(PROJECT_ROOT)),
                    'experiment_protocol': EXPERIMENT_PROTOCOL,
                    'pruning_device': DEVICE.type,
                    'calibration_batches_riskaware': len(context.calibration_batches),
                    'calibration_batches_taylor': len(taylor_context.calibration_batches),
                    'n_groups': len(groups),
                    'seconds': round(time.time() - start, 1),
                }
                (raw_dir / f'{dataset}_{model_display}_seed{seed}.json').write_text(json.dumps(meta, indent=2))
                print(f'[audit] {dataset}/{model_display}/seed{seed}: {meta}', flush=True)
                del model, payload, context, taylor_context


def per_seed_audit() -> pd.DataFrame:
    rows = []
    for path in sorted((OUT_ROOT / 'raw_group_scores').glob('*.csv')):
        meta = json.loads(path.with_suffix('.json').read_text())
        frame = pd.read_csv(path)
        size = frame['group_size'].to_numpy()
        row = {
            'dataset': meta['dataset'],
            'architecture': meta['model'],
            'seed': meta['seed'],
            'n_groups': len(frame),
            'n_modules': frame['module_name'].nunique(),
            'n_distinct_sizes': int(np.unique(size).size),
            'size_min': int(size.min()),
            'size_median': float(np.median(size)),
            'size_max': int(size.max()),
            'calibration_batches': meta['calibration_batches_riskaware'],
        }
        for r in COMPONENTS + ('taylor_sq',):
            row[f'rho_{r}'] = _rho(size, frame[f'S_{r}'].to_numpy())
        # Same correlation after dividing by |g| (per-parameter mean saliency).
        for r in COMPONENTS:
            row[f'rho_{r}_meannorm'] = _rho(size, frame[f'S_{r}'].to_numpy() / size)
        # Share of the variance in global saliency rank explained by size class
        # vs. by module identity. Sizes are constant within Linear/Conv modules;
        # a multi-layer nn.LSTM module mixes per-layer sizes (input vs hidden).
        for r in ('pred', 'pnl'):
            ranks = frame[f'S_{r}'].rank()
            total = float(((ranks - ranks.mean()) ** 2).sum())
            for label, column in (('size', 'group_size'), ('module', 'module_name')):
                means = ranks.groupby(frame[column]).transform('mean')
                row[f'eta2_{label}_{r}'] = float(((means - ranks.mean()) ** 2).sum()) / total if total > 0 else math.nan
        row['pnl_all_zero'] = bool((frame['S_pnl'] == 0).all())
        rows.append(row)
    order = {d: i for i, (d, _) in enumerate(DATASETS)}
    morder = {m: i for i, (m, _) in enumerate(MODELS)}
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        ['dataset', 'architecture', 'seed'], key=lambda s: s.map(order) if s.name == 'dataset' else (s.map(morder) if s.name == 'architecture' else s)
    )
    return frame.reset_index(drop=True)


def per_module_summary() -> pd.DataFrame:
    """Per-module median raw scores, to locate which components drive size effects."""
    rows = []
    for path in sorted((OUT_ROOT / 'raw_group_scores').glob('*.csv')):
        meta = json.loads(path.with_suffix('.json').read_text())
        frame = pd.read_csv(path)
        for r in COMPONENTS:
            frame[f'rank_{r}'] = frame[f'S_{r}'].rank(pct=True)
        for module, block in frame.groupby('module_name', sort=False):
            rows.append(
                {
                    'dataset': meta['dataset'],
                    'architecture': meta['model'],
                    'seed': meta['seed'],
                    'module_name': module,
                    'module_type': block['module_type'].iloc[0],
                    'group_size': int(block['group_size'].iloc[0]),
                    'n_groups': len(block),
                    **{f'median_S_{r}': float(block[f'S_{r}'].median()) for r in COMPONENTS},
                    **{f'median_pctrank_{r}': float(block[f'rank_{r}'].median()) for r in COMPONENTS},
                }
            )
    return pd.DataFrame(rows)


def _fmt(values: pd.Series) -> str:
    values = values.dropna()
    if values.empty:
        return 'n/a'
    if len(values) == 1:
        return f'{values.iloc[0]:.2f}'
    return f'{values.mean():.2f} ± {values.std(ddof=1):.2f}'


def aggregate(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, arch), block in per_seed.groupby(['dataset', 'architecture'], sort=False):
        n_groups = block['n_groups'].unique()
        rows.append(
            {
                'Dataset': DATASET_LABELS_CSV[dataset],
                'Architecture': arch,
                'n_groups': int(n_groups[0]) if len(n_groups) == 1 else '/'.join(map(str, n_groups)),
                'n_seeds': len(block),
                **{f'rho_{r}': _fmt(block[f'rho_{r}']) for r in COMPONENTS},
                **{f'rho_{r}_mean': block[f'rho_{r}'].mean() for r in COMPONENTS},
                **{f'rho_{r}_sd': block[f'rho_{r}'].std(ddof=1) for r in COMPONENTS},
                'rho_taylor_sq': _fmt(block['rho_taylor_sq']),
                'size_min': int(block['size_min'].min()),
                'size_median': float(block['size_median'].median()),
                'size_max': int(block['size_max'].max()),
            }
        )
    return pd.DataFrame(rows)


def latex_table(agg: pd.DataFrame) -> str:
    lines = [
        '\\begin{table}[t]',
        '\\centering',
        '\\caption{Spearman rank correlation between parameter-group cardinality $|g_j|$ and the raw '
        'summed group saliency $S_r(g_j)=\\sum_{\\theta_i\\in g_j}|\\theta_i g_{r,i}|$ (Eq.~16, before '
        'global rank normalization), computed over all eligible groups of each dense checkpoint. '
        'Values are mean $\\pm$ SD across seeds 42, 123 and 2026.}',
        '\\label{tab:group_size_dependence}',
        '\\small',
        '\\begin{tabular}{llrrrrr}',
        '\\toprule',
        'Dataset & Architecture & $n_{\\text{groups}}$ & $\\rho_{\\text{pred}}$ & $\\rho_{\\text{stress}}$ & '
        '$\\rho_{\\text{down}}$ & $\\rho_{\\text{pnl}}$ \\\\',
        '\\midrule',
    ]
    previous = None
    for _, row in agg.iterrows():
        dataset = row['Dataset'] if row['Dataset'] != previous else ''
        if previous is not None and dataset:
            lines.append('\\midrule')
        previous = row['Dataset']
        cells = [
            dataset.replace('&', '\\&'),
            row['Architecture'],
            str(row['n_groups']),
            *[row[f'rho_{r}'].replace('±', '$\\pm$') for r in COMPONENTS],
        ]
        lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------
# Mean-normalized sensitivity
# --------------------------------------------------------------------------

VARIANTS = {
    'Taylor': ('Taylor', 'sum'),
    'Taylor-MeanNorm': ('Taylor', 'mean'),
    'RiskAwareTaylor': ('RiskAwareTaylor', 'sum'),
    'RiskAwareTaylor-MeanNorm': ('RiskAwareTaylor', 'mean'),
}


def _mean_normalized(original):
    """Wrap `taylor_group_scores` so each group score becomes S_r(g) / |g|."""

    @functools.wraps(original)
    def wrapper(model, groups, context, *args, **kwargs):
        scores = original(model, groups, context, *args, **kwargs)
        sizes = {(g.module_name, g.group_index): g.parameter_count for g in groups}
        return {key: value / sizes[key] for key, value in scores.items()}

    return wrapper


def _prune_variant(variant: str, model, context):
    """Run Taylor / RiskAwareTaylor with summed or mean-normalized group scores.

    Returns the pruning outcome and the exact set of selected group keys.
    """
    import riskaware_pruning.pruning.methods as methods_module
    import riskaware_pruning.pruning.risk_aware_taylor_v3 as v3_module
    from riskaware_pruning.pruning.registry import get_pruning_method

    method, reduction = VARIANTS[variant]
    original_scores = methods_module.taylor_group_scores
    original_select = methods_module.select_groups_parameter_matched
    captured: dict[str, Any] = {}

    def recording_select(groups, scores, rate, keep_one_group_per_module=True):
        selected, budget = original_select(groups, scores, rate, keep_one_group_per_module=keep_one_group_per_module)
        captured['selected'] = {(g.module_name, g.group_index) for g in selected}
        return selected, budget

    patched = _mean_normalized(original_scores) if reduction == 'mean' else original_scores
    try:
        methods_module.taylor_group_scores = patched
        v3_module.taylor_group_scores = patched
        methods_module.select_groups_parameter_matched = recording_select
        outcome = get_pruning_method(method)(model, RATE, context)
    finally:
        methods_module.taylor_group_scores = original_scores
        v3_module.taylor_group_scores = original_scores
        methods_module.select_groups_parameter_matched = original_select
    return outcome, captured['selected']


def _metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        'mse': evaluation.get('mse'),
        'mae': evaluation.get('mae'),
        'da': evaluation.get('directional_accuracy'),
        'sortino': evaluation.get('strategy_sortino_ratio'),
        'mdd': evaluation.get('strategy_max_drawdown'),
    }


def run_sensitivity(seeds: list[int], datasets, models, device: str, force: bool) -> None:
    from riskaware_pruning.evaluation.evaluate import evaluate_checkpoint
    from riskaware_pruning.pruning.pipeline import DenseContext, PipelineOptions, _save_pruned_checkpoint
    from riskaware_pruning.utils.seed import configure_deterministic_evaluation

    sens_dir = OUT_ROOT / 'sensitivity'
    sens_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    for seed in seeds:
        for dataset, _ in datasets:
            for model_display, model_key in models:
                out = sens_dir / f'{dataset}_{model_display}_seed{seed}.json'
                if out.exists() and not force and is_current_protocol(_read_meta(out), DEVICE.type):
                    print(f'[sensitivity] skip existing {out.name}')
                    continue
                start = time.time()
                checkpoint, _, _ = _load(dataset, model_display, model_key, seed)
                dense = evaluate_checkpoint(
                    checkpoint, split='test', model_name=model_key, device=torch_device, batch_size=32
                )
                record: dict[str, Any] = {
                    'dataset': dataset,
                    'model': model_display,
                    'seed': seed,
                    'device': device,
                    'experiment_protocol': EXPERIMENT_PROTOCOL,
                    'pruning_device': DEVICE.type,
                    'pruning_rate': RATE,
                    'checkpoint': str(checkpoint.relative_to(PROJECT_ROOT)),
                    'dense': _metrics(dense),
                    'variants': {},
                }
                selections: dict[str, set] = {}
                for variant, (method, reduction) in VARIANTS.items():
                    configure_deterministic_evaluation()
                    torch.manual_seed(seed)
                    _, model, payload = _load(dataset, model_display, model_key, seed)
                    context = _context(dataset, model_display, model_key, seed, method, payload)
                    outcome, selected = _prune_variant(variant, model, context)
                    outcome.details['group_score_reduction'] = reduction  # provenance: 'sum' (Eq. 16) or 'mean' (S_r / |g|)
                    outcome.details['sensitivity_variant'] = variant
                    selections[variant] = selected
                    options = PipelineOptions(output_root=OUT_ROOT, device=torch_device, seed=seed)
                    dense_context = DenseContext(
                        dataset=dataset,
                        model_display=model_display,
                        model_key=model_key,
                        checkpoint_path=checkpoint,
                        status='ok',
                    )
                    run_dir = OUT_ROOT / 'pruned_checkpoints' / dataset / model_display / variant / f'rate_{RATE:g}_seed_{seed}'
                    pruned = _save_pruned_checkpoint(run_dir, outcome, payload, dense_context, RATE, options)
                    (run_dir / 'selected_groups.json').write_text(json.dumps(sorted(map(list, selected))))
                    evaluation = evaluate_checkpoint(
                        pruned, split='test', model_name=model_key, device=torch_device, batch_size=32
                    )
                    (run_dir / 'metrics_pruned.json').write_text(json.dumps(evaluation, indent=2, default=str))
                    record['variants'][variant] = {
                        'method': method,
                        'group_reduction': reduction,
                        'calibration_batches': len(context.calibration_batches),
                        'metrics': _metrics(evaluation),
                        'budget': outcome.budget.as_dict(),
                        'reporting': outcome.details.get('reporting'),
                        'selected_group_count': len(selected),
                        'selected_module_count': len({key[0] for key in selected}),
                    }
                    del model, payload, context, outcome
                for base in ('Taylor', 'RiskAwareTaylor'):
                    a, b = selections[base], selections[f'{base}-MeanNorm']
                    record[f'jaccard_{base}'] = len(a & b) / len(a | b) if a | b else math.nan
                record['seconds'] = round(time.time() - start, 1)
                out.write_text(json.dumps(record, indent=2, default=str))
                print(f'[sensitivity] {dataset}/{model_display}/seed{seed} done in {record["seconds"]}s', flush=True)


def sensitivity_table() -> pd.DataFrame:
    rows = []
    for path in sorted((OUT_ROOT / 'sensitivity').glob('*.json')):
        record = json.loads(path.read_text())
        dense = record['dense']
        for base in ('Taylor', 'RiskAwareTaylor'):
            for variant in (base, f'{base}-MeanNorm'):
                info = record['variants'][variant]
                metrics = info['metrics']
                rows.append(
                    {
                        'dataset': record['dataset'],
                        'architecture': record['model'],
                        'seed': record['seed'],
                        'device': record['device'],
                        'method': base,
                        'scoring': 'mean_normalized' if variant.endswith('MeanNorm') else 'original_sum',
                        **{f'dense_{k}': v for k, v in dense.items()},
                        **{f'pruned_{k}': v for k, v in metrics.items()},
                        **{f'delta_{k}': metrics[k] - dense[k] for k in metrics},
                        'achieved_parameter_sparsity': info['budget']['achieved_parameter_sparsity'],
                        'selected_group_count': info['selected_group_count'],
                        'total_group_count': info['budget']['total_group_count'],
                        'jaccard_original_vs_meannorm': record[f'jaccard_{base}'],
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    order = {d: i for i, (d, _) in enumerate(DATASETS)}
    morder = {m: i for i, (m, _) in enumerate(MODELS)}
    frame['_d'] = frame['dataset'].map(order)
    frame['_m'] = frame['architecture'].map(morder)
    return frame.sort_values(['_d', '_m', 'method', 'scoring'], ascending=[True, True, False, False]).drop(columns=['_d', '_m'])


def sensitivity_latex(frame: pd.DataFrame) -> str:
    lines = [
        '\\begin{table*}[t]',
        '\\centering',
        '\\caption{Sensitivity of one-shot pruning (20\\% parameter-matched sparsity, seed 42, no fine-tuning) '
        'to the group-score reduction: original summed saliency $S_r(g_j)$ vs.\\ mean-normalized '
        '$S_r(g_j)/|g_j|$. $\\Delta$ = pruned $-$ dense on the same checkpoint (test split). '
        '$J$ = Jaccard overlap of selected group sets between the original and mean-normalized variant.}',
        '\\label{tab:group_size_sensitivity}',
        '\\scriptsize',
        '\\begin{tabular}{lll rrrrr rrrrr r}',
        '\\toprule',
        ' & & & \\multicolumn{5}{c}{Original (sum)} & \\multicolumn{5}{c}{Mean-normalized} & \\\\',
        '\\cmidrule(lr){4-8}\\cmidrule(lr){9-13}',
        'Dataset & Architecture & Method & $\\Delta$MSE & $\\Delta$MAE & $\\Delta$DA & $\\Delta$Sortino & $\\Delta$MDD '
        '& $\\Delta$MSE & $\\Delta$MAE & $\\Delta$DA & $\\Delta$Sortino & $\\Delta$MDD & $J$ \\\\',
        '\\midrule',
    ]
    keys = ['mse', 'mae', 'da', 'sortino', 'mdd']
    scale = {'mse': 1e5, 'mae': 1e4, 'da': 100.0, 'sortino': 1.0, 'mdd': 100.0}
    previous = None
    for (dataset, arch, method), block in frame.groupby(['dataset', 'architecture', 'method'], sort=False):
        orig = block[block.scoring == 'original_sum'].iloc[0]
        mean = block[block.scoring == 'mean_normalized'].iloc[0]
        label = DATASET_LABELS[dataset] if dataset != previous else ''
        if previous is not None and label:
            lines.append('\\midrule')
        previous = dataset
        cells = [label, arch, 'RAT' if method == 'RiskAwareTaylor' else 'Taylor']
        cells += [f'{orig[f"delta_{k}"] * scale[k]:+.2f}' for k in keys]
        cells += [f'{mean[f"delta_{k}"] * scale[k]:+.2f}' for k in keys]
        cells.append(f'{orig["jaccard_original_vs_meannorm"]:.2f}')
        lines.append(' & '.join(cells) + ' \\\\')
    lines += [
        '\\bottomrule',
        '\\multicolumn{14}{l}{Units: $\\Delta$MSE $\\times10^{-5}$, $\\Delta$MAE $\\times10^{-4}$, '
        '$\\Delta$DA and $\\Delta$MDD in percentage points, $\\Delta$Sortino raw. RAT = RiskAwareTaylor.}\\\\',
        '\\end{tabular}',
        '\\end{table*}',
    ]
    return '\n'.join(lines) + '\n'


def run_report() -> None:
    per_seed = per_seed_audit()
    per_seed.to_csv(OUT_ROOT / 'group_size_audit_per_seed.csv', index=False)
    agg = aggregate(per_seed)
    agg.to_csv(OUT_ROOT / 'group_size_audit_aggregated_full.csv', index=False)
    agg[['Dataset', 'Architecture', 'n_groups', *[f'rho_{r}' for r in COMPONENTS]]].to_csv(
        OUT_ROOT / 'group_size_audit_table.csv', index=False
    )
    (OUT_ROOT / 'group_size_audit_table.tex').write_text(latex_table(agg))
    per_module_summary().to_csv(OUT_ROOT / 'group_size_audit_per_module.csv', index=False)
    print(agg[['Dataset', 'Architecture', 'n_groups', 'n_seeds', *[f'rho_{r}' for r in COMPONENTS], 'rho_taylor_sq']].to_string())

    sens = sensitivity_table()
    if not sens.empty:
        sens.to_csv(OUT_ROOT / 'group_size_sensitivity_meannorm.csv', index=False)
        (OUT_ROOT / 'group_size_sensitivity_meannorm.tex').write_text(sensitivity_latex(sens))
        print(sens[['dataset', 'architecture', 'method', 'scoring', 'delta_mse', 'delta_da', 'delta_sortino', 'delta_mdd', 'jaccard_original_vs_meannorm']].to_string())


def _select(requested: list[str], available: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if requested == ['all']:
        return list(available)
    lookup = {name.lower(): (name, key) for name, key in available} | {key.lower(): (name, key) for name, key in available}
    return [lookup[name.lower()] for name in requested]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['audit', 'sensitivity', 'report'], required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2026])
    parser.add_argument('--datasets', nargs='+', default=['all'])
    parser.add_argument('--models', nargs='+', default=['all'])
    parser.add_argument('--device', default='cuda', help='Scoring, pruning and evaluation device.')
    parser.add_argument('--force', action='store_true', help='Recompute outputs that already exist.')
    args = parser.parse_args()

    global DEVICE
    datasets = _select(args.datasets, DATASETS)
    models = _select(args.models, MODELS)
    if args.stage != 'report':
        from riskaware_pruning.utils.device import resolve_run_devices

        DEVICE, _ = resolve_run_devices(args.device)
    if args.stage == 'audit':
        run_audit(args.seeds, datasets, models, args.force)
    elif args.stage == 'sensitivity':
        run_sensitivity(args.seeds, datasets, models, args.device, args.force)
    else:
        run_report()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
