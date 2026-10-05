"""WeightedRiskTaylor: simple weighted-sum predictive + risk Taylor baseline.

Reviewer baseline for the final `RiskAwareTaylor` method
(`riskaware_pruning.pruning.risk_aware_taylor`). It reuses exactly the same importance
signals -- same calibration batches (validation split only), same eligible
groups, same predictive/stress/downside-tail/downside-PnL Taylor losses, same
per-component rank normalization, same `S_risk_raw = max(S_stress,
S_downside, S_pnl)` aggregation, and the same config file
(`configs/pruning/risk_aware_taylor.yaml`) -- and differs only in how the
predictive and risk ranks are combined:

    WeightedRiskTaylor: S_final(g) = S_pred(g) + lambda_risk * S_risk_raw(g)
    RiskAwareTaylor:    S_final(g) = max(S_pred(g), lambda * rank0([S_risk_raw(g) - S_pred(g)]_+))

where `S_pred`/`S_risk_raw` are the rank-normalized [0, 1] scores used inside
RiskAwareTaylor. Selection reuses the shared parameter-matched budget.
Masking only; no structural compression is claimed.
"""

from __future__ import annotations

import functools
import math
from typing import Any

from torch import nn

from riskaware_pruning.pruning.groups import PrunableGroup
from riskaware_pruning.pruning.methods import (
    PruningContext,
    PruningOutcome,
    _discover,
    _prune_by_scores,
    taylor_group_scores,
)
from riskaware_pruning.pruning.risk_signals import (
    downside_tail_mask as _downside_tail_mask,
    jaccard as _jaccard,
    per_sample_target_series as _per_sample_target_series,
    pnl_downside_loss as _pnl_downside_loss,
    rank_normalize as _rank_normalize,
    selected_keys as _selected_keys,
    spearman as _spearman,
    stress_mask as _stress_mask,
)
from riskaware_pruning.pruning.risk_aware_taylor import DEFAULTS as RISK_AWARE_TAYLOR_DEFAULTS

METHOD_NAME = 'WeightedRiskTaylor'

#: Signal hyperparameters are RiskAwareTaylor's own defaults; only the
#: aggregation weight is new.
DEFAULTS: dict[str, Any] = {
    **{
        key: value
        for key, value in RISK_AWARE_TAYLOR_DEFAULTS.items()
        if key not in {'aggregation', 'orthogonalization', 'lambda_unique_risk'}
    },
    'lambda_risk': 1.0,
}


def risk_aware_component_ranks(
    model: nn.Module,
    groups: list[PrunableGroup],
    context: PruningContext,
    config: dict[str, Any],
    method_name: str = METHOD_NAME,
) -> dict[str, Any]:
    """Rank-normalized predictive and raw-risk scores, computed exactly as in
    `prune_risk_aware_taylor` (same losses, masks, transforms, and order).

    Returns `pred_rank`, `risk_raw` (max over enabled component ranks),
    `risk_ranks` (per component) and the calibration-mask diagnostics.
    """
    window = int(config['volatility_window'])
    percentile = float(config['stress_percentile'])
    lambda_stress = float(config['lambda_stress'])
    downside_quantile = float(config['downside_quantile'])
    lambda_downside = float(config['lambda_downside'])
    k_position = float(config['k_position'])
    use_stress = bool(config['use_stress'])
    use_downside = bool(config['use_downside_tail'])
    use_pnl = bool(config['use_pnl_downside'])
    if not (use_stress or use_downside or use_pnl):
        raise ValueError(f'{method_name} requires at least one enabled risk component.')
    if not context.calibration_batches:
        raise ValueError(
            f'{method_name} requires calibration batches; the pipeline must pass '
            'PruningContext.calibration_batches (see configs/pruning/risk_aware_taylor.yaml).'
        )

    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, stress_threshold = _stress_mask(series, window, percentile)
    downside, downside_threshold = _downside_tail_mask(series, downside_quantile)
    batch_sizes = [int(target.shape[0]) for target in per_batch_targets]

    predictive_scores = taylor_group_scores(model, groups, context, transform='abs')
    pred_rank = _rank_normalize(predictive_scores)
    risk_ranks: dict[str, dict[tuple[str, int], float]] = {}
    if use_stress:
        weights = [1.0 + lambda_stress * chunk for chunk in stress.split(batch_sizes)]
        risk_ranks['stress'] = _rank_normalize(
            taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')
        )
    if use_downside:
        weights = [1.0 + lambda_downside * chunk for chunk in downside.split(batch_sizes)]
        risk_ranks['downside'] = _rank_normalize(
            taylor_group_scores(model, groups, context, sample_weights=weights, transform='abs')
        )
    if use_pnl:
        pnl_scores = taylor_group_scores(
            model,
            groups,
            context,
            transform='abs',
            loss_fn=functools.partial(_pnl_downside_loss, k_position=k_position),
            allow_all_zero=True,
        )
        if all(score == 0.0 for score in pnl_scores.values()):
            print(
                f'[{method_name}] WARNING: PnL-downside loss is zero on every calibration batch '
                '(no losing positions); the PnL component contributes nothing.'
            )
        risk_ranks['pnl_downside'] = _rank_normalize(pnl_scores)

    risk_raw = {key: max(ranks[key] for ranks in risk_ranks.values()) for key in pred_rank}
    return {
        'pred_rank': pred_rank,
        'risk_raw': risk_raw,
        'risk_ranks': risk_ranks,
        'stress_fraction': float(stress.mean()),
        'downside_fraction': float(downside.mean()),
        'stress_threshold': stress_threshold,
        'downside_threshold': downside_threshold,
        'calibration_samples': int(series.numel()),
    }


def weighted_risk_scores(
    pred_rank: dict[tuple[str, int], float],
    risk_raw: dict[tuple[str, int], float],
    lambda_risk: float,
) -> dict[tuple[str, int], float]:
    """`S_pred + lambda_risk * S_risk_raw` on the rank-normalized scores."""
    return {key: pred_rank[key] + lambda_risk * risk_raw[key] for key in pred_rank}


def prune_weighted_risk_taylor(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Weighted-sum predictive + risk Taylor pruning under the shared parameter-matched budget."""
    config = {**DEFAULTS, **{key: value for key, value in context.method_config.items() if value is not None}}
    lambda_risk = float(config['lambda_risk'])
    if lambda_risk < 0.0:
        raise ValueError(f'{METHOD_NAME} requires lambda_risk >= 0; got {lambda_risk}.')

    groups = _discover(model, context)
    components = risk_aware_component_ranks(model, groups, context, config)
    pred_rank, risk_raw = components['pred_rank'], components['risk_raw']
    final_scores = weighted_risk_scores(pred_rank, risk_raw, lambda_risk)

    # Diagnostics against baseline Taylor (squared transform), recomputed on
    # the same groups/batches -- computed before any masking.
    keep_one = bool(context.method_config.get('keep_at_least_one_group_per_module', True))
    taylor_scores = taylor_group_scores(model, groups, context)
    taylor_selected = _selected_keys(groups, taylor_scores, pruning_rate, keep_one)
    weighted_selected = _selected_keys(groups, final_scores, pruning_rate, keep_one)

    outcome = _prune_by_scores(model, pruning_rate, context, METHOD_NAME, final_scores, groups)

    reporting = {
        'calibration_batches': len(context.calibration_batches),
        'volatility_window': int(config['volatility_window']),
        'stress_percentile': float(config['stress_percentile']),
        'downside_quantile': float(config['downside_quantile']),
        'lambda_stress': float(config['lambda_stress']),
        'lambda_downside': float(config['lambda_downside']),
        'lambda_risk': lambda_risk,
        'use_stress': bool(config['use_stress']),
        'use_downside_tail': bool(config['use_downside_tail']),
        'use_pnl_downside': bool(config['use_pnl_downside']),
        'k_position': float(config['k_position']),
        'aggregation': 'weighted_sum_pred_plus_lambda_risk',
        'stress_fraction': round(components['stress_fraction'], 6),
        'downside_fraction': round(components['downside_fraction'], 6),
        'score_normalization': 'rank',
        'score_type': 'weighted_risk_abs_weight_times_gradient',
        'pred_risk_spearman': round(_spearman(pred_rank, risk_raw), 6),
        'taylor_jaccard_overlap': round(_jaccard(taylor_selected, weighted_selected), 6),
        'taylor_score_spearman': round(_spearman(taylor_scores, final_scores), 6),
    }
    outcome.details.update(
        {
            'reporting': reporting,
            'stress_threshold': components['stress_threshold'],
            'downside_threshold': components['downside_threshold'],
            'calibration_samples': components['calibration_samples'],
            'risk_components': sorted(components['risk_ranks']),
        }
    )

    budget = outcome.budget
    print(
        f'[{METHOD_NAME}] {context.dataset}/{context.model_display}: lambda_risk={lambda_risk:g}, '
        f'calibration_batches={reporting["calibration_batches"]} '
        f'(samples={components["calibration_samples"]}), components={sorted(components["risk_ranks"])}, '
        f'pred_risk_spearman={reporting["pred_risk_spearman"]:.4f}, '
        f'taylor_jaccard_overlap={reporting["taylor_jaccard_overlap"]:.4f}, '
        f'prunable_groups={budget.total_group_count}, '
        f'achieved_parameter_sparsity={budget.achieved_parameter_sparsity:.4f}, '
        f'budget_error_fraction={budget.budget_error_fraction:.5f}'
    )
    max_overshoot = float(config.get('max_budget_overshoot_fraction', 0.02))
    if math.isfinite(budget.budget_error_fraction) and abs(budget.budget_error_fraction) > max_overshoot:
        print(
            f'[{METHOD_NAME}] WARNING: |budget_error_fraction|='
            f'{abs(budget.budget_error_fraction):.5f} exceeds '
            f'max_budget_overshoot_fraction={max_overshoot}.'
        )
    return outcome

