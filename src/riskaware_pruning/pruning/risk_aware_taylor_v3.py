"""RiskAwareTaylor: unique-risk protective Taylor pruning (the final proposed
method for the paper; historically developed as RiskAwareTaylorV3).

The V2 ablation (`riskaware_pruning.pruning.risk_aware_taylor_v2`) protects a group when it
is important for predictive MSE *or* any raw financial-risk signal, but its
risk scores are built from losses that all contain the squared error term, so
they rank groups almost identically to predictive Taylor
(`pred_risk_spearman` is very high) and V2 selections stay too close to
Taylor's. This method keeps the protective rule but protects only the risk
importance that Taylor does *not* already capture.

Per structured group g, on the same calibration batches as V2 (validation
split only; pruning scores never see test data):

1. `S_pred(g)`: rank-normalized predictive Taylor importance
   `sum_i |theta_i * grad_i|` under plain MSE.
2. `S_stress`, `S_downside`, `S_pnl`: the same rank-normalized risk Taylor
   importances as V2 (stress-weighted MSE, downside-tail-weighted MSE,
   differentiable downside-PnL proxy), per the `use_*` flags.
3. `S_risk_raw(g) = max(S_stress, S_downside, S_pnl)` over enabled components.
4. Unique risk via a positive rank-excess transformation of the risk score
   relative to the predictive score (config key `orthogonalization`, kept for
   compatibility with stored configs; no orthogonal projection is involved):
   - `difference` (default): `S_unique_risk(g) = max(0, S_risk_raw(g) - S_pred(g))`
   - `residual`: OLS fit `S_risk_raw = a * S_pred + b` across groups, then
     `S_unique_risk(g) = max(0, residual(g))`.
   `S_unique_risk` is rank-normalized again into `S_unique_risk_norm`, except
   that groups with exactly zero unique risk stay at 0 (the tied zero block —
   typically large — would otherwise share a mid-low mean rank and spuriously
   protect groups with no unique risk signal at all).
5. Protective final score (never a weighted average):

       S_final(g) = max(S_pred(g), lambda_unique_risk * S_unique_risk_norm(g))

Low `S_final` groups — unimportant for prediction *and* carrying no unique
risk information — are pruned first under the exact parameter-matched budget
shared by Random/Magnitude/LAMP/Taylor/RiskAwareTaylor/RiskAwareTaylorV2.
Masking only: weights are zeroed in place and no structural compression is
claimed.

Diagnostics recompute the baseline Taylor selection on the same calibration
batches purely for comparison: `taylor_riskaware_jaccard`,
`pred_risk_spearman` (S_pred vs S_risk_raw) and `pred_unique_risk_spearman`
(S_pred vs S_unique_risk_norm). The whole point of the method is that the
second correlation is much lower than the first. Component ablations are
available via the `use_*` flags or the registered `RiskAwareTaylor-*Only` /
`-Full` variants.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import nn

from riskaware_pruning.pruning.methods import (
    PruningContext,
    PruningOutcome,
    _discover,
    _prune_by_scores,
    taylor_group_scores,
)
from riskaware_pruning.pruning.risk_aware_taylor import (
    _per_sample_target_series,
    _rank_normalize,
    _stress_mask,
)
from riskaware_pruning.pruning.risk_aware_taylor_v2 import (
    _downside_tail_mask,
    _jaccard,
    _pnl_downside_loss,
    _selected_keys,
    _spearman,
)

METHOD_NAME = 'RiskAwareTaylor'

AGGREGATIONS = ('protective_unique_risk_max',)
ORTHOGONALIZATIONS = ('difference', 'residual')

DEFAULTS: dict[str, float | int | bool | str] = {
    'aggregation': 'protective_unique_risk_max',
    'orthogonalization': 'difference',
    'volatility_window': 20,
    'stress_percentile': 80,
    'lambda_stress': 2.0,
    'downside_quantile': 0.20,
    'lambda_downside': 2.0,
    'k_position': 25.0,
    'lambda_unique_risk': 1.0,
    'use_stress': True,
    'use_downside_tail': True,
    'use_pnl_downside': True,
    # 'standardized' (default, as in the paper): the PnL proxy uses model-space
    # (train-standardized) predictions/targets. 'original': both are mapped back
    # to raw 5-day log returns with the train-fitted inverse transform first.
    'pnl_return_scale': 'standardized',
}

PNL_RETURN_SCALES = ('standardized', 'original')

#: Ablation variants: registered method name -> forced config overrides.
VARIANT_FLAG_OVERRIDES: dict[str, dict[str, bool | float | str]] = {
    'RiskAwareTaylor': {},
    'RiskAwareTaylor-Full': {'use_stress': True, 'use_downside_tail': True, 'use_pnl_downside': True},
    'RiskAwareTaylor-StressOnly': {'use_stress': True, 'use_downside_tail': False, 'use_pnl_downside': False},
    'RiskAwareTaylor-DownsideOnly': {'use_stress': False, 'use_downside_tail': True, 'use_pnl_downside': False},
    'RiskAwareTaylor-PnLOnly': {'use_stress': False, 'use_downside_tail': False, 'use_pnl_downside': True},
}

#: IJF-revision robustness variants: one hyperparameter changed from the
#: final method's config (downside tail quantile 0.20, k_position 25,
#: standardized PnL); fixed a priori, never selected on test data.
ROBUSTNESS_OVERRIDES: dict[str, dict[str, bool | float | str]] = {
    'RiskAwareTaylor-DQ0.05': {'downside_quantile': 0.05},
    'RiskAwareTaylor-DQ0.10': {'downside_quantile': 0.10},
    'RiskAwareTaylor-DQ0.30': {'downside_quantile': 0.30},
    'RiskAwareTaylor-K5': {'k_position': 5.0},
    'RiskAwareTaylor-K10': {'k_position': 10.0},
    'RiskAwareTaylor-K50': {'k_position': 50.0},
    'RiskAwareTaylor-K100': {'k_position': 100.0},
    'RiskAwareTaylor-RawPnL': {'pnl_return_scale': 'original'},
}
VARIANT_FLAG_OVERRIDES.update(ROBUSTNESS_OVERRIDES)


def _original_scale_pnl_loss(
    prediction: torch.Tensor, target: torch.Tensor, k_position: float, std: float, mean_offset: float
) -> torch.Tensor:
    """PnL proxy on raw returns: model space -> raw via the train-fitted affine map."""
    return _pnl_downside_loss(prediction * std + mean_offset, target * std + mean_offset, k_position)


def _zero_floor_rank_normalize(scores: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    """Rank-normalize to [0, 1], but keep exactly-zero scores at exactly 0."""
    ranks = _rank_normalize(scores)
    return {key: 0.0 if scores[key] == 0.0 else rank for key, rank in ranks.items()}


def _difference_unique_risk(
    pred_rank: dict[tuple[str, int], float],
    risk_rank: dict[tuple[str, int], float],
) -> dict[tuple[str, int], float]:
    """`max(0, S_risk_raw - S_pred)`: risk importance in excess of predictive."""
    return {key: max(0.0, risk_rank[key] - pred_rank[key]) for key in pred_rank}


def _residual_unique_risk(
    pred_rank: dict[tuple[str, int], float],
    risk_rank: dict[tuple[str, int], float],
) -> dict[tuple[str, int], float]:
    """Positive OLS residual of `S_risk_raw = a * S_pred + b` across groups."""
    keys = sorted(pred_rank)
    n = len(keys)
    mean_x = sum(pred_rank[key] for key in keys) / n
    mean_y = sum(risk_rank[key] for key in keys) / n
    var_x = sum((pred_rank[key] - mean_x) ** 2 for key in keys)
    slope = (
        sum((pred_rank[key] - mean_x) * (risk_rank[key] - mean_y) for key in keys) / var_x
        if var_x > 0.0
        else 0.0
    )
    intercept = mean_y - slope * mean_x
    return {key: max(0.0, risk_rank[key] - (slope * pred_rank[key] + intercept)) for key in keys}


def prune_risk_aware_taylor_v3(
    model: nn.Module,
    pruning_rate: float,
    context: PruningContext,
    variant: str = METHOD_NAME,
) -> PruningOutcome:
    """Unique-risk protective Taylor pruning under the shared parameter-matched budget."""
    config = {**DEFAULTS, **{key: value for key, value in context.method_config.items() if value is not None}}
    config.update(VARIANT_FLAG_OVERRIDES[variant])

    aggregation = str(config['aggregation'])
    if aggregation not in AGGREGATIONS:
        raise ValueError(f'{variant} aggregation must be one of {AGGREGATIONS}; got {aggregation!r}.')
    orthogonalization = str(config['orthogonalization'])
    if orthogonalization not in ORTHOGONALIZATIONS:
        raise ValueError(
            f'{variant} orthogonalization must be one of {ORTHOGONALIZATIONS}; got {orthogonalization!r}.'
        )
    window = int(config['volatility_window'])
    percentile = float(config['stress_percentile'])
    lambda_stress = float(config['lambda_stress'])
    downside_quantile = float(config['downside_quantile'])
    lambda_downside = float(config['lambda_downside'])
    k_position = float(config['k_position'])
    lambda_unique_risk = float(config['lambda_unique_risk'])
    if lambda_unique_risk < 0.0:
        raise ValueError(f'{variant} requires lambda_unique_risk >= 0; got {lambda_unique_risk}.')
    use_stress = bool(config['use_stress'])
    use_downside = bool(config['use_downside_tail'])
    use_pnl = bool(config['use_pnl_downside'])
    if not (use_stress or use_downside or use_pnl):
        raise ValueError(f'{variant} requires at least one enabled risk component.')
    if not context.calibration_batches:
        raise ValueError(
            f'{variant} requires calibration batches; the pipeline must pass '
            'PruningContext.calibration_batches (see configs/pruning/risk_aware_taylor.yaml).'
        )

    groups = _discover(model, context)
    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, stress_threshold = _stress_mask(series, window, percentile)
    downside, downside_threshold = _downside_tail_mask(series, downside_quantile)
    batch_sizes = [int(target.shape[0]) for target in per_batch_targets]

    # Predictive component (always on) and every enabled risk component, each
    # rank-normalized to [0, 1] across groups (1 = most important) — identical
    # to V2 up to this point.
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
    pnl_return_scale = str(config.get('pnl_return_scale', 'standardized'))
    if pnl_return_scale not in PNL_RETURN_SCALES:
        raise ValueError(f'{variant} pnl_return_scale must be one of {PNL_RETURN_SCALES}; got {pnl_return_scale!r}.')
    if use_pnl:
        pnl_loss = functools.partial(_pnl_downside_loss, k_position=k_position)
        if pnl_return_scale == 'original':
            transform = context.target_inverse_transform
            if not transform or not transform.get('applied'):
                raise ValueError(f'{variant} needs PruningContext.target_inverse_transform for original-return PnL.')
            pnl_loss = functools.partial(
                _original_scale_pnl_loss,
                k_position=k_position,
                std=float(transform['std']),
                mean_offset=float(transform.get('mean_multiplier', 1)) * float(transform['mean']),
            )
        pnl_scores = taylor_group_scores(
            model,
            groups,
            context,
            transform='abs',
            loss_fn=pnl_loss,
            allow_all_zero=True,
        )
        if all(score == 0.0 for score in pnl_scores.values()):
            print(
                f'[{variant}] WARNING: PnL-downside loss is zero on every calibration batch '
                '(no losing positions); the PnL component contributes nothing.'
            )
        risk_ranks['pnl_downside'] = _rank_normalize(pnl_scores)

    # The unique-risk step: keep only the risk importance NOT already captured
    # by the predictive Taylor ranking, then protect by it.
    risk_raw = {key: max(ranks[key] for ranks in risk_ranks.values()) for key in pred_rank}
    if orthogonalization == 'difference':
        unique_risk = _difference_unique_risk(pred_rank, risk_raw)
    else:  # residual
        unique_risk = _residual_unique_risk(pred_rank, risk_raw)
    unique_risk_norm = _zero_floor_rank_normalize(unique_risk)
    final_scores = {
        key: max(pred_rank[key], lambda_unique_risk * unique_risk_norm[key]) for key in pred_rank
    }

    # Diagnostics against baseline Taylor (squared transform), recomputed on
    # the same groups/batches — computed before any masking.
    keep_one = bool(context.method_config.get('keep_at_least_one_group_per_module', True))
    taylor_scores = taylor_group_scores(model, groups, context)
    taylor_selected = _selected_keys(groups, taylor_scores, pruning_rate, keep_one)
    riskaware_selected = _selected_keys(groups, final_scores, pruning_rate, keep_one)
    risk_protected = sum(1 for key in pred_rank if lambda_unique_risk * unique_risk_norm[key] > pred_rank[key])

    outcome = _prune_by_scores(model, pruning_rate, context, variant, final_scores, groups)

    reporting = {
        'calibration_batches': len(context.calibration_batches),
        'volatility_window': window,
        'stress_percentile': percentile,
        'downside_quantile': downside_quantile,
        'lambda_stress': lambda_stress,
        'lambda_downside': lambda_downside,
        'lambda_unique_risk': lambda_unique_risk,
        'use_stress': use_stress,
        'use_downside_tail': use_downside,
        'use_pnl_downside': use_pnl,
        'k_position': k_position,
        'pnl_return_scale': pnl_return_scale,
        'aggregation': aggregation,
        'orthogonalization': orthogonalization,
        'stress_fraction': round(float(stress.mean()), 6),
        'downside_fraction': round(float(downside.mean()), 6),
        'score_normalization': str(config.get('score_normalization', 'rank')),
        'score_type': str(config.get('score_type', 'unique_risk_aware_abs_weight_times_gradient')),
        'pred_risk_spearman': round(_spearman(pred_rank, risk_raw), 6),
        'pred_unique_risk_spearman': round(_spearman(pred_rank, unique_risk_norm), 6),
        'taylor_riskaware_jaccard': round(_jaccard(taylor_selected, riskaware_selected), 6),
        'risk_protected_group_count': risk_protected,
        'predictive_protected_group_count': len(pred_rank) - risk_protected,
    }
    outcome.details.update(
        {
            'reporting': reporting,
            'stress_threshold': stress_threshold,
            'downside_threshold': downside_threshold,
            'calibration_samples': int(series.numel()),
            'risk_components': sorted(risk_ranks),
        }
    )

    budget = outcome.budget
    print(
        f'[{variant}] {context.dataset}/{context.model_display}: '
        f'calibration_batches={reporting["calibration_batches"]} (samples={int(series.numel())}), '
        f'orthogonalization={orthogonalization}, components={sorted(risk_ranks)}, '
        f'stress_fraction={reporting["stress_fraction"]:.3f}, '
        f'downside_fraction={reporting["downside_fraction"]:.3f}, '
        f'pred_risk_spearman={reporting["pred_risk_spearman"]:.4f}, '
        f'pred_unique_risk_spearman={reporting["pred_unique_risk_spearman"]:.4f}, '
        f'taylor_riskaware_jaccard={reporting["taylor_riskaware_jaccard"]:.4f}, '
        f'risk_protected_group_count={risk_protected}, '
        f'predictive_protected_group_count={len(pred_rank) - risk_protected}, '
        f'prunable_groups={budget.total_group_count}, '
        f'target_parameter_budget={budget.target_parameter_budget}, '
        f'selected_parameter_budget={budget.selected_parameter_budget}, '
        f'achieved_parameter_sparsity={budget.achieved_parameter_sparsity:.4f}, '
        f'budget_error_fraction={budget.budget_error_fraction:.5f}'
    )
    max_overshoot = float(config.get('max_budget_overshoot_fraction', 0.02))
    if math.isfinite(budget.budget_error_fraction) and abs(budget.budget_error_fraction) > max_overshoot:
        print(
            f'[{variant}] WARNING: |budget_error_fraction|='
            f'{abs(budget.budget_error_fraction):.5f} exceeds '
            f'max_budget_overshoot_fraction={max_overshoot}.'
        )
    return outcome


def _make_variant(variant: str):
    method = functools.partial(prune_risk_aware_taylor_v3, variant=variant)
    functools.update_wrapper(method, prune_risk_aware_taylor_v3)
    return method


#: Registered method name -> pruning callable, for the final method + variants.
RISK_AWARE_TAYLOR_METHODS = {variant: _make_variant(variant) for variant in VARIANT_FLAG_OVERRIDES}
