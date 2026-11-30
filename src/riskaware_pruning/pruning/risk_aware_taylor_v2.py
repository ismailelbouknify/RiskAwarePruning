"""RiskAwareTaylorV2: protective risk-aware Taylor pruning.

ABLATION / EXPERIMENTAL ONLY. V2 is superseded by the final proposed method
registered as `RiskAwareTaylor` (the unique-risk protective method in
`riskaware_pruning.pruning.risk_aware_taylor_v3`): V2's raw risk ranks track predictive
Taylor too closely (`pred_risk_spearman` ~0.95). The V2 variants stay
registered for ablation studies and are excluded from the main report tables.

V1 (`riskaware_pruning.pruning.risk_aware_taylor`) blends predictive/stress/downside Taylor
scores with a weighted average, which can dilute a group that is critical for
exactly one risk dimension. V2 is protective instead: a group is kept if it is
important for *either* predictive MSE *or* any financial risk signal.

For every structured group g, four first-order Taylor importances
`I(g) = sum_i |theta_i * grad_i|` are computed from the same calibration
batches (validation split only; pruning scores never see test data), each
under a different loss:

- predictive: plain MSE (same loss as baseline Taylor);
- stress: stress-weighted MSE `mean((1 + lambda_stress * stress_t) * err_t^2)`
  where `stress_t = 1` when the rolling volatility of the calibration target
  (window `volatility_window`) is at or above its `stress_percentile`
  percentile;
- downside tail: downside-weighted MSE `mean((1 + lambda_downside *
  downside_t) * err_t^2)` where `downside_t = 1` when `y_t` is at or below the
  `downside_quantile` quantile of the calibration targets (the worst returns,
  not every negative return, so tiny noisy negatives don't count);
- PnL downside: a differentiable trading proxy `mean(relu(-pnl_t)^2)` with
  `pnl_t = tanh(k_position * y_hat_t) * y_t`.

Each importance is rank-normalized to [0, 1] across groups (1 = most
important). With `S_risk = max(S_stress, S_downside, S_pnl_downside)` over the
enabled components, the default protective aggregation is

    S_final(g) = max(S_pred(g), lambda_risk * S_risk(g))

so the lowest-scoring groups — unimportant for prediction *and* for every risk
signal — are pruned first. Ablation aggregations `weighted_sum`
(`alpha * S_pred + (1 - alpha) * mean(risk components)`) and
`pred_plus_risk_max` (`alpha * S_pred + (1 - alpha) * S_risk`) are supported
through config, and each risk component can be disabled via `use_stress`,
`use_downside_tail`, `use_pnl_downside` (or the registered
`RiskAwareTaylorV2-*Only` / `-Full` method variants).

Selection reuses the exact parameter-matched budget shared by
Random/Magnitude/LAMP/Taylor/RiskAwareTaylor, so the comparison is
budget-fair. Masking only: weights are zeroed in place and no structural
compression is claimed. Baseline Taylor scores/selection are recomputed on the
same calibration batches purely for diagnostics (Jaccard overlap, score
correlations, protection attribution) proving V2 selects differently.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import nn

from riskaware_pruning.pruning.groups import PrunableGroup, select_groups_parameter_matched
from riskaware_pruning.pruning.methods import (
    PruningContext,
    PruningOutcome,
    _discover,
    _group_key,
    _prune_by_scores,
    taylor_group_scores,
)
from riskaware_pruning.pruning.risk_aware_taylor import (
    _per_sample_target_series,
    _rank_normalize,
    _stress_mask,
)

METHOD_NAME = 'RiskAwareTaylorV2'

AGGREGATIONS = ('protective_max', 'weighted_sum', 'pred_plus_risk_max')

DEFAULTS: dict[str, float | int | bool | str] = {
    'aggregation': 'protective_max',
    'alpha': 0.5,  # only used by the weighted_sum / pred_plus_risk_max ablations
    'volatility_window': 20,
    'stress_percentile': 80,
    'lambda_stress': 2.0,
    'downside_quantile': 0.20,
    'lambda_downside': 2.0,
    'k_position': 25.0,
    'lambda_risk': 1.0,
    'use_stress': True,
    'use_downside_tail': True,
    'use_pnl_downside': True,
}

#: Ablation variants: registered method name -> forced component flags.
VARIANT_FLAG_OVERRIDES: dict[str, dict[str, bool]] = {
    'RiskAwareTaylorV2': {},
    'RiskAwareTaylorV2-Full': {'use_stress': True, 'use_downside_tail': True, 'use_pnl_downside': True},
    'RiskAwareTaylorV2-StressOnly': {'use_stress': True, 'use_downside_tail': False, 'use_pnl_downside': False},
    'RiskAwareTaylorV2-DownsideOnly': {'use_stress': False, 'use_downside_tail': True, 'use_pnl_downside': False},
    'RiskAwareTaylorV2-PnLOnly': {'use_stress': False, 'use_downside_tail': False, 'use_pnl_downside': True},
}


def _downside_tail_mask(series: torch.Tensor, quantile: float) -> tuple[torch.Tensor, float]:
    """1 where the calibration target is in its worst `quantile` tail."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f'{METHOD_NAME} requires 0 < downside_quantile < 1; got {quantile}.')
    threshold = float(torch.quantile(series, float(quantile)))
    return (series <= threshold).to(series.dtype), threshold


def _pnl_downside_loss(prediction: torch.Tensor, target: torch.Tensor, k_position: float) -> torch.Tensor:
    """Differentiable downside-PnL proxy: mean(relu(-tanh(k * y_hat) * y)^2)."""
    pnl = torch.tanh(float(k_position) * prediction) * target
    return torch.relu(-pnl).pow(2).mean()


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return math.nan
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0.0 or var_y == 0.0:
        return math.nan
    return cov / math.sqrt(var_x * var_y)


def _spearman(a: dict[tuple[str, int], float], b: dict[tuple[str, int], float]) -> float:
    """Spearman correlation: Pearson on tie-aware [0, 1] ranks."""
    ranks_a = _rank_normalize(a)
    ranks_b = _rank_normalize(b)
    keys = sorted(ranks_a)
    return _pearson([ranks_a[key] for key in keys], [ranks_b[key] for key in keys])


def _jaccard(a: set[tuple[str, int]], b: set[tuple[str, int]]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else math.nan


def _selected_keys(
    groups: list[PrunableGroup],
    scores: dict[tuple[str, int], float],
    pruning_rate: float,
    keep_one: bool,
) -> set[tuple[str, int]]:
    selected, _ = select_groups_parameter_matched(groups, scores, pruning_rate, keep_one_group_per_module=keep_one)
    return {_group_key(group) for group in selected}


def prune_risk_aware_taylor_v2(
    model: nn.Module,
    pruning_rate: float,
    context: PruningContext,
    variant: str = METHOD_NAME,
) -> PruningOutcome:
    """Protective risk-aware Taylor pruning under the shared parameter-matched budget."""
    config = {**DEFAULTS, **{key: value for key, value in context.method_config.items() if value is not None}}
    config.update(VARIANT_FLAG_OVERRIDES[variant])

    aggregation = str(config['aggregation'])
    if aggregation not in AGGREGATIONS:
        raise ValueError(f'{variant} aggregation must be one of {AGGREGATIONS}; got {aggregation!r}.')
    alpha = float(config['alpha'])
    if aggregation != 'protective_max' and not 0.0 <= alpha <= 1.0:
        raise ValueError(f'{variant} requires 0 <= alpha <= 1 for aggregation {aggregation!r}; got {alpha}.')
    window = int(config['volatility_window'])
    percentile = float(config['stress_percentile'])
    lambda_stress = float(config['lambda_stress'])
    downside_quantile = float(config['downside_quantile'])
    lambda_downside = float(config['lambda_downside'])
    k_position = float(config['k_position'])
    lambda_risk = float(config['lambda_risk'])
    use_stress = bool(config['use_stress'])
    use_downside = bool(config['use_downside_tail'])
    use_pnl = bool(config['use_pnl_downside'])
    if not (use_stress or use_downside or use_pnl):
        raise ValueError(f'{variant} requires at least one enabled risk component.')
    if not context.calibration_batches:
        raise ValueError(
            f'{variant} requires calibration batches; the pipeline must pass '
            'PruningContext.calibration_batches (see configs/pruning/ablations/risk_aware_taylor_v2.yaml).'
        )

    groups = _discover(model, context)
    per_batch_targets, series = _per_sample_target_series(model, context.calibration_batches)
    stress, stress_threshold = _stress_mask(series, window, percentile)
    downside, downside_threshold = _downside_tail_mask(series, downside_quantile)
    batch_sizes = [int(target.shape[0]) for target in per_batch_targets]

    # Predictive component (always on) and every enabled risk component, each
    # rank-normalized to [0, 1] across groups (1 = most important).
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
                f'[{variant}] WARNING: PnL-downside loss is zero on every calibration batch '
                '(no losing positions); the PnL component contributes nothing.'
            )
        risk_ranks['pnl_downside'] = _rank_normalize(pnl_scores)

    risk_rank = {key: max(ranks[key] for ranks in risk_ranks.values()) for key in pred_rank}
    if aggregation == 'protective_max':
        final_scores = {key: max(pred_rank[key], lambda_risk * risk_rank[key]) for key in pred_rank}
    elif aggregation == 'pred_plus_risk_max':
        final_scores = {key: alpha * pred_rank[key] + (1.0 - alpha) * risk_rank[key] for key in pred_rank}
    else:  # weighted_sum
        final_scores = {
            key: alpha * pred_rank[key]
            + (1.0 - alpha) * sum(ranks[key] for ranks in risk_ranks.values()) / len(risk_ranks)
            for key in pred_rank
        }

    # Diagnostics against baseline Taylor (same groups, same calibration
    # batches, baseline squared transform) — computed before any masking.
    keep_one = bool(context.method_config.get('keep_at_least_one_group_per_module', True))
    taylor_scores = taylor_group_scores(model, groups, context)
    taylor_selected = _selected_keys(groups, taylor_scores, pruning_rate, keep_one)
    v2_selected = _selected_keys(groups, final_scores, pruning_rate, keep_one)
    kept = set(pred_rank) - v2_selected
    risk_dominant_kept = sum(1 for key in kept if lambda_risk * risk_rank[key] > pred_rank[key])

    outcome = _prune_by_scores(model, pruning_rate, context, variant, final_scores, groups)

    reporting = {
        'calibration_batches': len(context.calibration_batches),
        'stress_fraction': round(float(stress.mean()), 6),
        'downside_fraction': round(float(downside.mean()), 6),
        'lambda_stress': lambda_stress,
        'lambda_downside': lambda_downside,
        'lambda_risk': lambda_risk,
        'volatility_window': window,
        'stress_percentile': percentile,
        'downside_quantile': downside_quantile,
        'aggregation': aggregation,
        'score_normalization': str(config.get('score_normalization', 'rank')),
        'score_type': str(config.get('score_type', 'abs_weight_times_gradient')),
        'use_stress': use_stress,
        'use_downside_tail': use_downside,
        'use_pnl_downside': use_pnl,
        'k_position': k_position,
        'alpha': alpha if aggregation != 'protective_max' else None,
        'taylor_jaccard_overlap': round(_jaccard(taylor_selected, v2_selected), 6),
        'taylor_score_spearman': round(_spearman(taylor_scores, final_scores), 6),
        'pred_risk_spearman': round(_spearman(pred_rank, risk_rank), 6),
        'protected_mainly_by_risk': risk_dominant_kept,
        'protected_mainly_by_pred': len(kept) - risk_dominant_kept,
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
        f'aggregation={aggregation}, components={sorted(risk_ranks)}, '
        f'stress_fraction={reporting["stress_fraction"]:.3f}, '
        f'downside_fraction={reporting["downside_fraction"]:.3f}, '
        f'taylor_jaccard_overlap={reporting["taylor_jaccard_overlap"]:.4f}, '
        f'taylor_score_spearman={reporting["taylor_score_spearman"]:.4f}, '
        f'pred_risk_spearman={reporting["pred_risk_spearman"]:.4f}, '
        f'protected_mainly_by_risk={risk_dominant_kept}, '
        f'protected_mainly_by_pred={len(kept) - risk_dominant_kept}, '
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
    method = functools.partial(prune_risk_aware_taylor_v2, variant=variant)
    functools.update_wrapper(method, prune_risk_aware_taylor_v2)
    return method


#: Registered method name -> pruning callable, for every V2 variant.
RISK_AWARE_TAYLOR_V2_METHODS = {variant: _make_variant(variant) for variant in VARIANT_FLAG_OVERRIDES}
