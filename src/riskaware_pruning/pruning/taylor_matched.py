"""Taylor-Matched: the predictive term of RiskAwareTaylor alone (matched baseline).

The stored `Taylor` baseline differs from `RiskAwareTaylor` in more than the
risk terms: it uses 8 calibration batches (`configs/pruning/taylor.yaml`) and
the squared first-order term `sum((theta * grad)^2)`, while RiskAwareTaylor
uses 32 batches and `sum(|theta * grad|)` followed by rank normalization.
`Taylor-Matched` removes every one of those differences so that
`RiskAwareTaylor - Taylor-Matched` isolates the risk-aware contribution:

- same dense checkpoint and pruning groups (`_discover`, same min-groups rule);
- same calibration batches: reads `configs/pruning/risk_aware_taylor.yaml`
  (validation split, first 32 batches, identical loader);
- same importance formulation: `S_pred = rank(sum |theta * grad|)` under plain
  MSE, exactly RiskAwareTaylor's predictive component;
- same parameter-matched budget (`_prune_by_scores`).

Equivalently, it is RiskAwareTaylor with `lambda_unique_risk = 0`
(`max(S_pred, 0 * S_unique) = S_pred`); `tests/test_taylor_matched.py` checks
that identity. Masking only, no fine-tuning.
"""

from __future__ import annotations

from torch import nn

from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome, _discover, _prune_by_scores, taylor_group_scores
from riskaware_pruning.pruning.risk_aware_taylor import _rank_normalize

METHOD_NAME = 'Taylor-Matched'


def prune_taylor_matched(model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome:
    """Rank-normalized abs-Taylor importance on RiskAwareTaylor's calibration batches."""
    if not context.calibration_batches:
        raise ValueError(f'{METHOD_NAME} requires calibration batches (configs/pruning/risk_aware_taylor.yaml).')
    groups = _discover(model, context)
    pred_rank = _rank_normalize(taylor_group_scores(model, groups, context, transform='abs'))
    outcome = _prune_by_scores(model, pruning_rate, context, METHOD_NAME, pred_rank, groups)
    outcome.details['reporting'] = {
        'calibration_batches': len(context.calibration_batches),
        'calibration_samples': sum(int(b['x'].shape[0]) for b in context.calibration_batches),
        'score_type': 'abs_weight_times_gradient',
        'score_normalization': 'rank',
        'matched_to': 'RiskAwareTaylor (predictive component only; lambda_unique_risk = 0)',
    }
    budget = outcome.budget
    print(
        f'[{METHOD_NAME}] {context.dataset}/{context.model_display}: '
        f'calibration_batches={len(context.calibration_batches)}, prunable_groups={budget.total_group_count}, '
        f'selected_parameter_budget={budget.selected_parameter_budget}, '
        f'achieved_parameter_sparsity={budget.achieved_parameter_sparsity:.4f}'
    )
    return outcome
