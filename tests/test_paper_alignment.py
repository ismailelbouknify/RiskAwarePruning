"""Pin the calibration settings verified against the paper's saved artifacts (MANUSCRIPT_ALIGNMENT.md)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from riskaware_pruning.pruning.groups import discover_prunable_groups, select_groups_parameter_matched
from riskaware_pruning.pruning.methods import PruningContext, prune_taylor, taylor_group_scores
from riskaware_pruning.pruning.registry import load_method_config
from riskaware_pruning.pruning.risk_aware_taylor import DEFAULTS

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'pruning'


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.hidden = nn.Linear(4, 12)
        self.head = nn.Linear(12, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(torch.relu(self.hidden(batch['x'])))


def _batches(n: int = 4) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    return [{'x': torch.randn(32, 4, generator=g), 'y': 0.01 * torch.randn(32, 1, generator=g)} for _ in range(n)]


def test_taylor_config_matches_paper_taylor_runs() -> None:
    config = load_method_config('Taylor', CONFIG_DIR)
    assert config['calibration_split'] == 'val'
    assert config['calibration_batches'] == 8


def test_riskawaretaylor_config_matches_recorded_paper_runs() -> None:
    config = load_method_config('RiskAwareTaylor', CONFIG_DIR)
    assert config['calibration_split'] == 'val'
    assert config['calibration_batches'] == 32
    expected = {
        'volatility_window': 20,
        'stress_percentile': 80,
        'lambda_stress': 2.0,
        'downside_quantile': 0.20,
        'lambda_downside': 2.0,
        'k_position': 25.0,
        'lambda_unique_risk': 1.0,
        'orthogonalization': 'difference',
        'aggregation': 'protective_unique_risk_max',
    }
    for key, value in expected.items():
        assert config[key] == value, key
        assert DEFAULTS[key] == value, key


def test_taylor_baseline_uses_squared_first_order_term() -> None:
    model = _Net()
    groups = discover_prunable_groups(model)
    context = PruningContext(dataset='t', model_display='t', model_key='t', seed=0,
                             device=torch.device('cpu'), calibration_batches=_batches())
    squared = taylor_group_scores(model, groups, context, transform='square')
    expected, _ = select_groups_parameter_matched(groups, squared, 0.3)
    outcome = prune_taylor(model, 0.3, context)
    zeroed = {g.group_index for g in groups if g.module_name == 'hidden'
              and bool((model.hidden.weight[g.group_index] == 0).all())}
    assert zeroed == {g.group_index for g in expected if g.module_name == 'hidden'}
    assert outcome.method == 'Taylor'


@pytest.mark.parametrize('transform', ['square', 'abs'])
def test_transforms_are_distinct_aggregations(transform: str) -> None:
    model = _Net()
    groups = discover_prunable_groups(model)
    context = PruningContext(dataset='t', model_display='t', model_key='t', seed=0,
                             device=torch.device('cpu'), calibration_batches=_batches())
    scores = taylor_group_scores(model, groups, context, transform=transform)
    parameters = dict(model.named_parameters())
    model.zero_grad()
    for batch in context.calibration_batches:
        (nn.functional.mse_loss(model(batch), batch['y']) / len(context.calibration_batches)).backward()
    group = groups[0]
    term = torch.cat([(parameters[s.parameter_name][list(s.row_indices)] * parameters[s.parameter_name].grad[list(s.row_indices)]).reshape(-1)
                      for s in group.slices])
    manual = float(term.pow(2).sum() if transform == 'square' else term.abs().sum())
    assert scores[(group.module_name, group.group_index)] == pytest.approx(manual, rel=1e-5)


def test_riskawaretaylor_scores_components_with_absolute_term(monkeypatch: pytest.MonkeyPatch) -> None:
    """Predictive, stress, downside and PnL scores use |θ·g|; only the diagnostic baseline uses (θ·g)²."""
    import riskaware_pruning.pruning.risk_aware_taylor as rat

    calls: list[tuple[str, bool]] = []
    original = rat.taylor_group_scores

    def recording(model, groups, context, sample_weights=None, transform='square', loss_fn=None, allow_all_zero=False):
        calls.append((transform, sample_weights is not None or loss_fn is not None))
        return original(model, groups, context, sample_weights=sample_weights, transform=transform,
                        loss_fn=loss_fn, allow_all_zero=allow_all_zero)

    monkeypatch.setattr(rat, 'taylor_group_scores', recording)
    g = torch.Generator().manual_seed(3)
    batches = [{'x': torch.randn(32, 4, generator=g), 'y': 0.02 * torch.randn(32, 1, generator=g)} for _ in range(3)]
    context = PruningContext(dataset='t', model_display='t', model_key='t', seed=0, device=torch.device('cpu'),
                             method_config={'volatility_window': 5}, calibration_batches=batches)
    rat.prune_risk_aware_taylor(_Net(), 0.3, context)
    # predictive + stress + downside + PnL with |θ·g|, then one diagnostic baseline Taylor with (θ·g)².
    assert [t for t, _ in calls] == ['abs', 'abs', 'abs', 'abs', 'square']
    assert calls[0] == ('abs', False)


def test_taylor_score_is_sum_of_squares_of_theta_times_batch_averaged_gradient() -> None:
    model = _Net()
    batches = _batches(3)
    groups = discover_prunable_groups(model)
    context = PruningContext(dataset='t', model_display='t', model_key='t', seed=0,
                             device=torch.device('cpu'), calibration_batches=batches)
    scores = taylor_group_scores(model, groups, context)
    grads = []
    for batch in batches:
        model.zero_grad()
        nn.functional.mse_loss(model(batch), batch['y']).backward()
        grads.append(model.hidden.weight.grad.clone())
    mean_grad = torch.stack(grads).mean(0)
    for row in range(model.hidden.out_features):
        bias_grad = []
        for batch in batches:
            model.zero_grad()
            nn.functional.mse_loss(model(batch), batch['y']).backward()
            bias_grad.append(model.hidden.bias.grad[row].clone())
        term_w = model.hidden.weight[row].detach() * mean_grad[row]
        term_b = model.hidden.bias[row].detach() * torch.stack(bias_grad).mean()
        manual = float(term_w.pow(2).sum() + term_b.pow(2))  # no square root, no normalization
        assert scores[('hidden', row)] == pytest.approx(manual, rel=1e-4)


def test_squared_and_absolute_rankings_differ_but_l2_norm_matches_squared() -> None:
    squared = {('m', 0): (0.9 ** 2) + (0.0 ** 2), ('m', 1): (0.5 ** 2) + (0.5 ** 2)}   # 0.81 vs 0.50
    absolute = {('m', 0): 0.9 + 0.0, ('m', 1): 0.5 + 0.5}                              # 0.90 vs 1.00
    l2 = {key: value ** 0.5 for key, value in squared.items()}
    order = lambda scores: sorted(scores, key=scores.get)  # noqa: E731
    assert order(squared) != order(absolute)
    assert order(squared) == order(l2)
