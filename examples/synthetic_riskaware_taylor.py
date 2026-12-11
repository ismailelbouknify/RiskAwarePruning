#!/usr/bin/env python
"""Self-contained RiskAwareTaylor example on synthetic return series (CPU, under a minute).

No market data, TSLib checkout, or saved checkpoint is needed. The script:

1. simulates a regime-switching return series (calm and high-volatility regimes);
2. trains a small Conv1d + LSTM + MLP forecaster on the chronological train split;
3. prunes copies of the same dense model with Random, Magnitude, LAMP, Taylor and
   RiskAwareTaylor under the shared parameter-matched budget, using
   validation-split calibration batches only;
4. reports test-split MSE, directional accuracy, Sortino ratio and maximum drawdown;
5. physically realizes the RiskAwareTaylor mask and checks the outputs are unchanged.

The numbers are illustrative only; they are not results from the paper.

Example:
    python examples/synthetic_riskaware_taylor.py --pruning_rate 0.3
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from riskaware_pruning import MAIN_METHODS, discover_prunable_groups, prune_model, realize_physical  # noqa: E402
from riskaware_pruning.pruning.physical import max_output_difference, selected_groups_from_mask  # noqa: E402
from riskaware_pruning.training.metrics import count_parameters, financial_metrics, mse  # noqa: E402


class TinyForecaster(nn.Module):
    """Conv1d -> LSTM -> MLP head, called as `model(batch)` with `batch['x']` of shape [B, L, F]."""

    def __init__(self, features: int, hidden: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv1d(features, hidden, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = torch.relu(self.conv(batch['x'].transpose(1, 2))).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(torch.relu(self.fc(h[:, -1])))


def simulate_returns(length: int, seed: int) -> torch.Tensor:
    """Daily log returns with persistent calm / stressed volatility regimes and mild momentum."""
    g = torch.Generator().manual_seed(seed)
    returns = torch.zeros(length)
    stressed = False
    for t in range(1, length):
        if torch.rand(1, generator=g).item() < (0.03 if stressed else 0.01):
            stressed = not stressed
        sigma = 0.025 if stressed else 0.008
        drift = -0.002 if stressed else 0.0005
        returns[t] = drift + 0.1 * returns[t - 1] + sigma * torch.randn(1, generator=g).item()
    return returns


def make_windows(returns: torch.Tensor, lookback: int, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Features: return, |return|, 5-day mean; target: next `horizon`-day cumulative log return."""
    abs_ret = returns.abs()
    mean5 = torch.nn.functional.avg_pool1d(returns.view(1, 1, -1), 5, stride=1, padding=2).view(-1)
    features = torch.stack([returns, abs_ret, mean5], dim=1) * 10.0
    xs, ys = [], []
    for end in range(lookback, len(returns) - horizon):
        xs.append(features[end - lookback:end])
        ys.append(returns[end:end + horizon].sum().view(1))
    return torch.stack(xs), torch.stack(ys)


def batches(x: torch.Tensor, y: torch.Tensor, batch_size: int) -> list[dict[str, torch.Tensor]]:
    return [{'x': x[i:i + batch_size], 'y': y[i:i + batch_size]} for i in range(0, len(x), batch_size)]


@torch.no_grad()
def evaluate(model: nn.Module, test: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    model.eval()
    prediction = torch.cat([model(b) for b in test])
    target = torch.cat([b['y'] for b in test])
    fin = financial_metrics(prediction, target)
    return {
        'mse': mse(prediction, target),
        'directional_accuracy': fin['directional_accuracy'],
        'sortino': fin['strategy_sortino_ratio'],
        'max_drawdown': fin['strategy_max_drawdown'],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pruning_rate', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--length', type=int, default=2500, help='Number of simulated daily returns.')
    parser.add_argument('--calibration_batches', type=int, default=32)
    parser.add_argument('--num_threads', type=int, default=1, help='Torch CPU threads (tiny models run fastest on 1).')
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    x, y = make_windows(simulate_returns(args.length, args.seed), lookback=30, horizon=5)
    n = len(x)
    train_end, val_end = int(0.7 * n), int(0.85 * n)
    train = batches(x[:train_end], y[:train_end], 32)
    val = batches(x[train_end:val_end], y[train_end:val_end], 32)
    test = batches(x[val_end:], y[val_end:], 32)

    dense = TinyForecaster(features=x.shape[-1])
    optimizer = torch.optim.Adam(dense.parameters(), lr=1e-3)
    for _ in range(args.epochs):
        dense.train()
        for i in torch.randperm(len(train)).tolist():
            optimizer.zero_grad()
            nn.functional.mse_loss(dense(train[i]), train[i]['y']).backward()
            optimizer.step()
    dense.eval()

    calibration = val[:args.calibration_batches]  # validation split only, never test
    results = {'Dense': (evaluate(dense, test), count_parameters(dense), 0.0)}
    pruned_models = {}
    for method in MAIN_METHODS:
        model = copy.deepcopy(dense)
        outcome = prune_model(
            model, method, args.pruning_rate, calibration_batches=calibration, seed=args.seed, dataset='synthetic'
        )
        pruned_models[method] = outcome.model
        results[method] = (evaluate(outcome.model, test), outcome.parameters_after, outcome.budget.achieved_parameter_sparsity)

    print(f'\nTest split, pruning_rate={args.pruning_rate} (masking; parameter-matched budget)')
    print(f"{'method':<16}{'MSE':>12}{'DirAcc':>9}{'Sortino':>10}{'MaxDD':>9}{'sparsity':>10}")
    for method, (metrics, _, achieved) in results.items():
        print(
            f"{method:<16}{metrics['mse']:>12.6g}{metrics['directional_accuracy']:>9.3f}"
            f"{metrics['sortino']:>10.3f}{metrics['max_drawdown']:>9.3f}{achieved:>10.3f}"
        )

    groups = discover_prunable_groups(dense)
    selected = selected_groups_from_mask(dense, pruned_models['RiskAwareTaylor'], groups)
    physical = realize_physical(pruned_models['RiskAwareTaylor'], groups, selected)
    difference = max_output_difference(pruned_models['RiskAwareTaylor'], physical, test, seed=args.seed)
    print(
        f'\nPhysical realization of the RiskAwareTaylor mask: {count_parameters(dense)} -> '
        f'{count_parameters(physical)} parameters, max |masked - physical| output difference = {difference:.3g}'
    )
    return 0 if difference < 1e-5 else 1


if __name__ == '__main__':
    raise SystemExit(main())
