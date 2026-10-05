"""Tests for the DepGraph subprocess timeout wrapper.

The model classes live at module level so the spawned worker can unpickle
them by reference (`tests.test_depgraph_timeout.<Class>`).
"""

from __future__ import annotations

import importlib.util
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None
TORCH_PRUNING_AVAILABLE = importlib.util.find_spec('torch_pruning') is not None

if TORCH_AVAILABLE:
    import torch
    from torch import nn

    class HangingModel(nn.Module):
        """Forward never returns, like torch_pruning tracing hangs on Informer."""

        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 16)
            self.out = nn.Linear(16, 1)

        def forward(self, batch):  # noqa: ANN001, ANN201
            while True:
                time.sleep(0.5)

    class PrunableModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 32)
            self.fc2 = nn.Linear(32, 32)
            self.out = nn.Linear(32, 1)

        def forward(self, batch):  # noqa: ANN001, ANN201
            return self.out(torch.relu(self.fc2(torch.relu(self.fc1(batch)))))

    class FullyProtectedModel(nn.Module):
        """Every parameterized layer is protected, so DepGraph removes nothing."""

        def __init__(self) -> None:
            super().__init__()
            self.out = nn.Linear(8, 1)

        def forward(self, batch):  # noqa: ANN001, ANN201
            return self.out(batch)


def _context():
    from riskaware_pruning.pruning.methods import PruningContext

    return PruningContext(
        dataset='TEST',
        model_display='Toy',
        model_key='toy',
        seed=42,
        device=torch.device('cpu'),
        method_config={},
        example_batch=torch.randn(4, 8),
    )


@unittest.skipUnless(TORCH_AVAILABLE and TORCH_PRUNING_AVAILABLE, 'requires torch and torch_pruning')
class DepGraphTimeoutTest(unittest.TestCase):
    def test_hanging_model_times_out_and_is_skippable(self) -> None:
        from riskaware_pruning.pruning.depgraph import DepGraphTimeoutError, prune_depgraph_with_timeout

        start = time.monotonic()
        with self.assertRaises(DepGraphTimeoutError):
            prune_depgraph_with_timeout(HangingModel(), 0.2, _context(), timeout_seconds=30)
        # Well under the hang-forever alternative; generous for slow spawn startup.
        self.assertLess(time.monotonic() - start, 90)

    def test_prunable_model_succeeds_structurally(self) -> None:
        from riskaware_pruning.pruning.depgraph import prune_depgraph_with_timeout

        outcome = prune_depgraph_with_timeout(PrunableModel(), 0.2, _context(), timeout_seconds=120)
        self.assertTrue(outcome.structural_pruning_applied)
        self.assertEqual(outcome.mode, 'structural')
        self.assertLess(outcome.parameters_after, outcome.parameters_before)
        pruned_output = outcome.model(torch.randn(4, 8))
        self.assertEqual(tuple(pruned_output.shape), (4, 1))

    def test_unsupported_model_propagates_clean_skip(self) -> None:
        from riskaware_pruning.pruning.depgraph import DepGraphUnsupportedError, prune_depgraph_with_timeout

        with self.assertRaises(DepGraphUnsupportedError):
            prune_depgraph_with_timeout(FullyProtectedModel(), 0.2, _context(), timeout_seconds=120)


if __name__ == '__main__':
    unittest.main()
