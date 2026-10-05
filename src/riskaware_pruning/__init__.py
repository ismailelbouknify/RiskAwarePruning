"""Risk-aware structured pruning for deep financial forecasting models.

Public API:

- `prune_model`: apply one registered pruning method to a model.
- `available_methods` / `MAIN_METHODS`: registered method names.
- `PruningContext` / `PruningOutcome` / `BudgetReport`: method inputs and results.
- `discover_prunable_groups`: the structured groups every method shares.
- `realize_physical`: physically compact an already-selected group mask.
"""

from __future__ import annotations

__version__ = '1.0.0'

from riskaware_pruning.api import prune_model
from riskaware_pruning.pruning.groups import BudgetReport, PrunableGroup, discover_prunable_groups
from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome
from riskaware_pruning.pruning.physical import realize_physical
from riskaware_pruning.pruning.registry import MAIN_METHODS, available_methods

__all__ = [
    '__version__',
    'BudgetReport',
    'MAIN_METHODS',
    'PrunableGroup',
    'PruningContext',
    'PruningOutcome',
    'available_methods',
    'discover_prunable_groups',
    'prune_model',
    'realize_physical',
]
