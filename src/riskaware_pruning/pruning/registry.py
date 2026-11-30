"""Pruning method registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

from torch import nn

from riskaware_pruning.pruning.depgraph import prune_depgraph
from riskaware_pruning.pruning.methods import PruningContext, PruningOutcome, prune_lamp, prune_magnitude, prune_random, prune_taylor
from riskaware_pruning.pruning.risk_aware_taylor import prune_risk_aware_taylor
from riskaware_pruning.pruning.risk_aware_taylor_v2 import RISK_AWARE_TAYLOR_V2_METHODS
from riskaware_pruning.pruning.risk_aware_taylor_v3 import RISK_AWARE_TAYLOR_METHODS
from riskaware_pruning.pruning.taylor_matched import prune_taylor_matched
from riskaware_pruning.pruning.weighted_risk_taylor import prune_weighted_risk_taylor


class PruningMethod(Protocol):
    def __call__(self, model: nn.Module, pruning_rate: float, context: PruningContext) -> PruningOutcome: ...


#: Canonical display name -> pruning callable. `RiskAwareTaylor` is the final
#: proposed method (the unique-risk protective method, historically V3);
#: `RiskAwareTaylorV1` / `RiskAwareTaylorV2*` are ablations only.
PRUNING_REGISTRY: dict[str, Callable[..., PruningOutcome]] = {
    'Random': prune_random,
    'Magnitude': prune_magnitude,
    'LAMP': prune_lamp,
    'Taylor': prune_taylor,
    # Matched baseline: RiskAwareTaylor's predictive term alone (same batches, abs, rank).
    'Taylor-Matched': prune_taylor_matched,
    **RISK_AWARE_TAYLOR_METHODS,
    'RiskAwareTaylorV1': prune_risk_aware_taylor,
    **RISK_AWARE_TAYLOR_V2_METHODS,
    'WeightedRiskTaylor': prune_weighted_risk_taylor,
    'DepGraph': prune_depgraph,
}

#: The paper's main comparison methods, in table order (plus the Dense row).
MAIN_METHODS = ('Random', 'Magnitude', 'LAMP', 'Taylor', 'RiskAwareTaylor')

#: Ablation/experimental methods: runnable on request, excluded from the main
#: report tables (see `riskaware_pruning.pruning.report`).
ABLATION_METHODS = frozenset(
    {'RiskAwareTaylorV1', 'WeightedRiskTaylor'}
    | set(RISK_AWARE_TAYLOR_V2_METHODS)
    | (set(RISK_AWARE_TAYLOR_METHODS) - {'RiskAwareTaylor'})
)

#: Methods that only mask weights (no physical parameter removal).
MASKING_METHODS = frozenset(
    {'Random', 'Magnitude', 'LAMP', 'Taylor', 'Taylor-Matched', 'RiskAwareTaylorV1', 'WeightedRiskTaylor'}
    | set(RISK_AWARE_TAYLOR_V2_METHODS)
    | set(RISK_AWARE_TAYLOR_METHODS)
)

#: Methods whose scores are gradient-based and need calibration batches.
CALIBRATION_METHODS = frozenset(
    {'Taylor', 'Taylor-Matched', 'RiskAwareTaylorV1', 'WeightedRiskTaylor'}
    | set(RISK_AWARE_TAYLOR_V2_METHODS) | set(RISK_AWARE_TAYLOR_METHODS)
)

#: Methods that use raw-scale validation returns (financial selection or
#: exposure losses) and therefore need `PruningContext.target_inverse_transform`.
FINANCIAL_SELECTION_METHODS = frozenset({'RiskAwareTaylor-RawPnL'})

#: Config filenames that differ from `{method.lower()}.yaml`.
CONFIG_FILENAMES = {
    # The final method + its use_* variants share the one main config.
    **{name: 'risk_aware_taylor.yaml' for name in RISK_AWARE_TAYLOR_METHODS},
    # The weighted-sum baseline reads RiskAwareTaylor's config so both use
    # identical risk-signal settings and calibration batches; only its
    # `lambda_risk` weight (default 1.0) is its own.
    'WeightedRiskTaylor': 'risk_aware_taylor.yaml',
    # Identical calibration batches / groups / budget as RiskAwareTaylor.
    'Taylor-Matched': 'risk_aware_taylor.yaml',
    # Ablations read from configs/pruning/ablations/.
    'RiskAwareTaylorV1': 'ablations/risk_aware_taylor_v1.yaml',
    **{name: 'ablations/risk_aware_taylor_v2.yaml' for name in RISK_AWARE_TAYLOR_V2_METHODS},
}


def method_config_filename(name: str) -> str:
    """YAML config filename for a method under `configs/pruning/`."""
    method = canonical_method_name(name)
    return CONFIG_FILENAMES.get(method, f'{method.lower()}.yaml')


def available_methods() -> list[str]:
    return list(PRUNING_REGISTRY)


def canonical_method_name(name: str) -> str:
    """Resolve a case-insensitive method name to its canonical display name."""
    lookup = {key.lower(): key for key in PRUNING_REGISTRY}
    key = name.strip().lower()
    if key not in lookup:
        raise KeyError(f'Unknown pruning method {name!r}. Available methods: {available_methods()}')
    return lookup[key]


def get_pruning_method(name: str) -> Callable[..., PruningOutcome]:
    return PRUNING_REGISTRY[canonical_method_name(name)]


def load_method_config(name: str, config_dir: str | Path = 'configs/pruning') -> dict[str, Any]:
    """Load the YAML config for a method; missing files resolve to defaults."""
    from riskaware_pruning.utils.config import load_yaml

    path = Path(config_dir) / method_config_filename(name)
    if not path.exists():
        return {}
    return dict(load_yaml(path) or {})
