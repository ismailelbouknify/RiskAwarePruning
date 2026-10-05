"""Structured pruning of dense forecasting checkpoints.

Modules:
- `groups`: shared structured-group discovery, parameter-matched selection, masking.
- `methods`: masking baselines (Random, Magnitude, LAMP, Taylor) and the shared Taylor scorer.
- `risk_signals`: stress / downside / PnL risk signals and rank utilities.
- `risk_aware_taylor`: the proposed RiskAwareTaylor method and its component variants.
- `ablations`: RiskAwareTaylorV1, RiskAwareTaylorV2 and WeightedRiskTaylor (ablations only).
- `depgraph`: optional structural pruning via torch-pruning's DependencyGraph.
- `physical`: physical realization of an existing group mask.
- `registry`: pruning method registry.
- `dense_reference`: full-precision dense-consistency references and checks.
- `pipeline`: one-shot prune -> evaluate -> benchmark experiment runner.
- `results`: CSV result stores.
- `report`: completeness / skipped / failed / summary reports.
"""
