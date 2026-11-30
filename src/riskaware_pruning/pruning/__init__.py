"""Structured pruning of dense forecasting checkpoints.

Modules:
- `groups`: shared structured-group discovery, parameter-matched selection, masking.
- `methods`: masking pruners (Random, Magnitude, LAMP).
- `depgraph`: structural pruning via torch-pruning's DependencyGraph.
- `registry`: pruning method registry.
- `dense_reference`: full-precision dense-consistency references and checks.
- `pipeline`: one-shot prune -> evaluate -> benchmark experiment runner.
- `results`: CSV result stores (extended pruning CSV + legacy raw CSVs).
- `report`: completeness / skipped / failed / summary reports.
"""
