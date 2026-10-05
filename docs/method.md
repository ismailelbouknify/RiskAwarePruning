# Methods

All methods share one structured-group definition and one parameter-matched selection rule. For a
given model and pruning rate they remove the same parameter budget and differ **only** in how groups
are scored.

## Structured groups (`riskaware_pruning.pruning.groups`)

| Module | One group = | Parameters in the group |
| --- | --- | --- |
| `nn.Linear` | one output row | weight row + bias element |
| `nn.Conv1d`, `nn.Conv2d` | one output channel | weight channel + bias element |
| `nn.LSTM`, `nn.GRU` | one hidden unit per layer/direction | its gate rows in `weight_ih`, `weight_hh` and both biases |

Parameters outside these module types (`LayerNorm`, `BatchNorm`, `Embedding`, bare `nn.Parameter`s, …)
are never candidates. A module with fewer than `min_groups_per_module = 2` groups is excluded, which
protects single-output prediction heads.

## Parameter-matched budget

With `P` the total number of prunable parameters and `r` the pruning rate, the target budget is
`round(r · P)`. Groups are visited in ascending score order, with deterministic tie-breaking by module
name and group index. Each group is selected if it still fits in the remaining budget. A group that
would overshoot the budget is skipped, so smaller groups can fill the rest, and
`keep_at_least_one_group_per_module` keeps every module alive. The `BudgetReport` records the target,
the selected budget, the achieved parameter and group sparsity, and the budget error.

Pruning is **masking**: the selected rows or channels are set to zero in place, and tensor shapes do
not change.

## Baselines (`riskaware_pruning.pruning.methods`)

| Method | Group score (low = pruned first) | Data |
| --- | --- | --- |
| `Random` | uniform random, seeded by `seed:dataset:model:random:rate` | none |
| `Magnitude` | L2 norm of the group's parameters | none |
| `LAMP` | layer-adaptive magnitude (Lee et al., ICLR 2021) at group granularity: per module, groups sorted by `‖g‖²` and scored `‖g_i‖² / Σ_{j≥i} ‖g_j‖²`, then compared globally | none |
| `Taylor` | first-order Taylor (Molchanov et al., CVPR 2019): `Σ_{θ∈g} (θ · ∂L_MSE/∂θ)²` | 8 validation batches |

## RiskAwareTaylor (`riskaware_pruning.pruning.risk_aware_taylor`)

RiskAwareTaylor keeps a group if it matters for prediction **or** if it carries financial-risk
information that predictive importance does not already capture.

### Calibration signals (`riskaware_pruning.pruning.risk_signals`)

From the calibration batches (validation split only; default 32 batches), let `y_t` be the scalar target
of sample `t`, taken in chronological order.

- **Stress regime:** `stress_t = 1` when the trailing `volatility_window`-sample standard deviation of `y`
  is at or above its `stress_percentile` percentile. The first `volatility_window − 1` positions are
  never stress.
- **Downside tail:** `down_t = 1` when `y_t` lies in the worst `downside_quantile` fraction of the
  calibration targets.
- **Downside-PnL proxy:** `L_pnl = mean( relu( −tanh(k_position · ŷ) · y )² )`.

### Component importances

Each importance is `I_c(g) = Σ_{θ∈g} |θ · ∂L_c/∂θ|`, accumulated over the calibration batches with the
model in `eval()` mode:

| Component | Loss `L_c` |
| --- | --- |
| predictive | `mean((ŷ − y)²)` |
| stress | `mean((1 + λ_stress · stress_t) · (ŷ − y)²)` |
| downside | `mean((1 + λ_downside · down_t) · (ŷ − y)²)` |
| PnL | `L_pnl` |

Each importance is rank-normalized across groups to `[0, 1]`, with ties sharing their mean rank. This
gives `S_pred`, `S_stress`, `S_down` and `S_pnl`.

### Unique-risk protective aggregation

```text
S_risk_raw(g)    = max over enabled components of { S_stress(g), S_down(g), S_pnl(g) }
S_unique_risk(g) = max(0, S_risk_raw(g) − S_pred(g))              orthogonalization = difference (default)
                 = max(0, residual of the OLS fit S_risk_raw ~ S_pred)  orthogonalization = residual
S_unique_norm(g) = rank-normalized S_unique_risk, with exact zeros kept at 0
S_final(g)       = max( S_pred(g), λ_unique_risk · S_unique_norm(g) )
```

Groups with the lowest `S_final` are pruned first under the shared budget. Keeping exact zeros at 0 in
`S_unique_norm` matters: otherwise the large tied block of groups with no unique risk would get a mid-low
rank and be protected for no reason.

### Hyperparameters (`configs/pruning/risk_aware_taylor.yaml`)

| Key | Default | Meaning |
| --- | --- | --- |
| `calibration_batches` | 32 | maximum number of validation batches (batch size 32) used for scoring |
| `volatility_window` | 20 | rolling window of the stress mask |
| `stress_percentile` | 80 | stress threshold (0.80 quantile of rolling volatility) |
| `lambda_stress` | 2.0 | stress up-weighting: stressed samples get weight `1 + 2 = 3` |
| `downside_quantile` | 0.20 | downside tail fraction |
| `lambda_downside` | 2.0 | downside up-weighting: downside-tail samples get weight 3 |
| `k_position` | 25.0 | `tanh` sharpness of the PnL proxy |
| `lambda_unique_risk` | 1.0 | weight of the unique-risk term (`≥ 0`) |
| `orthogonalization` | `difference` | `difference` or `residual` |
| `use_stress`, `use_downside_tail`, `use_pnl_downside` | `true` | component switches |

The code defaults (`DEFAULTS` in `risk_aware_taylor.py`) equal the YAML values. The YAML file, read by
the pipeline, is the source of truth for experiments.

### Diagnostics (`pruning_metadata.json` → `reporting`)

| Field | Meaning |
| --- | --- |
| `pred_risk_spearman` | Spearman correlation between `S_pred` and `S_risk_raw` (typically high) |
| `pred_unique_risk_spearman` | Spearman correlation between `S_pred` and `S_unique_norm` (should be much lower) |
| `taylor_riskaware_jaccard` | overlap between baseline Taylor's and RiskAwareTaylor's selected groups |
| `risk_protected_group_count` | groups where `S_unique_norm > S_pred` |
| `stress_fraction`, `downside_fraction` | share of calibration samples flagged |

### Registered variants

| Name | Role |
| --- | --- |
| `RiskAwareTaylor` | proposed method (YAML flags) |
| `RiskAwareTaylor-Full`, `-StressOnly`, `-DownsideOnly`, `-PnLOnly` | component ablations (flags forced in code) |
| `RiskAwareTaylorV1` | ablation: weighted average `α·S_pred + β·S_stress + γ·S_down` |
| `RiskAwareTaylorV2` (+ `-Full/-StressOnly/-DownsideOnly/-PnLOnly`) | ablation: `max(S_pred, λ_risk · S_risk_raw)` (default `protective_max`; `weighted_sum` and `pred_plus_risk_max` are also available), without orthogonalization |
| `WeightedRiskTaylor` | ablation: weighted sum `S_pred + λ_risk · S_risk_raw` from the same signals |
| `DepGraph` | optional structural baseline through `torch-pruning` (not one of the five main methods) |

Ablations are excluded from the main report tables (`registry.ABLATION_METHODS`).

## Notes on comparability

- **Taylor baseline as used for the reported accuracy results:** 8 validation calibration batches
  (`configs/pruning/taylor.yaml`) and the **squared** first-order term. RiskAwareTaylor uses up to 32
  validation batches (24 exist for S&P 500, 32 are used for BTC-USD) and the **absolute** first-order
  term. We verified this by recomputing masks from the paper's dense checkpoints and comparing them
  with the saved paper Taylor checkpoints (see [MANUSCRIPT_ALIGNMENT.md](../MANUSCRIPT_ALIGNMENT.md)).
  If the manuscript describes the Taylor baseline as using the same ≤32 batches or the absolute term,
  it does not match the code that produced the reported Taylor rows. The release keeps the code that
  produced the results.
- **Runtime profiling** (`scripts/benchmark_pruning_runtime.py`) times `Taylor` on RiskAwareTaylor's
  matched calibration batches (24/32). It also reports `Taylor@cfg`, timed on the 8 batches of
  `taylor.yaml`, as a supplementary column.
- RiskAwareTaylor's diagnostics recompute a baseline Taylor selection on the same batches. This is
  reporting only and does not affect the mask.
- **Observation weights:** stressed and downside-tail samples get weight `1 + λ = 3` with `λ_stress =
  λ_downside = 2`; all other samples get weight 1.
