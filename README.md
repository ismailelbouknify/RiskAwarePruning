# RiskAwarePruning

Implementation of **RiskAwareTaylor**, a one-shot structured pruning criterion for deep financial
forecasting models, together with the baselines, data pipeline, training, evaluation and analysis code
used for the accompanying manuscript.

## Overview of RiskAwareTaylor

Pruning operates on structured groups (output rows of `Linear`, `Conv1d/2d` and recurrent layers). For each
group `g`, importance is estimated on validation-split calibration batches only (the test split is never
used for scoring):

| Component | Definition |
|---|---|
| Predictive Taylor importance | `S_pred(g) = rank( sum_i |theta_i * dL_MSE/dtheta_i| )` |
| Stress-sensitive importance | same, with MSE weighted by `1 + lambda_stress` on high-volatility windows (rolling 20-observation std of the overlapping five-step calibration targets >= its 80th percentile) |
| Downside-tail importance | same, with MSE weighted by `1 + lambda_downside` on the worst 20% of calibration returns |
| Downside-PnL proxy importance | same, under `mean( relu(-tanh(k * y_hat) * y)^2 )` with `k = 25` |

All scores are converted to global rank-normalized values in `[0, 1]` (ties share their mean rank). The
risk scores are aggregated by a maximum, `S_risk = max(S_stress, S_down, S_pnl)`, and only the risk
importance not already captured by the predictive score is retained, through a **positive rank-excess
transformation** (a clipped rank difference; no projection is involved):

```text
S_unique  = max(0, S_risk - S_pred)                      positive rank excess
S_unique~ = zero-preserving rank normalization of S_unique (exact zeros stay 0)
S_final   = max(S_pred, lambda_unique * S_unique~)       protective maximum
```

Groups with the lowest `S_final` are removed under a **parameter-matched budget** shared by all methods:
groups are visited in ascending score order (ties broken by module name and group index) and selected
while the cumulative parameter count stays within `round(rate * total_prunable)`; at least one group per
module is kept and single-output heads are never candidates. Pruning is one-shot and applied as masking;
no fine-tuning follows. Selected groups can afterwards be physically removed (`physical_realization.py`).

Baselines: Random, Magnitude (group L2 norm), LAMP, Taylor (`sum (theta * grad)^2`) and Taylor-Matched
(RiskAwareTaylor's predictive term alone, same calibration batches). Component ablations
(`RiskAwareTaylor-{StressOnly,DownsideOnly,PnLOnly}`), robustness variants
(`RiskAwareTaylor-{DQ0.05,DQ0.10,DQ0.30,K5,K10,K50,K100,RawPnL}`), the weighted-sum baseline
`WeightedRiskTaylor`, and earlier variants `RiskAwareTaylorV1/V2` are also registered.

The final method is implemented in `src/riskaware_pruning/pruning/risk_aware_taylor_v3.py` (registered as
`RiskAwareTaylor`); module names follow the original development code so that results remain traceable.

## Installation

Python 3.11 and PyTorch are used for all experiments.

```bash
git clone https://github.com/ismailelbouknify/RiskAwarePruning.git
cd RiskAwarePruning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The Time-Series-Library (TSLib) backbones are vendored in `external/Time-Series-Library/` (subset, MIT
License, with the local modifications listed in `LOCAL_MODIFICATIONS.patch`). No separate checkout is needed.

## Supported forecasting architectures

| Model | Source |
|---|---|
| TimeMixer, TimesNet, Informer, MultiPatchFormer, TFT | TSLib backbones through adapters in `src/riskaware_pruning/models/` |
| StockMixer | local implementation |
| LSTM | local implementation |

Model configurations are in `configs/model/`.

## Data preparation

Daily S&P 500 (`^GSPC`) and Bitcoin (`BTC-USD`) data are downloaded from Yahoo Finance (2015-01-01 to
2025-12-31) and converted into nine features and the 5-day cumulative log-return target
`target_log_return_h5`, with a 60-day look-back window. Splits are chronological (train 2015-2018,
validation 2019-2021, test 2022-2025), and standardization is fitted on the training split only
(`configs/data/yfinance.yaml`).

**Target standardization.** The networks are trained on the *sum of the five standardized one-day log
returns*, `z = sum_k (r_{t+k} - mu) / sigma`, where `mu` and `sigma` are the training-split mean and
(population) standard deviation of the one-day return. The five-step return itself is not separately
standardized. Predictions return to original units as `sigma * z + 5 * mu`, and reported errors and
financial metrics are computed in original log-return units.

```bash
python scripts/download_data.py
python scripts/preprocess_data.py
```

Raw and processed files are written to `data/raw/` and `data/processed/` (ignored by Git).

## Quick start

A self-contained example on simulated returns (CPU, no market data):

```bash
python examples/synthetic_riskaware_taylor.py --pruning_rate 0.3
```

Programmatic use with any `nn.Module` called as `model(batch)`:

```python
from riskaware_pruning import prune_model

outcome = prune_model(model, 'RiskAwareTaylor', 0.2, calibration_batches=val_batches)
print(outcome.budget.achieved_parameter_sparsity)
```

## Training, pruning and evaluation

All commands are run from the repository root. Outputs are written under `outputs/` (ignored by Git).

```bash
# 1. Dense training (writes outputs/checkpoints/{DATASET}_{Model}_dense.pt)
python train_all_models.py --seed 42 --epochs 100 --patience 10 --batch_size 32 --device cuda \
    --datasets SP500 BTCUSD

# 2. One-shot pruning + test evaluation of the main methods at 20% parameter sparsity
CUBLAS_WORKSPACE_CONFIG=:4096:8 python run_pruning_from_checkpoints.py --seed 42 --device cuda --datasets SP500 BTCUSD \
    --methods Random Magnitude LAMP Taylor RiskAwareTaylor --pruning_rates 0.2 \
    --latency_repeats 100 --no_energy

# Single model / method
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/prune.py --dataset SP500 --model TimeMixer --method RiskAwareTaylor --pruning_rate 0.2

# 3. Physical realization of the selected groups and efficiency profiling
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/physical_realization.py --datasets SP500 BTCUSD
python scripts/benchmark_latency.py --help
python scripts/benchmark_flops.py --help
python scripts/benchmark_energy.py --help
python scripts/benchmark_pruning_runtime.py --help

# 4. Report tables
python scripts/generate_pruning_report.py
```

Pruning always starts from a saved dense checkpoint. Before pruning, the dense model is re-evaluated and
compared with a stored device-specific dense reference (`outputs/reports/dense_references/`; created on
first use). CUDA runs need `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the environment before Python starts.

**Device protocol.** Training, importance scoring, pruning, evaluation and efficiency profiling run on an NVIDIA
GPU (Tesla V100-SXM2-32GB in the study) with `--device cuda`, the default. `--pruning_device cpu` moves only
scoring and masking to the CPU. `benchmark_pruning_runtime.py run` times every criterion on the GPU. Pruned
checkpoints are saved from CPU tensors and load on any device; results record the pruning device. Statistical
inference and forecasting benchmarks run on CPU. Recurrent models (LSTM, TFT) are scored without cuDNN, because
cuDNN cannot compute RNN gradients in evaluation mode.

Physical realization accepts a model only if masked and physical outputs are finite and agree to within
`1e-5` over the **entire test set**.

## Default configuration

`configs/pruning/risk_aware_taylor.yaml`:

| Parameter | Value |
|---|---|
| Calibration | first `calibration_batches: 32` validation batches of size 32 (all available batches if the validation split is shorter) |
| Stress regime | 20-day rolling volatility, 80th percentile, `lambda_stress = 2.0` |
| Downside tail | worst 20% of returns, `lambda_downside = 2.0` |
| PnL proxy | `k_position = 25`, model-space (standardized) returns |
| Unique-risk weight | `lambda_unique_risk = 1.0`, positive rank-excess transformation (config key `orthogonalization: difference`, a historical name) |
| Groups | `min_groups_per_module = 2`, keep at least one group per module |
| Budget | parameter-matched, sparsity 0.2 |

**Calibration budget.** Taylor, RiskAwareTaylor, PredictiveOnly (`lambda_unique_risk = 0`), Weighted-risk and
Taylor-Matched all use up to 32 chronological validation batches of size 32. The S&P 500 validation split provides
24, so 24 are used there; BTC-USD uses 32. Taylor and RiskAwareTaylor still differ in the Taylor transform (squared
vs absolute), so PredictiveOnly remains the comparator that isolates the risk term.

**Archived results used different settings** (Taylor with 8 batches, pruning on CPU). They are not comparable with
runs of the current code; see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#archived-results).

Dense training uses MSE, Adam with learning rate `1e-4`, batch size
32, up to 100 epochs with early stopping (patience 10) on validation MSE.

## Reproducing the experiments

| Experiment | Script |
|---|---|
| Main comparison | `run_pruning_from_checkpoints.py` |
| Multi-seed comparison (seeds 42, 123, 2026) | `scripts/run_multiseed_robustness.py`, `scripts/build_multiseed_report.py` |
| Supplementary paired tests across configurations (Wilcoxon, Holm) | `scripts/statistical_inference_multiseed.py` |
| Risk-component ablation, BTC-USD runs | `scripts/run_missing_paper_experiments.py` |
| Hyperparameter selection on validation data | `scripts/sweep_risk_aware_taylor_val.py` |
| One-at-a-time sensitivity | `scripts/run_riskaware_sensitivity.py` |
| Sparsity sweep | `scripts/run_sparsity_sweep.py`, `scripts/build_sparsity_sweep_report.py` |
| Calibration-matched comparison (PredictiveOnly, Weighted-risk, RiskAwareTaylor) | `scripts/run_weighted_risk_sensitivity.py --experiments A`, `scripts/calibration_matched_comparison.py` |
| Risk-weight (lambda) sensitivity | `scripts/run_weighted_risk_sensitivity.py --experiments B`, `scripts/build_weighted_risk_report.py` |
| Group-size dependence | `scripts/audit_group_size_dependence.py` |
| Physical realization and efficiency | `scripts/physical_realization.py`, `scripts/benchmark_*.py` |
| Size-matched dense model configurations | `scripts/size_matched_dense_models.py` (writes `configs/model/size_matched/`) |
| Aligned test predictions of all runs | `scripts/collect_predictions.py` |
| Prediction-loss inference (18 hypotheses per dataset) | `scripts/prediction_loss_inference.py` |
| Financial-diagnostic inference (60 hypotheses per dataset) | `scripts/financial_diagnostic_inference.py` |
| Forecasting benchmarks | `scripts/forecast_benchmarks.py` |
| Prediction-loss LaTeX tables (relative differences, block-length sensitivity) | `scripts/build_inference_tables.py` |
| Robustness, size-matched and stress-conditional tables and figures | `scripts/robustness_analysis.py` |
| Dataset and 20%-sparsity result figures | `scripts/plot_data_and_results.py` |
| Aggregates and figures | `scripts/build_paper_aggregates.py`, `scripts/plot_paper_figures.py` |

Every script documents its inputs, outputs and options in its module docstring and `--help`. The
orchestration scripts can write SLURM job files; their header (partition, environment activation) should
be adapted to the local cluster, or the scripts can be run in local mode.

### Statistical workflow

```bash
# 0. Calibration-matched runs: PredictiveOnly (lambda = 0), Weighted-risk and RiskAwareTaylor
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/run_weighted_risk_sensitivity.py --device cuda \
    --experiments A --seeds 42 123 2026 --datasets SP500 BTCUSD
python scripts/calibration_matched_comparison.py

# 1. Aligned test predictions, with validation-derived regime thresholds
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/collect_predictions.py --device cuda \
    --methods Dense Magnitude Taylor PredictiveOnly RiskAwareTaylor

# 2. Inference (CPU; outputs under outputs/statistical_analysis/inference/)
python scripts/prediction_loss_inference.py
python scripts/financial_diagnostic_inference.py
python scripts/forecast_benchmarks.py

# 3. Tables
python scripts/build_inference_tables.py

# Benchmarks alone need only the processed data, not trained networks
python scripts/forecast_benchmarks.py --benchmarks_only
```

### Robustness and size-matched comparisons

These runs use separate output roots. Each pruning root needs the dense checkpoints of its seed, for example
through a symbolic link. For seed 42 (seeds 123 and 2026 link `outputs/multiseed_runs/seed_{seed}/checkpoints`):

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for group in matched robustness; do
    root=outputs/statistical_analysis/pruning/$group/seed_42
    mkdir -p $root && ln -s "$PWD/outputs/checkpoints" $root/checkpoints
done
python run_pruning_from_checkpoints.py --seed 42 --pruning_rates 0.2 --no_energy \
    --output_root outputs/statistical_analysis/pruning/matched/seed_42 --methods Taylor-Matched
python run_pruning_from_checkpoints.py --seed 42 --pruning_rates 0.2 --no_energy \
    --output_root outputs/statistical_analysis/pruning/robustness/seed_42 \
    --methods RiskAwareTaylor-{DQ0.05,DQ0.10,DQ0.30,K5,K10,K50,K100,RawPnL}

# Size-matched dense models (repeat for BTCUSD with configs/model/size_matched/btcusd)
python scripts/size_matched_dense_models.py   # needs scripts/physical_realization.py results
python train_all_models.py --seed 42 --device cuda --datasets SP500 --models TimeMixer Informer LSTM \
    --model_config_dir configs/model/size_matched/sp500 \
    --output_root outputs/statistical_analysis/train_small/SP500/seed_42

python scripts/collect_predictions.py --device cuda
python scripts/robustness_analysis.py --device cuda
```

### Inference protocol

Protocol: circular moving-block bootstrap with 5,000 replications; block length 20 (primary), with 5, 10
and 40 as sensitivity. Each replication uses one set of block indices for all architectures, seeds, methods
and the forecast origins common to every run. Intervals are pointwise 95% percentile intervals. Adjusted
p-values use Romano-Wolf step-down on recentred absolute studentized statistics; Monte Carlo p-values are
`(k + 1) / (B + 1)`. LSTM-exclusion results are written to `lstm_exclusion.csv` as robustness checks, outside
the hypothesis families. Inference is conditional on the trained and pruned networks.

Benchmarks: zero return (zero in original return space), fixed training mean, expanding mean, last daily
return x 5, and Ridge on the flattened standardized 60 x 9 window with the penalty chosen on validation MSE.

Evaluation regimes use thresholds fixed on validation forecast origins, never test quantiles:

| Regime | Rule |
|---|---|
| High volatility | trailing 20-observation std of *observed one-step* returns at the origin >= its validation 80th percentile |
| Downside tail | realized five-step return <= the validation 20th percentile of raw five-step returns |

This evaluation volatility is distinct from the calibration volatility inside RiskAwareTaylor, which is
computed on *overlapping five-step targets*. Expected common origins (total / high volatility / downside
tail) are 990 / 194 / 257 for the S&P 500 and 1448 / 66 / 267 for BTC-USD. The scripts compute these counts
and warn if they differ.

Results require the data snapshot and checkpoints used for the study, neither of which is in this
repository. See `REPRODUCIBILITY.md` for the
protocol-to-code map and known caveats.

Run the tests with:

```bash
python -m pytest
```

## Citation

If you use this code, please cite the accompanying article (citation details will be added upon
publication) and this repository (`CITATION.cff`).

## License

Released under the MIT License (`LICENSE`). The vendored Time-Series-Library files are distributed under
their original MIT License (`external/Time-Series-Library/LICENSE`).
