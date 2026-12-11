# Reproducibility notes

How the implemented methodology maps to the code, and what to know before comparing new runs with the
archived results. Commands are in `README.md`.

## Methodology and code

| Component | Implementation | Files |
|---|---|---|
| RiskAwareTaylor | Rank-normalized absolute Taylor scores, positive rank-excess of risk over predictive importance, protective maximum, parameter-matched budget. The config key `orthogonalization` is a historical name | `src/riskaware_pruning/pruning/risk_aware_taylor_v3.py`, `configs/pruning/risk_aware_taylor.yaml` |
| Calibration budget | Taylor, RiskAwareTaylor, PredictiveOnly, Weighted-risk and Taylor-Matched: at most 32 chronological validation batches of size 32 (24 available for the S&P 500, 32 for BTC-USD). A test locks the value | `configs/pruning/taylor.yaml`, `configs/pruning/risk_aware_taylor.yaml`, `tests/test_evaluation_protocol.py` |
| Devices | Scoring, pruning, evaluation and profiling on an NVIDIA GPU (`--device cuda`, default); statistical inference on CPU | `src/riskaware_pruning/pruning/pipeline.py`, `src/riskaware_pruning/utils/device.py` |
| Calibration-matched comparison | PredictiveOnly (`lambda = 0`), Weighted-risk and RiskAwareTaylor (`lambda = 1`): 3 methods x 2 datasets x 7 architectures x 3 seeds = 126 runs | `scripts/run_weighted_risk_sensitivity.py`, `scripts/calibration_matched_comparison.py` |
| Evaluation regimes | High volatility: 80th percentile of trailing 20-observation one-step volatility over validation origins. Downside tail: 20th percentile of raw five-step validation returns. No test quantile is used | `src/riskaware_pruning/evaluation/regimes.py`, `scripts/collect_predictions.py` |
| Common origins | Every run is scored on the origins shared by all runs of a dataset (MultiPatchFormer has three fewer test windows) | `scripts/inference_common.py` |
| Bootstrap | Circular moving blocks, 5,000 replications, block length 20 (sensitivity 5, 10, 40), Romano-Wolf step-down | `src/riskaware_pruning/evaluation/block_bootstrap.py` |
| Prediction-loss inference | 18 hypotheses per dataset, with architecture-exclusion checks | `scripts/prediction_loss_inference.py` |
| Financial-diagnostic inference | 60 hypotheses per dataset, with LSTM exclusion | `scripts/financial_diagnostic_inference.py` |
| Forecasting benchmarks | Zero, training mean, expanding mean, last return x 5, Ridge | `scripts/forecast_benchmarks.py` |
| Supplementary robustness and size-matched analysis | Diebold-Mariano tests and moving-block intervals per architecture; separate from the primary inference | `scripts/robustness_analysis.py`, `src/riskaware_pruning/evaluation/forecast_tests.py` |
| Physical equivalence | Masked and physical outputs within `1e-5` over the entire test set; non-finite deviations rejected | `scripts/physical_realization.py` |

## Expected common-origin counts

| Dataset | Total | High volatility | Downside tail |
|---|---|---|---|
| S&P 500 | 990 | 194 | 257 |
| BTC-USD | 1448 | 66 | 267 |

The scripts compute these counts from the data and only warn if they differ.

## Archived results

The code follows the manuscript's methodology. The original archived results were produced with other settings and
have not been regenerated, so do not combine them with new runs.

| Setting | Current code | Original archived results |
|---|---|---|
| Conventional Taylor calibration | 32 batches requested (24 used on S&P 500, 32 on BTC-USD) | 8 batches |
| RiskAwareTaylor calibration | 32 batches requested | same |
| Scoring and masking | NVIDIA GPU | CPU |
| Physical realization and its profiling | NVIDIA GPU | CPU |
| LSTM and TFT gradient scoring on GPU | native kernels (cuDNN off) | failed (cuDNN), no GPU timings |

`configs/pruning/archived/taylor.yaml` documents the old Taylor configuration; no code loads it.

New pruning results carry `experiment_protocol` (`calibration32_v2`) and `pruning_device`. Archived results have no
protocol tag. Resume and reuse logic recomputes untagged pruning runs, and the aggregation scripts warn about them.
Dense checkpoints are unaffected and are reused.

### Experiments to rerun

Rerun in this order, then regenerate every table and figure:

1. Main comparison, multi-seed comparison (42, 123, 2026), ablations and BTC-USD runs.
2. Sparsity sweep, one-at-a-time sensitivity, calibration-matched and risk-weight experiments, group-size audit,
   Taylor-Matched and robustness variants.
3. Validation sweep, only to re-verify hyperparameter selection.
4. Physical realization, then latency, FLOPs, energy and pruning-runtime benchmarks.
5. `size_matched_dense_models.py`; retrain the size-matched models only if its configurations change.
6. `collect_predictions.py`, then prediction-loss and financial-diagnostic inference, forecasting benchmarks, Wilcoxon
   tests and `robustness_analysis.py`.

The expected effect differs: Taylor changes because of its calibration budget; other gradient-based methods can change
only through the device; Random, Magnitude and LAMP masks should be unchanged.

## Caveats

1. **Taylor transform.** Taylor aggregates the squared first-order term and RiskAwareTaylor the absolute one. Their
   calibration batches are identical, so PredictiveOnly is the comparator that isolates the risk term.
2. **Inference and benchmark scripts** are covered by unit tests on synthetic data. They have not been rerun
   end to end in this repository against the archived predictions.
3. **Informer calibration is stochastic** (ProbSparse attention samples keys). The archived Informer
   RiskAwareTaylor predictions used for inference come from pruning reruns, not the original pruned checkpoints.
   `calibration_matched_comparison.py` reports any resulting score differences instead of failing.
4. **Rare regimes.** Some BTC-USD resamples contain no high-volatility origin (66 of 1448). Those replications
   are skipped in standard errors and pointwise p-values, and contribute zero to the step-down maximum.
5. **S&P 500 Ridge penalty** is selected at the upper grid boundary in the archived run, so Ridge is
   effectively the training mean.
6. **Physical realization.** Four TFT cases (Random and LAMP, both datasets) are unsupported.
7. **Output location.** Predictions and inference results are written to `outputs/statistical_analysis/`. Pass
   `--predictions` to read prediction sets stored elsewhere.
8. Data snapshots, checkpoints and archived outputs are not distributed in this repository.
