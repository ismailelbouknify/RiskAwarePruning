# Paper-code consistency report

Alignment of this repository with the final IJF manuscript. The RiskAwareTaylor scoring and selection, the
target transformation, the hyperparameters and the archived results are unchanged; nothing was retrained.

## Changes

| Area | Change | Files |
|---|---|---|
| Calibration budget | Taylor stays at its original 8 batches; a test locks 8 (Taylor) and 32 (RiskAwareTaylor) | `configs/pruning/taylor.yaml` (unchanged), `tests/test_ijf_protocol.py` |
| Regime thresholds | High volatility: 80th percentile of trailing 20-observation one-step volatility over validation origins (was: training observations). Downside tail: 20th percentile of raw five-step validation returns. Both are stored with the predictions | `scripts/ijf_collect_predictions.py`, `src/riskaware_pruning/evaluation/regimes.py` |
| Regime evaluation | Fixed validation thresholds replace test-period quantiles; the worst-5% test-quantile subset is removed; runs are aligned on common origins (MultiPatchFormer has three fewer test windows) | `scripts/ijf_analyze.py` |
| Inference | Final analysis scripts ported from the research code: 18 prediction-loss and 60 financial-diagnostic hypotheses per dataset, with LSTM exclusion | `scripts/ijf_block_bootstrap.py`, `scripts/ijf_financial_diagnostics.py`, `scripts/ijf_common.py`, `src/riskaware_pruning/evaluation/block_bootstrap.py` |
| Benchmarks | Zero, training mean, expanding mean, last return x 5, Ridge | `scripts/ijf_benchmarks.py` |
| Architecture-wide comparison | PredictiveOnly (`lambda = 0`) added: 3 methods x 2 datasets x 7 architectures x 3 seeds = 126 runs. The runner now plans the `lambda = 0` runs for all architectures | `scripts/build_weighted_risk_architecturewide.py`, `scripts/run_weighted_risk_sensitivity.py` |
| Protected-group diagnostic | Compares `lambda_unique_risk * unique_risk_norm[key] > pred_rank[key]`; reporting only | `src/riskaware_pruning/pruning/risk_aware_taylor_v3.py` |
| Physical equivalence | `1e-5` enforced over the entire test set (`--atol` may only tighten it); non-finite deviations rejected | `scripts/physical_realization.py` |
| Documentation | "Orthogonalization" replaced by "positive rank-excess transformation"; the config key `orthogonalization` is kept for compatibility | `README.md`, `configs/pruning/risk_aware_taylor.yaml` |

## Verification

- Common-origin counts, computed from the processed data and archived predictions, match the manuscript:
  S&P 500 990 total, 194 high-volatility, 257 downside-tail; BTC-USD 1448, 66, 267. They are not hardcoded
  into any result; the scripts only warn if they differ.
- Archived physical-realization results: all 66 completed cases are within `1e-5` over the full test set
  (largest deviation 2.6e-6). Four TFT cases (Random and LAMP, both datasets) are unsupported.

## Remaining issues

1. **Taylor calibration budget.** The archived Taylor runs used 8 batches: matched reruns record 8 and
   reproduce the archived Taylor metrics for all 42 configurations. The manuscript must state 8 for Taylor
   and must not describe the Taylor and RiskAwareTaylor budgets as equal. The S&P 500 validation split
   has 24 batches, so "32" is an upper bound there.
2. **Ported scripts not rerun end to end.** The inference and benchmark ports are covered by unit tests on
   synthetic data. Full runs against the archived predictions have not been completed, so numerical
   agreement with the archived tables is not yet confirmed.
3. **Informer calibration is stochastic** (ProbSparse attention samples keys). The archived Informer
   RiskAwareTaylor predictions used for inference are reruns, not the manuscript checkpoints. The builder
   reports any resulting component-score differences instead of failing.
4. **Romano-Wolf with rare regimes.** Some BTC-USD resamples contain no high-volatility origin (66 of
   1448). As in the original script, those replications are skipped in standard errors and pointwise
   p-values, and contribute zero to the step-down maximum.
5. **S&P 500 Ridge penalty** is selected at the upper grid boundary in the archived run, so Ridge is
   effectively the training mean.
6. **Supplementary `ijf_analyze.py`** keeps its Diebold-Mariano and Holm tests; these are not the
   manuscript's primary inference.
7. Data snapshots, checkpoints and archived outputs are not distributed in this repository.
