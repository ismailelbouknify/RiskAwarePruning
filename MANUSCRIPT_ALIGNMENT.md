# Manuscript alignment

This file records how the public implementation corresponds to the manuscript and to the research code
that produced the reported results. **The governing principle is that this repository reproduces the
code that generated the paper's numbers.** Where the manuscript text and that code disagree, the code
is kept unchanged and the difference is listed below as unresolved.

Sources compared:

- **Manuscript:** the authors' statement of the paper settings (latest manuscript draft). The PDF itself
  is not part of the repository.
- **Original code:** the research implementation and the artifacts it saved for the paper: dense
  checkpoints, pruned checkpoints, `pruning_metadata.json`, result CSVs, and runtime and statistics outputs.
- **Release:** this repository.

## Summary

| Status | Count |
| --- | --- |
| Verified: manuscript = original code = release | all components below, except one |
| **Unresolved manuscript/code discrepancy** | **1: Taylor-baseline calibration (D1)** |

## Unresolved discrepancy

### D1. Taylor baseline: number of calibration batches and score transform

| | Manuscript (as stated by the authors) | Code that produced the reported Taylor results | Release |
| --- | --- | --- | --- |
| Calibration batches | same chronological validation batches as the other gradient criteria, batch size 32, at most 32 batches | first **8** validation batches (`configs/pruning/taylor.yaml`) | 8 (unchanged) |
| Group score | `S(g) = Σ_{θ∈g} |θ · ∂L/∂θ|` (absolute first-order term) | `Σ_{θ∈g} (θ · ∂L/∂θ)²` (**squared**; `methods.taylor_group_scores(transform='square')`) | squared (unchanged) |

**Evidence that the 8-batch squared criterion produced the reported Taylor rows.** We recomputed Taylor
selections from the paper's dense checkpoints under four settings and compared them with the groups
zeroed in the paper's saved Taylor checkpoints (Jaccard overlap; 1.000 means an identical mask):

| Dense checkpoints | 8 batches, squared | 8 batches, abs | ≤32 batches, squared | ≤32 batches, abs |
| --- | --- | --- | --- | --- |
| seed 123: TimeMixer, StockMixer, LSTM × S&P 500, BTC-USD | **6/6 identical** | 0/6 (Jaccard 0.31–0.88) | 0/6 (0.38–0.62) | 0/6 (0.25–0.66) |
| seed 42: TimeMixer, StockMixer, LSTM, MultiPatchFormer × S&P 500, BTC-USD; Informer × BTC-USD | **8/9 identical**; BTC-USD Informer 0.975 | 0/9 (0.30–0.99) | 0/9 (0.44–0.83) | 0/9 (0.27–0.83) |
| seed 42: TimesNet, Informer × S&P 500, CPU oneDNN disabled | **2/2 identical** | 0/2 | 0/2 | 0/2 |

On this machine the CPU oneDNN convolution kernels perturb TimesNet scores (Jaccard 0.931 with oneDNN
enabled) and return NaN for Informer's `tokenConv`, which makes every Informer score non-finite. This
known cluster issue is documented in `scripts/physical_realization.py --keep_mkldnn`. With oneDNN
disabled, both cases reproduce the paper masks exactly. Informer's remaining BTC-USD gap (0.975, run
with oneDNN enabled) is consistent with this, and with its RNG-dependent ProbSparse attention. Not
checked by this audit: BTC-USD TimesNet, and TFT on both datasets. For these, the authors' own runtime
audit could not run Taylor on GPU (TFT) or matched the saved masks (TimesNet `Taylor@cfg`, Jaccard 1.000).

The authors' own runtime audit (`benchmark_pruning_runtime.py`, column `jaccard_cpu_vs_manuscript`) shows
the same thing. On the seed-42 checkpoints, `Taylor@cfg` (8 batches) reproduces the saved paper masks
with Jaccard 1.000 on all non-Informer architectures and 0.989–0.998 on Informer, whose ProbSparse
attention samples keys with the global RNG. Taylor on the matched 24/32 batches gives 0.44–0.83.
`taylor.yaml` (8 batches) was last modified before every paper Taylor checkpoint was written.

**Consequences:**

- The Taylor rows of the main table, the multi-seed analysis, the statistical tests and the sparsity
  sweep come from the 8-batch squared criterion.
- The pruning-runtime table times Taylor on the **matched** 24/32 batches. The 8-batch timing is the
  supplementary `Taylor@cfg` column.
- RiskAwareTaylor itself matches the manuscript: absolute term, at most 32 batches.
- **RiskAwareTaylor mask check.** The release's `RiskAwareTaylor`, with the paper config, reproduces the
  saved paper RiskAwareTaylor checkpoints with **bit-identical weights** (Jaccard 1.000) for TimeMixer,
  StockMixer, LSTM and MultiPatchFormer on both datasets (8/8). TimesNet, Informer and TFT were not
  mask-checked for RiskAwareTaylor.

**What the release does:** nothing was changed. The Taylor baseline is the one that produced the paper's
numbers. **Decision needed from the authors:** either (a) describe the Taylor baseline in the manuscript
as 8 validation batches with the squared first-order term (Molchanov et al., 2019), or (b) rerun every
Taylor experiment with the ≤32-batch absolute-term setting and update the reported numbers, after which
`configs/pruning/taylor.yaml` and `methods._taylor_scores` would change accordingly.

## Verified correspondence

| Paper component | Release implementation | Verified against original code? | Status |
| --- | --- | --- | --- |
| Two datasets: S&P 500 (`^GSPC`), BTC-USD | `configs/data/yfinance.yaml`, `study.DATASETS` | yes; checkpoint configs | ✅ |
| Period Jan 2015 – Dec 2025 | `configs/data/yfinance.yaml` | yes; stored run configs | ✅ |
| Chronological split: train 2015–2018, val 2019–2021, test 2022–2025 | `configs/data/yfinance.yaml`, `data/splits.py` | yes; stored run configs | ✅ |
| Data preprocessing (9 features) | `data/features.py`, `scripts/preprocess_data.py` | yes; code copied verbatim, feature list matches checkpoints (`input_dim=9`) | ✅ |
| Target: 5-step cumulative log return, lookback 60 | `target_log_return_h5`; models predict 5 daily log returns, summed | yes; checkpoint `model_config` | ✅ |
| Dense training (bs 32, lr 1e-4, ≤100 epochs, patience 10, best-val restore) | `scripts/train_dense.py` | yes; stored in all 7 SP500 checkpoints | ✅ |
| Predictive Taylor term inside RiskAwareTaylor, `Σ|θ·g|` | `risk_aware_taylor.py` → `taylor_group_scores(transform='abs')` | yes; bit-identical | ✅ |
| **Taylor baseline** | `methods.prune_taylor` (8 batches, squared) | yes; mask-level forensics | ⚠️ **D1** |
| RiskAwareTaylor calibration: val split, batch size 32, ≤32 batches | `configs/pruning/risk_aware_taylor.yaml` | yes; recorded 24 (S&P 500) / 32 (BTC-USD) in all 42 paper runs | ✅ |
| Stress objective: rolling vol window 20, 0.80 quantile, weight 3 | `risk_signals.stress_mask`, `lambda_stress=2` (weight `1+2`) | yes; recorded in all 42 runs | ✅ |
| Downside-tail objective: 0.20 quantile, weight 3 | `risk_signals.downside_tail_mask`, `lambda_downside=2` | yes; recorded | ✅ |
| Downside-PnL objective, `k_pos=25` | `risk_signals.pnl_downside_loss` | yes; recorded | ✅ |
| Global rank normalization | `risk_signals.rank_normalize` (tie-aware, across all groups) | yes; bit-identical | ✅ |
| Max-based risk aggregation | `S_risk = max(S_stress, S_down, S_pnl)` | yes | ✅ |
| Positive unique-risk residual | `max(0, S_risk − S_pred)` (`orthogonalization: difference`; recorded in all 42 runs) | yes | ✅ |
| Zero-preserving normalization | `_zero_floor_rank_normalize` | yes | ✅ |
| Protective max aggregation, `λ_risk = 1` | `max(S_pred, λ · S_unique_norm)`, `lambda_unique_risk=1` | yes; recorded | ✅ |
| Parameter-matched pruning, target sparsity 0.20 | `groups.select_groups_parameter_matched` | yes; bit-identical budgets | ✅ |
| Masking-based comparison, no fine-tuning | `pipeline.run_experiment` | yes | ✅ |
| Metrics: MSE, MAE, DA, Sortino, MDD | `training/metrics.py` | yes; release reproduces the paper's SP500/LSTM rows | ✅ |
| Multi-seed setup: seeds 42, 123, 2026 | `scripts/run_multiseed_robustness.py` defaults | yes | ✅ |
| Statistical testing: RA vs Taylor and RA vs Magnitude; matched architecture-seed pairs; two-sided Wilcoxon; Holm over 10 tests per dataset; rank-biserial r; median effects | `scripts/statistical_inference_multiseed.py` | yes; stored outputs: 0 of 20 tests significant after Holm | ✅ |
| Weighted-risk baseline, λ ∈ {0, .25, .5, 1, 2, 4} | `ablations/weighted_risk_taylor.py`, `scripts/run_weighted_risk_sensitivity.py` | yes; bit-identical scores | ✅ |
| Sparsity sweep, rates 0.1–0.5 | `scripts/run_sparsity_sweep.py` | yes; code copied | ✅ |
| Group-size analysis: Spearman(\|g\|, raw pred/stress/down/pnl), seeds 42/123/2026 | `scripts/audit_group_size_dependence.py` | yes; code copied | ✅ |
| Physical realization, ε∞ ≤ 1e-5 | `pruning/physical.py`, `scripts/physical_realization.py --atol 1e-5` | yes; re-verified on all 7 checkpoints (≤ 7.2e-7) | ✅ |
| Pruning runtime (scoring, gradient accumulation, group scores, ranking, mask; excludes loading, evaluation, physical realization) | `scripts/benchmark_pruning_runtime.py` (fresh measurements, nothing hard-coded) | yes; code copied | ✅ (note R1) |
| Inference profiling: latency, FLOPs, energy | `evaluation/latency.py`, `flops.py`, `energy.py` | yes; code copied | ✅ |
| Hardware: NVIDIA Tesla V100-SXM2-32GB | documented in REPRODUCIBILITY.md | yes; recorded in the runtime environment log | ✅ |

## Notes

- **R1 (runtime numbers).** The stored runtime summary averaged over the 10 configurations with all five
  criteria gives Random 0.65 s, Magnitude 2.90 s, LAMP 2.86 s, Taylor 3.74 s and RiskAwareTaylor 16.41 s,
  so RiskAwareTaylor/Taylor = 4.39×. The manuscript's stated values (0.70 / 3.14 / 3.11 / 4.03 / 17.68 s)
  are uniformly about 7.7% higher with the same 4.39× ratio. They may come from a different aggregation
  or run; please confirm the source. TFT and LSTM have no Taylor or RiskAwareTaylor timings because
  cuDNN cannot backpropagate through RNNs in `eval()` mode on GPU.
- **Financial metrics** are diagnostics of forecast behavior, not evidence of an executable trading
  strategy. The windows overlap, and costs, spreads, slippage, market impact and execution constraints are
  omitted.
- **Group-size analysis:** the manuscript concludes that associations between |g| and the raw saliencies
  are generally weak to moderate and do not mechanically determine the saliency ordering. The release
  does not claim that group size has no effect.
