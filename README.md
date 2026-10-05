# Risk-Aware Structured Pruning of Deep Financial Forecasting Models

Code for **RiskAwareTaylor**, a one-shot structured pruning criterion for deep financial forecasting
models. Standard pruning criteria keep the parts of a network that matter for average prediction error.
RiskAwareTaylor also protects network groups whose importance comes from financial risk (volatile
regimes, downside tails and downside losses) and that a predictive criterion alone would remove.

The repository contains the method, the Random / Magnitude / LAMP / Taylor baselines, and the full
experiment pipeline for seven forecasting architectures on two daily financial datasets (S&P 500 and
BTC-USD).

![Overview of RiskAwareTaylor](assets/overview-pruning.png)

*Overview of RiskAwareTaylor. A pretrained dense forecaster is scored on validation calibration data
with four group-level Taylor importances: predictive, stress-regime, downside-tail and downside-PnL.
The importances are rank-normalized. Risk importance not already explained by predictive importance
(unique risk) is combined with predictive importance through a protective maximum. The lowest-scoring
groups are then pruned under a parameter-matched budget, and the pruned model is evaluated once on the
held-out test period.*

## Highlights

- **One-shot, post-training pruning.** Pruning starts from a saved dense checkpoint, with no fine-tuning
  afterwards.
- **No test leakage.** Pruning scores use the validation split only. The test split is used only for the
  final evaluation.
- **Fair comparison.** Every method removes the same parameter budget from the same structured groups.
- **Financial evaluation.** MSE and MAE are reported alongside directional accuracy, the Sortino ratio
  and maximum drawdown.
- **Physical realization.** Masks can be turned into physically smaller models, and the result is
  checked against the masked model.
- **Reproducibility checks.** Dense checkpoints are re-evaluated against full-precision references, and
  every run records its provenance.

## RiskAwareTaylor in brief

For each structured group *g* (a Linear output row, a Conv output channel or an LSTM hidden unit), on
validation calibration batches:

```text
S_pred    = rank( Σ_g |θ · ∂L_MSE/∂θ| )        predictive Taylor importance
S_stress  = rank( Σ_g |θ · ∂L_stress/∂θ| )     high-volatility regime, observation weight 3
S_down    = rank( Σ_g |θ · ∂L_down/∂θ| )       worst 20% of calibration returns, weight 3
S_pnl     = rank( Σ_g |θ · ∂L_pnl/∂θ| )        differentiable downside-PnL proxy

S_risk    = max(S_stress, S_down, S_pnl)
S_unique  = rank0( max(0, S_risk − S_pred) )   zero-preserving rank normalization
S_RA      = max(S_pred, λ_risk · S_unique)     protective maximum, λ_risk = 1
```

Groups with the lowest `S_RA` are pruned first until the parameter budget (default 20%) is reached.
Exact definitions and all hyperparameters are in [docs/method.md](docs/method.md).

## Supported models

| Model | Source |
| --- | --- |
| TimeMixer, TimesNet, Informer, MultiPatchFormer, TFT | [Time-Series-Library](https://github.com/thuml/Time-Series-Library) (TSLib) backbones through thin adapters |
| StockMixer-style MLP-mixer, LSTM | implemented in this repository |

Prunable structure and physical-realization support for each architecture are listed in
[docs/architecture_support.md](docs/architecture_support.md). Any PyTorch model that follows a simple
batch contract can be pruned through the Python API.

## Installation

Python 3.11 is the tested version.

```bash
git clone https://github.com/ismailelbouknify/RiskAwarePruning.git
cd RiskAwarePruning
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # core package + tests
pip install -e ".[all]"     # + data download, TSLib dependencies, statistics, profiling
```

The TSLib architectures need a Time-Series-Library checkout. TSLib is not vendored here.

```bash
git clone https://github.com/thuml/Time-Series-Library external/Time-Series-Library
git -C external/Time-Series-Library checkout 28f2bedab3fa3497e9a8cd2e84537ffcbfddc029
python scripts/check_environment.py
```

To use a checkout elsewhere, set `TSLIB_ROOT=/path/to/Time-Series-Library`.

## Data preparation

The study uses daily data from January 2015 to December 2025 for two datasets, the S&P 500 index
(`^GSPC`) and BTC-USD. Splits are chronological: train 2015–2018, validation 2019–2021, test 2022–2025.
Models see a 60-day window of 9 price- and return-based features and forecast the 5-day cumulative log
return.

```bash
python scripts/download_data.py --tickers ^GSPC BTC-USD --start 2015-01-01 --end 2025-12-31
python scripts/preprocess_data.py --config configs/data/yfinance.yaml
```

Data comes from Yahoo Finance through `yfinance` and is not redistributed. A fresh download may differ
slightly from the snapshot used in the paper.

## Quick start

A self-contained example on simulated returns. It needs no market data and no TSLib, and runs on CPU in
under a minute:

```bash
python examples/synthetic_riskaware_taylor.py --pruning_rate 0.3
```

The example trains a small forecaster, prunes copies of it with all five methods, reports test metrics,
and checks that a physically realized model reproduces its masked counterpart. Its numbers are
illustrative and are not paper results.

Python API:

```python
from riskaware_pruning import prune_model

# model(batch) -> prediction, with batch = {'x': [B, L, F], 'y': target}
outcome = prune_model(model, 'RiskAwareTaylor', pruning_rate=0.2,
                      calibration_batches=val_batches)   # validation data only
print(outcome.budget.achieved_parameter_sparsity)
```

## Pruning methods

| Method | Group score | Calibration data |
| --- | --- | --- |
| `Random` | seeded random | none |
| `Magnitude` | L2 norm of group weights | none |
| `LAMP` | layer-adaptive magnitude (Lee et al., 2021), group-level | none |
| `Taylor` | first-order Taylor, `Σ_g (θ · ∂L/∂θ)²` (Molchanov et al., 2019) | 8 validation batches |
| `RiskAwareTaylor` | unique-risk protective score (above), `Σ_g \|θ · ∂L/∂θ\|` per component | up to 32 validation batches |

All five methods share one group definition and one parameter-matched budget. The `Taylor` settings
are the ones that produced the reported Taylor results. See
[MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) for how each setting was verified against the
original experiment outputs. Component ablations (`RiskAwareTaylor-StressOnly`, `-DownsideOnly`,
`-PnLOnly`) and earlier variants are also registered for ablation studies.

## Reproducing the experiments

```bash
# 1. Train dense models (seed 42; ≤100 epochs, early stopping on validation MSE)
python scripts/train_dense.py --seed 42 --epochs 100 --patience 10 --device cuda

# 2. One-shot pruning of every saved dense checkpoint at 20% parameter sparsity
python scripts/run_pruning.py --seed 42 --device cuda --datasets SP500 BTCUSD \
    --methods Random Magnitude LAMP Taylor RiskAwareTaylor --pruning_rates 0.2 --no_energy

# 3. Result tables
python scripts/generate_pruning_report.py
```

On GPU, export `CUBLAS_WORKSPACE_CONFIG=:4096:8` before running. To prune a single checkpoint with a
single method:

```bash
python scripts/prune.py --dataset SP500 --model LSTM --method RiskAwareTaylor --pruning_rate 0.2 \
    --seed 42 --device cpu --no_energy
```

| Experiment | Scripts |
| --- | --- |
| Multi-seed robustness (seeds 42, 123, 2026) | `run_multiseed_robustness.py`, `build_multiseed_report.py` |
| Paired statistical tests | `statistical_inference_multiseed.py` |
| Sparsity sweep (10–50%) | `run_sparsity_sweep.py`, `build_sparsity_sweep_report.py` |
| Risk-component ablation, cross-asset summary | `run_pruning.py`, `build_paper_aggregates.py` |
| Weighted-sum baseline and λ sensitivity | `run_weighted_risk_sensitivity.py`, `build_weighted_risk_report.py` |
| Hyperparameter sensitivity | `run_riskaware_sensitivity.py`, `sweep_risk_aware_taylor_val.py` |
| Group-size analysis | `audit_group_size_dependence.py` |
| Physical realization | `physical_realization.py` |
| Pruning cost and inference profiling | `benchmark_pruning_runtime.py`, `benchmark_latency.py`, `benchmark_flops.py`, `benchmark_energy.py` |
| Figures | `plot_paper_figures.py` |

All scripts live in `scripts/` and support `--help`. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) documents
the full protocol, output locations, hardware (an NVIDIA Tesla V100-SXM2-32GB) and known sources of
numerical variation.

## Evaluation metrics

- **Forecast accuracy:** MSE, MAE and directional accuracy on the held-out test period.
- **Financial diagnostics:** the Sortino ratio and maximum drawdown of a sign-of-forecast return
  stream.
- **Statistics:** two-sided Wilcoxon signed-rank tests over matched architecture-seed configurations,
  with Holm correction across the 10 tests per dataset, rank-biserial correlations and median paired
  effects.

The Sortino ratio and maximum drawdown describe how pruning changes a forecaster's financial behavior.
They are **not** evidence of an executable or profitable trading strategy: the five-step windows
overlap, and transaction costs, spreads, slippage, market impact and execution constraints are omitted.
The formal paired comparisons do not establish statistically significant superiority of RiskAwareTaylor
after Holm correction.

## Physical realization and efficiency

The main comparison uses **masking**: selected groups are zeroed and tensor shapes stay the same. Latency
of masked models is therefore not evidence of compression. `scripts/physical_realization.py` converts the
same masks into physically smaller layers and accepts a model only if its outputs match the masked
model within `ε∞ ≤ 1e-5`.

`scripts/benchmark_pruning_runtime.py` measures the **one-time** post-training pruning cost: importance
scoring, gradient accumulation, group ranking and mask construction. Checkpoint loading, test evaluation
and physical realization are excluded. Timings are always measured fresh on the user's hardware.

## Repository structure

```text
src/riskaware_pruning/
  api.py                    prune_model(): model-agnostic entry point
  pruning/
    groups.py               structured groups and parameter-matched selection
    methods.py              Random, Magnitude, LAMP, Taylor
    risk_signals.py         stress, downside-tail and downside-PnL signals; rank utilities
    risk_aware_taylor.py    RiskAwareTaylor
    ablations/              earlier variants used only for ablations
    physical.py             physical realization of masks
    pipeline.py             checkpoint → prune → evaluate → record
  models/  data/  training/  evaluation/  utils/
configs/                    data, experiment, model and pruning settings (YAML)
scripts/                    command-line entry points
examples/                   synthetic end-to-end example
tests/                      pytest suite
docs/                       method and architecture documentation
assets/                     figures
```

Run the tests with `pytest`. Tests that need TSLib or optional packages are skipped when those are not
installed.

## Citation

If you use this code, please cite the accompanying paper. Citation metadata is provided in
[CITATION.cff](CITATION.cff).

```bibtex
@software{elbouknify_riskawarepruning,
  author = {Elbouknify, Ismail and Machado, Marcos R. and Iannario, Maria},
  title  = {{RiskAwarePruning}: Risk-Aware Structured Pruning of Deep Financial Forecasting Models},
  year   = {2026},
  url    = {https://github.com/ismailelbouknify/RiskAwarePruning}
}
```

## License

Released under the [MIT License](LICENSE). Third-party components, including Time-Series-Library (MIT),
are credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
