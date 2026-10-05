# Reproducibility

This document describes how the study's results are produced, what each stage writes, and the known
sources of non-reproducibility. All commands run from the repository root.

## 1. Environment

| Component | Tested version |
| --- | --- |
| Python | 3.11.13 |
| PyTorch | 2.6.0 |
| NumPy / pandas | 2.2.6 / 2.2.3 |
| SciPy (statistical inference) | 1.14.1 |
| yfinance (data download) | 0.2.66 |
| CodeCarbon (optional energy) | 2.8.4 |
| Time-Series-Library | commit `28f2bedab3fa3497e9a8cd2e84537ffcbfddc029` |

TSLib backbones also import `einops` and `reformer-pytorch` (via `layers/SelfAttention_Family.py`), so
install them with `pip install -e ".[tslib]"`.

```bash
pip install -e ".[all]"
git clone https://github.com/thuml/Time-Series-Library external/Time-Series-Library
git -C external/Time-Series-Library checkout 28f2bedab3fa3497e9a8cd2e84537ffcbfddc029
python scripts/check_environment.py
```

`scripts/train_dense.py` uses `fcntl` file locks, so dense training is POSIX-only (Linux/macOS).

## 2. Data

| Item | Value (`configs/data/yfinance.yaml`) |
| --- | --- |
| Tickers | `^GSPC` (dataset `SP500`), `BTC-USD` (dataset `BTCUSD`) |
| Range | 2015-01-01 to 2025-12-31, daily |
| Splits (chronological) | train 2015–2018, validation 2019–2021, test 2022–2025 |
| Input features (9) | price, log_price, log_return, volume, return MA 5/10/20/60, rolling volatility 20 |
| Target | `target_log_return_h5`, the 5-day cumulative future log return |
| Lookback | 60 days |

```bash
python scripts/download_data.py --tickers ^GSPC BTC-USD --start 2015-01-01 --end 2025-12-31
python scripts/preprocess_data.py --config configs/data/yfinance.yaml
```

This writes `data/raw/{ticker}.csv` and `data/processed/yahoo_finance_daily_{^GSPC,BTC-USD}_processed.csv`.
Raw and processed data are not part of the repository. Yahoo Finance revises history occasionally, so
a fresh download can differ slightly from the snapshot used in the paper. The `--lookback` option of
`preprocess_data.py` is only recorded in the metadata JSON and does not change the processed CSV.

## 3. Dense training

```bash
python scripts/train_dense.py --seed 42 --epochs 100 --patience 10 --device cuda
```

The settings below match what is stored in the paper's seed-42 dense checkpoints: batch size 32,
learning rate 1e-4, weight decay 0, MSE loss, at most 100 epochs, early stopping with patience 10 on
validation MSE, and the best validation checkpoint restored before testing. Models are trained to
predict the daily `log_return` series over the next 5 steps, and the summed 5-step output is evaluated
against `target_log_return_h5`. `--datasets` and `--models` restrict the grid, accepting display names
or keys such as `SP500`, `btc`, `LSTM` or `timemixer`.

Outputs:

```text
outputs/checkpoints/{DATASET}_{Model}_dense.pt      registered dense checkpoint (pruning source)
outputs/all_model_results.csv                       dense test metrics, one row per run
outputs/logs/, outputs/metrics/                     training logs, metric JSON
```

## 4. One-shot pruning

```bash
python scripts/run_pruning.py --seed 42 --device cpu --datasets SP500 BTCUSD \
    --methods Random Magnitude LAMP Taylor RiskAwareTaylor --pruning_rates 0.2 --no_energy
```

For each dataset and model, the pipeline (`riskaware_pruning.pruning.pipeline`) does the following:

1. It loads `outputs/checkpoints/{DATASET}_{Model}_dense.pt` and checks that the model and dataset match.
2. It re-evaluates the dense model on the test split and compares the result with the full-precision
   reference `outputs/reports/dense_references/{DATASET}_{Model}_{device}.json` (relative tolerance
   1e-7, absolute 1e-9, plus the first 20 predictions). On the first run the reference is created and
   immediately re-checked by a second evaluation. If the check fails, every method for that model is
   recorded as `skipped`.
3. For each method and rate, it prunes a fresh copy of the dense model **on CPU**. Calibration batches
   are the first N batches (batch size 32) of the **validation** split: N=8 for Taylor, and at most 32
   for RiskAwareTaylor (the S&P 500 validation split has only 24 batches). See `configs/pruning/*.yaml`
   and [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md). It then evaluates the pruned model on the
   full test split.
4. It writes `outputs/pruned_checkpoints/{DATASET}/{Model}/{Method}/rate_{r}_seed_{s}/` with `model.pt`,
   `config.yaml`, `metrics_pruned.json` and `pruning_metadata.json`, and upserts one row into
   `outputs/all_model_results_pruning.csv`.

Post-pruning fine-tuning is never applied. `--seed` labels rows and seeds Random pruning. It does not
select a different dense checkpoint; `scripts/run_multiseed_robustness.py` handles that by giving each
seed its own output root.

### Device and determinism

- **CPU** is deterministic without extra setup.
- **CUDA** requires `export CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) **before** Python starts. The
  pruning entry points refuse to start without it (`riskaware_pruning.utils.device.require_cuda_determinism_env`).
- References are device-specific. A CPU reference never validates a CUDA run, and vice versa.
- References are also **environment-specific**. Different CPU instruction sets or PyTorch builds can
  change the last digits of a prediction. We observed this: the stored CPU reference of SP500/TimeMixer
  differs from a re-evaluation on another machine by about 3e-9, so that model is skipped there. The
  same happens with the original research code, so this is not a release regression. Regenerate
  references for your environment with `--regenerate_dense_references`. Do not widen the tolerances.
- **Paper hardware.** The paper's experiments ran with `--device cuda` on an NVIDIA Tesla
  V100-SXM2-32GB GPU. The runtime-profiling environment log records PyTorch 2.6.0+cu124, CUDA 12.4,
  cuDNN 9.1, deterministic algorithms, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The `device` column of
  the results CSV records the evaluation device per row.
- In the main pipeline, pruning scores are always computed on CPU, so the *selected groups* do not
  depend on the evaluation device. Only the evaluation metrics can differ between CPU and GPU, and only
  in the last floating-point digits, because summation order and kernels differ. On our check the
  SP500/LSTM paper rows (CUDA) matched a CPU re-run at stored precision. `--device auto` picks CUDA when
  it is available.
- **cuDNN and recurrent layers.** cuDNN cannot run the RNN backward pass in `eval()` mode. Gradient-based
  criteria for the LSTM-containing models (LSTM, TFT) therefore fail when *scored on GPU*, which is why
  the paper's runtime table reports n/a for Taylor and RiskAwareTaylor on those two architectures. The
  main pipeline scores on CPU and is not affected.
- **Checkpoint compatibility.** Pruned checkpoints written by the original research code contain a
  pickled `model_object` from its `src.*` package and cannot be unpickled by this package. Dense
  checkpoints load normally, and pruned checkpoints written by this package load normally.

## 5. Verification performed for this release

| Check | Result |
| --- | --- |
| All 16 non-DepGraph registered methods, original research code vs this package, Conv1d+LSTM+Linear model, rates 0.2/0.5 | bit-identical pruned weights, budgets and diagnostics |
| Full pipeline (original vs release) on the paper's SP500 LSTM and TimeMixer checkpoints, 5 main methods, CPU | 0 differing cells in `all_model_results_pruning.csv` (latency excluded) |
| Release pipeline vs the paper's SP500/LSTM rows (CPU vs CUDA evaluation) | identical sparsities, MSE, DA, Sortino and MDD at stored precision for Dense and all 5 methods |
| Physical realization of a 20% Magnitude mask on all 7 SP500 dense checkpoints | max output difference ≤ 7.2e-7 |

## 6. Additional experiments

| Experiment | Command | Output |
| --- | --- | --- |
| Multi-seed robustness | `python scripts/run_multiseed_robustness.py --seeds 42 123 2026 --sparsity 0.20 --resume` | `outputs/multiseed_runs/seed_*/` |
| Multi-seed report | `python scripts/build_multiseed_report.py` | `outputs/multiseed/` |
| Paired inference | `python scripts/statistical_inference_multiseed.py --baselines Taylor Magnitude` | `outputs/statistical_inference/` |
| Sparsity sweep | `python scripts/run_sparsity_sweep.py --device cuda` then `python scripts/build_sparsity_sweep_report.py` | `outputs/sparsity_sweep/` |
| Component ablation | `python scripts/run_pruning.py --methods RiskAwareTaylor-StressOnly RiskAwareTaylor-DownsideOnly RiskAwareTaylor-PnLOnly ...` then `python scripts/build_paper_aggregates.py --target ablation` | `outputs/ablation/` |
| Cross-asset summary | `python scripts/build_paper_aggregates.py --target cross_asset` | `outputs/cross_asset_summary.csv` |
| Weighted-sum baseline and λ sensitivity | `python scripts/run_weighted_risk_sensitivity.py --device cuda --seeds 42 123 2026` | `outputs/weighted_risk_sensitivity/` |
| OAT sensitivity | `python scripts/run_riskaware_sensitivity.py --dataset SP500` | `outputs/sensitivity/` |
| Validation sweep | `python scripts/sweep_risk_aware_taylor_val.py --datasets SP500` | `outputs/sweeps/` |
| Group-size audit | `python scripts/audit_group_size_dependence.py --stage audit` (then `sensitivity`, `report`) | `outputs/sensitivity/group_size_dependence/` |
| Physical realization | `python scripts/physical_realization.py --datasets SP500 --models LSTM --methods RiskAwareTaylor` | `outputs/physical_realization/` |
| Pruning runtime | `python scripts/benchmark_pruning_runtime.py run --device cpu` then `... summarize` | `outputs/efficiency/pruning_runtime/` |
| Figures | `python scripts/plot_paper_figures.py` | `outputs/figures/` |

`run_multiseed_robustness.py` submits SLURM jobs. Its job template uses partition `gpus` and conda env
`pruning` by default; override them with `RAP_SLURM_PARTITION`, `RAP_CONDA_ENV` and `RAP_CONDA_SH`, or
use `--no_submit_pruning` / `--dry_run`.

The report and statistics scripts read the CSVs written by the experiment scripts. They fail with a
clear "missing file" error until those experiments have been run.

## 7. Known sources of variation

- Informer's ProbSparse attention samples keys with the global RNG, so its gradient scores depend on the
  RNG-stream position. Runs in a different process order can differ slightly.
- Latency, energy and CO2 depend on the hardware and on co-tenant load. They are secondary diagnostics,
  and masked models are not physically smaller.
- Dense training on GPU is not bit-reproducible across hardware. The pruning results start from the
  saved dense checkpoints.
