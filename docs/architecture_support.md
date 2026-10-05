# Architecture support

| Model key | Display | Backbone source | Adapter |
| --- | --- | --- | --- |
| `timemixer` | TimeMixer | TSLib `models.TimeMixer.Model` | `models/timemixer.py` |
| `timesnet` | TimesNet | TSLib `models.TimesNet.Model` | `models/timesnet.py` |
| `informer` | Informer | TSLib `models.Informer.Model` | `models/informer.py` |
| `multipatchformer` | MultiPatchFormer | TSLib `models.MultiPatchFormer.Model` | `models/multipatchformer.py` |
| `tft` | TFT | TSLib `models.TemporalFusionTransformer.Model` | `models/tft.py` |
| `stockmixer` | StockMixer | local single-series StockMixer-style MLP-mixer | `models/stockmixer.py` |
| `lstm` | LSTM | local `nn.LSTM` + linear head | `models/lstm.py` |

TSLib backbones are **not reimplemented**. The adapters (`models/tslib_common.py`) translate this
repository's config into TSLib's attribute namespace, build decoder inputs and time marks, and slice or
aggregate the output. If TSLib cannot be imported, the adapter installs a placeholder that raises on
`forward` with the original import error.

## Prunable structure on the paper's SP500 dense checkpoints

The numbers below were measured on the seed-42 SP500 dense checkpoints (9 input features, lookback 60,
5-step summed output) with `discover_prunable_groups` and default settings:

| Model | Parameters | Prunable | Modules | Groups | Group types |
| --- | ---: | ---: | ---: | ---: | --- |
| TimeMixer | 36,846 | 99.5% | 48 | 1,138 | Linear 1,122; Conv1d 16 |
| TimesNet | 4,693,958 | 100.0% | 28 | 1,738 | Conv2d 1,536; Conv1d 64; Linear 138 |
| Informer | 11,334,153 | 99.9% | 28 | 18,441 | Linear 9,225; Conv1d 9,216 |
| MultiPatchFormer | 1,601,888 | 99.7% | 19 | 4,412 | Linear 3,644; Conv1d 768 |
| TFT | 39,064,118 | 99.0% | 122 | 61,528 | Linear 55,896; Conv1d 4,608; LSTM 1,024 |
| StockMixer | 590,201 | 99.8% | 15 | 1,337 | Linear 1,337 |
| LSTM | 52,933 | 99.8% | 2 | 133 | LSTM 128; Linear 5 |

The remaining parameters belong to `LayerNorm`, `BatchNorm1d`, TSLib `Normalize` and `Embedding`
modules, which are never pruned.

## Physical realization (`riskaware_pruning.pruning.physical`)

`realize_physical` turns an existing mask into smaller layers without re-scoring:

- **Linear / Conv1d / Conv2d:** the selected output rows are removed. A `ZeroFilledOutput` wrapper
  re-inserts them as exact zeros, so every downstream shape is unchanged.
- **LSTM:** rebuilt as one compact single-layer LSTM per layer. A removed unit is exact only while its
  initial state is zero. A non-zero initial state on a removed unit, or a layer losing every unit,
  raises `PhysicalRealizationUnsupportedError`.
- **GRU** and other module types raise `PhysicalRealizationUnsupportedError`.

We checked it on all seven SP500 dense checkpoints by masking 20% of parameters with `Magnitude`,
realizing the mask, and comparing outputs on random inputs:

| Model | Masked → physical parameters | max \|masked − physical\| |
| --- | --- | ---: |
| TimeMixer | 36,846 → 29,516 | 4.2e-7 |
| TimesNet | 4,693,958 → 3,755,208 | 0 |
| Informer | 11,334,153 → 9,069,372 | 1.2e-7 |
| MultiPatchFormer | 1,601,888 → 1,282,338 | 4.2e-7 |
| TFT | 39,064,118 → 31,326,257 | 7.2e-7 |
| StockMixer | 590,201 → 472,346 | 6.0e-8 |
| LSTM | 52,933 → 29,689 | 2.1e-7 |

Input columns of downstream layers that only see zero-filled channels are deliberately kept, so the
physical model is exact but not maximally compact. For LSTMs, removing a unit also removes its coupled
columns, so the realized reduction there exceeds the masked budget. `scripts/physical_realization.py`
runs the full experiment on stored masked checkpoints. It accepts a physical model only if
`ε∞ = max |y_masked − y_physical| ≤ 1e-5` on the first test batch (`--atol`, default `1e-5`).

## DepGraph (optional)

`DepGraph` uses `torch-pruning`'s DependencyGraph for real structural removal (magnitude-L2 importance).
It runs in a subprocess with a wall-clock timeout (`--depgraph_timeout_seconds`, default 120 s), because
tracing can hang on some attention models. Timeouts and unsupported models are recorded as `skipped`.
It is an extra baseline, not part of the five-method comparison.

## Using your own model

Any `nn.Module` works with `riskaware_pruning.prune_model` if:

1. it is called as `model(batch)` with a dict batch containing `x` (and `y` for gradient-based methods);
2. the loss target is `model.loss_target(batch)` if defined, otherwise `batch['y']`, with the same shape as
   the prediction;
3. the parts you want pruned are `Linear`, `Conv1d`, `Conv2d`, `LSTM` or `GRU` modules with at least two
   output groups.
