# Third-party notices

This repository does not vendor any third-party source code. The components below are used at run time,
are installed separately, or are cited as algorithmic references.

## Software used at run time

| Component | Use | License | Distribution |
| --- | --- | --- | --- |
| [Time-Series-Library (TSLib)](https://github.com/thuml/Time-Series-Library), THUML @ Tsinghua University | TimeMixer, TimesNet, Informer, MultiPatchFormer and TFT backbones, imported by the adapters in `src/riskaware_pruning/models/` | MIT, Copyright (c) 2021 THUML @ Tsinghua University | **Not included.** Users clone it into `external/Time-Series-Library` (tested commit `28f2bedab3fa3497e9a8cd2e84537ffcbfddc029`) |
| [PyTorch](https://pytorch.org) | modeling, training, pruning | BSD-3-Clause | pip dependency |
| [NumPy](https://numpy.org), [pandas](https://pandas.pydata.org) | data handling | BSD-3-Clause | pip dependency |
| [PyYAML](https://pyyaml.org) | configs | MIT | pip dependency |
| [yfinance](https://github.com/ranaroussi/yfinance) | data download (optional) | Apache-2.0 | pip dependency |
| [einops](https://github.com/arogozhnikov/einops), [reformer-pytorch](https://github.com/lucidrains/reformer-pytorch), [local-attention](https://github.com/lucidrains/local-attention) | imported by TSLib layers (optional) | MIT | pip dependency |
| [SciPy](https://scipy.org), [Matplotlib](https://matplotlib.org) | statistics and figures (optional) | BSD-3-Clause; Matplotlib license (PSF-based) | pip dependency |
| [CodeCarbon](https://github.com/mlco2/codecarbon) | energy / CO2 estimates (optional) | MIT | pip dependency |
| [Torch-Pruning](https://github.com/VainF/Torch-Pruning) | `DepGraph` structural baseline (optional) | MIT | pip dependency |

## Data

Market data is downloaded from Yahoo Finance through `yfinance` and is **not redistributed** in this
repository. Yahoo Finance data is subject to Yahoo's terms of service. Users are responsible for their
own use of the downloaded data.

## Algorithmic references (no code copied)

- First-order Taylor importance: P. Molchanov, A. Mallya, S. Tyree, I. Frosio, J. Kautz,
  "Importance Estimation for Neural Network Pruning", CVPR 2019.
- LAMP: J. Lee, S. Park, S. Mo, S. Ahn, J. Shin, "Layer-adaptive Sparsity for the Magnitude-based Pruning",
  ICLR 2021. Implemented here at structured-group granularity.
- DepGraph: G. Fang, X. Ma, M. Song, M. B. Mi, X. Wang, "DepGraph: Towards Any Structural Pruning",
  CVPR 2023 (used through Torch-Pruning).
- StockMixer: J. Fan, Y. Shen, "StockMixer: A Simple Yet Strong MLP-Based Architecture for Stock Price
  Forecasting", AAAI 2024. `src/riskaware_pruning/models/stockmixer.py` is a local, single-series
  StockMixer-*style* MLP-mixer written for this study. It is not the official implementation.
