# Time-Series-Library (vendored subset)

This directory contains the subset of [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
(THUML, Tsinghua University; MIT License, see `LICENSE`) needed by the TimeMixer, TimesNet, Informer,
MultiPatchFormer and TFT adapters in `src/riskaware_pruning/models/`.

- Upstream commit: `28f2bedab3fa3497e9a8cd2e84537ffcbfddc029`.
- Files: `models/{TimeMixer,TimesNet,Informer,MultiPatchFormer,TemporalFusionTransformer}.py`, their
  imported `layers/` modules, and `utils/masking.py`.
- Local modifications used for all experiments are listed in `LOCAL_MODIFICATIONS.patch` (diff against the
  upstream commit): manual circular padding in `TokenEmbedding`/`ConvLayer`, a minimum sampling budget in
  `ProbAttention`, TimeMixer temporal-mark alignment for odd down-sampled lengths, MultiPatchFormer patch
  padding for a 60-step look-back, and TFT support for custom datasets.

Checkpoints trained with these files are not guaranteed to load or behave identically with an unmodified
upstream checkout.
