"""Temporal Fusion Transformer adapter.

Uses TSLib `models.TemporalFusionTransformer.Model` from https://github.com/thuml/Time-Series-Library.
"""

from __future__ import annotations

from riskaware_pruning.models.tslib_common import TSLibForecastingAdapter


class TFTAdapter(TSLibForecastingAdapter):
    """Thin local wrapper around TSLib Temporal Fusion Transformer."""

    model_name = 'tft'
    tslib_class_path = 'models.TemporalFusionTransformer.Model'
