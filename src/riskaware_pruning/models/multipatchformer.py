"""MultiPatchFormer adapter.

Uses TSLib `models.MultiPatchFormer.Model` from https://github.com/thuml/Time-Series-Library.
"""

from __future__ import annotations

from riskaware_pruning.models.tslib_common import TSLibForecastingAdapter


class MultiPatchFormerAdapter(TSLibForecastingAdapter):
    """Thin local wrapper around TSLib MultiPatchFormer."""

    model_name = 'multipatchformer'
    tslib_class_path = 'models.MultiPatchFormer.Model'
