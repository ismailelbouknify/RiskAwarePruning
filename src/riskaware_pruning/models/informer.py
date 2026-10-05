"""Informer adapter.

Uses TSLib `models.Informer.Model` from https://github.com/thuml/Time-Series-Library.
"""

from __future__ import annotations

from riskaware_pruning.models.tslib_common import TSLibForecastingAdapter


class InformerAdapter(TSLibForecastingAdapter):
    """Thin local wrapper around TSLib Informer."""

    model_name = 'informer'
    tslib_class_path = 'models.Informer.Model'
