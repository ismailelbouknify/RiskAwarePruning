"""TimesNet adapter.

Uses TSLib `models.TimesNet.Model` from https://github.com/thuml/Time-Series-Library.
"""

from __future__ import annotations

from riskaware_pruning.models.tslib_common import TSLibForecastingAdapter


class TimesNetAdapter(TSLibForecastingAdapter):
    """Thin local wrapper around TSLib TimesNet."""

    model_name = 'timesnet'
    tslib_class_path = 'models.TimesNet.Model'
