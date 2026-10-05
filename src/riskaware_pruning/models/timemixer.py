"""TimeMixer adapter.

Uses TSLib `models.TimeMixer.Model` from https://github.com/thuml/Time-Series-Library.
"""

from __future__ import annotations

from riskaware_pruning.models.tslib_common import TSLibForecastingAdapter


class TimeMixerAdapter(TSLibForecastingAdapter):
    """Thin local wrapper around TSLib TimeMixer."""

    model_name = 'timemixer'
    tslib_class_path = 'models.TimeMixer.Model'
