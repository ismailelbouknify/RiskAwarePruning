"""Chronological train/validation/test split helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from riskaware_pruning.data.schema import DATE_COLUMN, DEFAULT_SPLITS, SPLIT_COLUMN, SplitRange


def split_ranges_from_config(config: dict[str, Any] | None) -> dict[str, SplitRange]:
    """Convert a config mapping into SplitRange objects."""
    if not config:
        return DEFAULT_SPLITS
    ranges: dict[str, SplitRange] = {}
    for name, bounds in config.items():
        ranges[name] = SplitRange(start=str(bounds['start']), end=str(bounds['end']))
    return ranges


def assign_chronological_splits(
    frame: pd.DataFrame,
    split_ranges: dict[str, SplitRange] | None = None,
    drop_unassigned: bool = True,
) -> pd.DataFrame:
    """Assign train/val/test labels by inclusive date ranges."""
    ranges = split_ranges or DEFAULT_SPLITS
    data = frame.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    data[SPLIT_COLUMN] = None
    for split_name, bounds in ranges.items():
        start = pd.Timestamp(bounds.start)
        end = pd.Timestamp(bounds.end)
        mask = (data[DATE_COLUMN] >= start) & (data[DATE_COLUMN] <= end)
        data.loc[mask, SPLIT_COLUMN] = split_name
    if drop_unassigned:
        data = data[data[SPLIT_COLUMN].notna()].copy()
    return data.reset_index(drop=True)
