"""PyTorch datasets for fixed-lookback financial forecasting windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from riskaware_pruning.data.features import infer_feature_columns
from riskaware_pruning.data.schema import DATE_COLUMN, SPLIT_COLUMN, TARGET_PREFIX, TICKER_COLUMN, target_horizon_from_column


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset metadata needed to recreate a windowed dataset."""

    feature_columns: list[str]
    target_column: str
    lookback: int
    label_len: int = 0
    pred_len: int = 1
    features_mode: str = 'MS'
    tslib_compat: bool = False
    feature_means: list[float] | None = None
    feature_stds: list[float] | None = None
    target_feature_index: int | None = None


@dataclass(frozen=True)
class TSLibInputSetup:
    """Resolved TSLib input columns and any safe future-target handling."""

    frame: pd.DataFrame
    input_columns: list[str]
    target_feature_index: int | None
    target_scale_column: str | None


def dataset_window_config(model_config: dict[str, Any], tslib_compat: bool = True) -> dict[str, Any]:
    """Resolve the window configuration used by a model config."""
    tslib_config = dict(model_config.get('tslib', {}))
    return {
        'label_len': int(model_config.get('label_len', tslib_config.get('label_len', 0))),
        'pred_len': int(model_config.get('prediction_length', model_config.get('pred_len', tslib_config.get('pred_len', 1)))),
        'features_mode': str(model_config.get('features', tslib_config.get('features', 'MS'))).upper(),
        'tslib_compat': bool(tslib_compat),
    }


def validate_tslib_future_target_compatibility(
    *,
    target_column: str,
    features_mode: str,
    tslib_compat: bool,
    context: str,
    label_len: int | None = None,
) -> None:
    """Reject only future-target setups that would still leak via decoder history."""
    if not tslib_compat:
        return
    if target_horizon_from_column(target_column) is None:
        return
    if label_len not in (None, 0):
        raise ValueError(
            f'{context} cannot use future-derived target {target_column!r} with label_len={label_len}. '
            'The leakage-safe future-target path requires label_len=0 so decoder inputs never include '
            'future-derived target values.'
        )


def observed_target_column(target_column: str) -> str:
    """Return the leakage-safe observed-target feature column for a future target."""
    return f'observed_{target_column}'


def resolve_tslib_input_setup(
    frame: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: list[str] | None,
    features_mode: str,
    label_len: int,
    tslib_compat: bool,
) -> TSLibInputSetup:
    """Resolve TSLib inputs, inserting a leakage-safe observed target when needed."""
    if not tslib_compat:
        return TSLibInputSetup(
            frame=frame.copy(),
            input_columns=list(feature_columns or infer_feature_columns(frame, target_column)),
            target_feature_index=None,
            target_scale_column=None,
        )

    mode = str(features_mode).upper()
    if mode not in {'S', 'M', 'MS'}:
        raise ValueError(f'Unsupported TSLib feature mode {features_mode!r}.')

    base_features = [column for column in list(feature_columns or infer_feature_columns(frame, target_column)) if column != target_column]
    future_horizon = target_horizon_from_column(target_column)
    if future_horizon is None:
        if mode == 'S':
            input_columns = [target_column]
        else:
            input_columns = [*base_features, target_column]
        return TSLibInputSetup(
            frame=frame.copy(),
            input_columns=input_columns,
            target_feature_index=input_columns.index(target_column),
            target_scale_column=target_column,
        )

    validate_tslib_future_target_compatibility(
        target_column=target_column,
        features_mode=mode,
        tslib_compat=True,
        context='resolve_tslib_input_setup',
        label_len=label_len,
    )
    prepared = frame.copy()
    observed_column = observed_target_column(target_column)
    prepared[observed_column] = prepared.groupby(TICKER_COLUMN, sort=False)[target_column].shift(future_horizon)
    prepared = prepared.dropna(subset=[observed_column, target_column]).reset_index(drop=True)
    if mode == 'S':
        input_columns = [observed_column]
    else:
        input_columns = [*base_features, observed_column]
    return TSLibInputSetup(
        frame=prepared,
        input_columns=input_columns,
        target_feature_index=input_columns.index(observed_column),
        target_scale_column=observed_column,
    )


def _daily_time_features(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Match TSLib timeF features for daily/business-daily data."""
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.stack(
        [
            index.dayofweek.to_numpy(dtype=np.float32) / 6.0 - 0.5,
            (index.day.to_numpy(dtype=np.float32) - 1.0) / 30.0 - 0.5,
            (index.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.0 - 0.5,
        ],
        axis=1,
    ).astype(np.float32)


def _standardize_columns(
    frame: pd.DataFrame,
    columns: list[str],
    train_split: str = 'train',
) -> tuple[pd.DataFrame, list[float] | None, list[float] | None]:
    """Apply TSLib-style scaling fitted only on the train split."""
    if SPLIT_COLUMN not in frame.columns:
        return frame.copy(), None, None

    data = frame.copy()
    train_mask = data[SPLIT_COLUMN].astype(str) == train_split
    if not bool(train_mask.any()):
        return data, None, None

    for column in columns:
        data[column] = data[column].astype('float64')
    train_values = data.loc[train_mask, columns]
    means = train_values.mean(axis=0)
    stds = train_values.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)
    standardized = (data[columns] - means) / stds
    for column in columns:
        data[column] = standardized[column].astype('float64')
    return data, [float(means[col]) for col in columns], [float(stds[col]) for col in columns]


def _resolve_input_columns(
    frame: pd.DataFrame,
    target_column: str,
    feature_columns: list[str] | None,
    features_mode: str,
    tslib_compat: bool,
) -> list[str]:
    if not tslib_compat:
        return list(feature_columns or infer_feature_columns(frame, target_column))

    mode = str(features_mode).upper()
    if mode not in {'S', 'M', 'MS'}:
        raise ValueError(f'Unsupported TSLib feature mode {features_mode!r}.')

    base_features = [column for column in list(feature_columns or infer_feature_columns(frame, target_column)) if column != target_column]
    if mode == 'S':
        return [target_column]
    return [*base_features, target_column]


def _split_frames_with_overlap(frame: pd.DataFrame, lookback: int, tslib_compat: bool) -> dict[str, pd.DataFrame]:
    """Recreate TSLib-style split borders with seq_len overlap into val/test."""
    if not tslib_compat:
        return {
            str(split_name): split_frame.copy()
            for split_name, split_frame in frame.groupby(SPLIT_COLUMN, sort=False)
        }

    split_frames: dict[str, list[pd.DataFrame]] = {}
    for _, group in frame.groupby(TICKER_COLUMN, sort=False):
        ordered = group.sort_values(DATE_COLUMN).reset_index(drop=True)
        split_order = list(dict.fromkeys(ordered[SPLIT_COLUMN].astype(str).tolist()))
        for split_index, split_name in enumerate(split_order):
            positions = np.flatnonzero((ordered[SPLIT_COLUMN].astype(str) == split_name).to_numpy())
            if positions.size == 0:
                continue
            start = int(positions[0])
            end = int(positions[-1]) + 1
            overlap_start = start if split_index == 0 else max(0, start - lookback)
            split_frames.setdefault(split_name, []).append(ordered.iloc[overlap_start:end].copy())

    return {
        split_name: pd.concat(parts, ignore_index=True)
        for split_name, parts in split_frames.items()
        if parts
    }


class ForecastWindowDataset(Dataset[dict[str, torch.Tensor | str]]):
    """Fixed-length windows with optional TSLib decoder targets."""

    def __init__(
        self,
        frame: pd.DataFrame,
        feature_columns: Iterable[str],
        target_column: str,
        lookback: int = 60,
        label_len: int = 0,
        pred_len: int = 1,
        features_mode: str = 'MS',
        tslib_compat: bool = False,
        target_feature_index: int | None = None,
        target_sequence_column: str | None = None,
    ) -> None:
        if lookback < 1:
            raise ValueError('lookback must be at least 1')
        if label_len < 0:
            raise ValueError('label_len must be non-negative')
        if pred_len < 1:
            raise ValueError('pred_len must be at least 1')
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.lookback = int(lookback)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.features_mode = str(features_mode).upper()
        self.tslib_compat = bool(tslib_compat)
        self.target_feature_index = target_feature_index
        self.target_sequence_column = target_sequence_column
        required = {DATE_COLUMN, TICKER_COLUMN, target_column, *self.feature_columns}
        if target_sequence_column is not None:
            required.add(target_sequence_column)
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f'Missing required dataset columns: {missing}')

        self.frame = frame.sort_values([TICKER_COLUMN, DATE_COLUMN]).reset_index(drop=True)
        self.features = np.array(self.frame[self.feature_columns], dtype=np.float32, copy=True)
        self.targets = np.array(self.frame[target_column], dtype=np.float32, copy=True)
        self.target_sequence = (
            np.array(self.frame[target_sequence_column], dtype=np.float32, copy=True)
            if target_sequence_column is not None
            else None
        )
        self.time_features = _daily_time_features(self.frame[DATE_COLUMN])
        self.window_index: list[tuple[int, int, int, int, int]] = []
        for _, group in self.frame.groupby(TICKER_COLUMN, sort=False):
            positions = group.index.to_numpy()
            if self.tslib_compat:
                available = len(positions) - self.lookback - self.pred_len + 1
                if available <= 0:
                    continue
                for start_offset in range(available):
                    s_begin = start_offset
                    s_end = s_begin + self.lookback
                    r_begin = s_end - self.label_len
                    r_end = r_begin + self.label_len + self.pred_len
                    x_start = int(positions[s_begin])
                    x_end = int(positions[s_end - 1]) + 1
                    y_start = int(positions[r_begin])
                    y_end = int(positions[r_end - 1]) + 1
                    target_idx = int(positions[r_end - 1])
                    self.window_index.append((x_start, x_end, y_start, y_end, target_idx))
            else:
                if len(positions) < self.lookback:
                    continue
                for offset in range(self.lookback - 1, len(positions)):
                    start = int(positions[offset - self.lookback + 1])
                    end = int(positions[offset]) + 1
                    target_idx = int(positions[offset])
                    self.window_index.append((start, end, target_idx, target_idx + 1, target_idx))

    def __len__(self) -> int:
        return len(self.window_index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        x_start, x_end, y_start, y_end, target_idx = self.window_index[idx]
        x = torch.from_numpy(self.features[x_start:x_end])
        x_mark = torch.from_numpy(self.time_features[x_start:x_end])
        row = self.frame.iloc[target_idx]
        batch: dict[str, torch.Tensor | str] = {
            'x': x,
            'x_mark': x_mark,
            'date': str(row[DATE_COLUMN].date() if hasattr(row[DATE_COLUMN], 'date') else row[DATE_COLUMN]),
            'ticker': str(row[TICKER_COLUMN]),
        }
        if self.tslib_compat:
            y_values = np.array(self.features[y_start:y_end], dtype=np.float32, copy=True)
            if self.target_sequence is not None and self.target_feature_index is not None:
                y_values[:, self.target_feature_index] = self.target_sequence[y_start:y_end]
            batch['y'] = torch.from_numpy(y_values)
            batch['y_mark'] = torch.from_numpy(self.time_features[y_start:y_end])
        else:
            batch['y'] = torch.tensor([self.targets[target_idx]], dtype=torch.float32)
        return batch


def build_split_datasets(
    frame: pd.DataFrame,
    target_column: str,
    lookback: int = 60,
    feature_columns: list[str] | None = None,
    label_len: int = 0,
    pred_len: int = 1,
    features_mode: str = 'MS',
    standardize_features: bool = True,
    tslib_compat: bool = False,
) -> tuple[dict[str, ForecastWindowDataset], DatasetSpec]:
    """Build one windowed dataset per split label."""
    input_setup = resolve_tslib_input_setup(
        frame,
        target_column=target_column,
        feature_columns=feature_columns,
        features_mode=features_mode,
        label_len=label_len,
        tslib_compat=tslib_compat,
    )
    features = input_setup.input_columns
    source_frame = input_setup.frame
    if standardize_features:
        prepared_frame, feature_means, feature_stds = _standardize_columns(source_frame, features)
    else:
        prepared_frame = source_frame.copy()
        feature_means = None
        feature_stds = None

    target_sequence_column: str | None = None
    if tslib_compat and input_setup.target_feature_index is not None and target_column not in features:
        if feature_means is not None and feature_stds is not None:
            mean = float(feature_means[input_setup.target_feature_index])
            std = float(feature_stds[input_setup.target_feature_index])
            target_sequence_column = '__tslib_target_scaled__'
            prepared_frame[target_sequence_column] = (
                (prepared_frame[target_column].astype('float64') - mean) / std
            ).astype('float64')
        else:
            target_sequence_column = target_column

    datasets: dict[str, ForecastWindowDataset] = {}
    for split_name, split_frame in _split_frames_with_overlap(prepared_frame, lookback, tslib_compat).items():
        datasets[str(split_name)] = ForecastWindowDataset(
            split_frame,
            features,
            target_column,
            lookback=lookback,
            label_len=label_len,
            pred_len=pred_len,
            features_mode=features_mode,
            tslib_compat=tslib_compat,
            target_feature_index=input_setup.target_feature_index,
            target_sequence_column=target_sequence_column,
        )
    return datasets, DatasetSpec(
        feature_columns=features,
        target_column=target_column,
        lookback=lookback,
        label_len=label_len,
        pred_len=pred_len,
        features_mode=str(features_mode).upper(),
        tslib_compat=tslib_compat,
        feature_means=feature_means,
        feature_stds=feature_stds,
        target_feature_index=input_setup.target_feature_index,
    )


def build_dataloader(
    dataset: ForecastWindowDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    """Build a standard PyTorch dataloader for a window dataset."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
