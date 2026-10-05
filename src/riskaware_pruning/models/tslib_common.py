"""Shared utilities for thin TSLib forecasting adapters.

The local adapters intentionally do not reimplement forecasting backbones. They
resolve a TSLib `Model` class, translate this repository's config keys into the
attribute-style config object TSLib expects, and call the TSLib module.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
from torch import nn

from riskaware_pruning.models.base import ForecastingModel

TSLIB_REFERENCE_URL = 'https://github.com/thuml/Time-Series-Library'
# Repository root when running from a source checkout (src/riskaware_pruning/models/).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
#: TSLib checkout; override with the TSLIB_ROOT environment variable.
DEFAULT_TSLIB_ROOT = Path(os.environ.get('TSLIB_ROOT', PROJECT_ROOT / 'external' / 'Time-Series-Library'))

COMMON_TSLIB_DEFAULTS: dict[str, Any] = {
    'task_name': 'long_term_forecast',
    'data': 'custom',
    'features': 'MS',
    'seq_len': 60,
    'label_len': 48,
    'pred_len': 1,
    'enc_in': 7,
    'dec_in': 7,
    'c_out': 7,
    'output_attention': False,
    'moving_avg': 25,
    'factor': 1,
    'distil': True,
    'dropout': 0.1,
    'embed': 'timeF',
    'freq': 'd',
    'activation': 'gelu',
    'e_layers': 2,
    'd_layers': 1,
    'd_model': 512,
    'd_ff': 2048,
    'n_heads': 8,
    'top_k': 5,
    'num_kernels': 6,
    'channel_independence': 1,
    'decomp_method': 'moving_avg',
    'use_norm': 1,
    'down_sampling_layers': 0,
    'down_sampling_window': 1,
    'down_sampling_method': None,
    'patch_len': 16,
    'stride': 8,
    'inverse': False,
    'use_amp': False,
    'num_class': 0,
    'seasonal_patterns': 'Monthly',
}


def import_class(class_path: str) -> type[nn.Module]:
    """Import a class from a dotted module path."""
    module_name, class_name = class_path.rsplit('.', 1)
    top_level_module = module_name.split('.', 1)[0]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != top_level_module or not DEFAULT_TSLIB_ROOT.exists():
            raise
        tslib_root = str(DEFAULT_TSLIB_ROOT.resolve())
        if tslib_root not in sys.path:
            sys.path.insert(0, tslib_root)
        module = importlib.import_module(module_name)
    klass = getattr(module, class_name)
    if not isinstance(klass, type):
        raise TypeError(f'{class_path} did not resolve to a class.')
    return klass


def build_tslib_namespace(local_config: dict[str, Any], class_path: str) -> SimpleNamespace:
    """Translate local config keys into the attribute namespace TSLib expects."""
    cfg = dict(COMMON_TSLIB_DEFAULTS)
    cfg.update(local_config.get('tslib', {}))

    input_dim = local_config.get('input_dim')
    if input_dim is None:
        raise ValueError('Model config requires input_dim after preprocessing feature inference.')
    output_dim = int(local_config.get('output_dim', 1))
    requested_c_out = local_config.get('tslib_c_out')
    lookback = int(local_config.get('lookback', local_config.get('seq_len', cfg['seq_len'])))
    prediction_length = int(local_config.get('prediction_length', local_config.get('pred_len', cfg['pred_len'])))

    if requested_c_out is None:
        c_out = output_dim
    elif isinstance(requested_c_out, str):
        requested_key = requested_c_out.strip().lower()
        if requested_key in {'enc_in', 'input_dim', 'auto'}:
            c_out = int(input_dim)
        else:
            c_out = int(requested_key)
    else:
        c_out = int(requested_c_out)

    cfg.update(
        {
            'task_name': local_config.get('task_name', cfg['task_name']),
            'seq_len': lookback,
            'label_len': int(local_config.get('label_len', min(cfg['label_len'], lookback))),
            'pred_len': prediction_length,
            'enc_in': int(input_dim),
            'dec_in': int(local_config.get('dec_in', input_dim)),
            'c_out': c_out,
            'class_path': class_path,
        }
    )
    return SimpleNamespace(**cfg)


class MissingTSLibBackbone(nn.Module):
    """Documented placeholder used only when the requested TSLib class is unavailable."""

    def __init__(self, class_path: str, import_error: Exception) -> None:
        super().__init__()
        self.class_path = class_path
        self.import_error = import_error

    def forward(self, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            f'Could not import TSLib class {self.class_path}. Install or expose '
            f'{TSLIB_REFERENCE_URL} on PYTHONPATH. This placeholder does not '
            'implement a forecasting architecture. Original import error: '
            f'{self.import_error}'
        )


class TSLibForecastingAdapter(ForecastingModel):
    """Base class for TSLib-backed forecasting adapters."""

    tslib_class_path: ClassVar[str]
    model_name: ClassVar[str] = 'tslib_model'

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.tslib_config = build_tslib_namespace(config, self.tslib_class_path)
        self.input_dim = int(self.tslib_config.enc_in)
        self.output_dim = int(config.get('output_dim', self.tslib_config.c_out))
        self.tslib_output_dim = int(self.tslib_config.c_out)
        self.label_len = int(self.tslib_config.label_len)
        self.pred_len = int(self.tslib_config.pred_len)
        self.features_mode = str(getattr(self.tslib_config, 'features', 'MS')).upper()
        self.time_feature_dim = int(config.get('time_feature_dim', 3))
        aggregate_output = config.get('aggregate_output')
        normalized_aggregate = str(aggregate_output).strip().lower() if aggregate_output is not None else ''
        if normalized_aggregate in {'', 'none', 'null', 'false'}:
            self.aggregate_output: str | None = None
        elif normalized_aggregate == 'sum':
            self.aggregate_output = 'sum'
        else:
            raise ValueError(f'Unsupported aggregate_output={aggregate_output!r}; supported: sum')
        aggregate_steps = int(config.get('aggregate_steps', self.pred_len))
        if aggregate_steps < 1 or aggregate_steps > self.pred_len:
            raise ValueError(f'aggregate_steps must be in [1, {self.pred_len}], got {aggregate_steps}')
        self.aggregate_steps = aggregate_steps
        self.output_head: nn.Module | None = None
        head_spec = config.get('output_head')
        if head_spec is None or head_spec is False:
            self.output_head = None
        elif isinstance(head_spec, str):
            normalized = head_spec.strip().lower()
            if normalized in {'', 'none', 'null'}:
                self.output_head = None
            elif normalized == 'linear':
                self.output_head = nn.Linear(self.tslib_output_dim, self.output_dim)
            else:
                raise ValueError(f'Unknown output_head={head_spec!r}; supported: linear')
        else:
            raise TypeError('output_head must be a string (e.g. "linear") or omitted.')

        self.import_error: Exception | None = None
        try:
            model_class = import_class(self.tslib_class_path)
            self.backbone = model_class(self.tslib_config)
        except Exception as exc:  # noqa: BLE001 - the error is re-raised on forward with context.
            self.import_error = exc
            self.backbone = MissingTSLibBackbone(self.tslib_class_path, exc)

    def get_wrapper_diagnostics(self) -> dict[str, Any]:
        """Return resolved wrapper translation details for saved metadata."""
        return {
            'underlying_tslib_class_path': self.tslib_class_path,
            'translated_shape_fields': {
                'lookback': 'seq_len',
                'prediction_length': 'pred_len',
                'input_dim': 'enc_in',
                'dec_in': 'dec_in',
                'tslib_c_out': 'c_out',
                'output_dim': 'output_head_or_output_slice',
            },
            'resolved_pred_len': self.pred_len,
            'resolved_label_len': self.label_len,
            'resolved_features_mode': self.features_mode,
            'resolved_c_out': self.tslib_output_dim,
            'resolved_input_dim': self.input_dim,
            'resolved_output_dim': self.output_dim,
            'uses_custom_output_head': self.output_head is not None,
            'aggregate_output': self.aggregate_output,
            'aggregate_steps': self.aggregate_steps,
        }

    def _as_batch_tensor(self, value: Any, reference: torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(value):
            return value.to(device=reference.device, dtype=reference.dtype)
        return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)

    def _build_decoder_input(
        self,
        batch: dict[str, torch.Tensor] | torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        if isinstance(batch, dict) and 'y' in batch:
            y = self._as_batch_tensor(batch['y'], x)
            if y.ndim == 3 and y.shape[-1] == self.input_dim:
                known = y[:, :self.label_len, :] if self.label_len > 0 else y[:, :0, :]
                zeros = torch.zeros(batch_size, self.pred_len, self.input_dim, dtype=x.dtype, device=x.device)
                return torch.cat([known, zeros], dim=1)

        known = x[:, -self.label_len:, :] if self.label_len > 0 else x[:, :0, :]
        zeros = torch.zeros(batch_size, self.pred_len, self.input_dim, dtype=x.dtype, device=x.device)
        return torch.cat([known, zeros], dim=1)

    def _build_zero_time_marks(
        self,
        batch_size: int,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, length, self.time_feature_dim, device=device, dtype=dtype)

    def _encoder_time_marks(
        self,
        batch: dict[str, torch.Tensor] | torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(batch, dict) and 'x_mark' in batch:
            marks = batch['x_mark']
            if not torch.is_tensor(marks):
                marks = torch.as_tensor(marks)
            marks = marks.to(device=x.device, dtype=x.dtype)
            if marks.ndim != 3 or marks.shape[:2] != x.shape[:2]:
                raise ValueError(
                    f'Expected x_mark with shape [batch, lookback, time_features], got {tuple(marks.shape)}'
                )
            return marks
        return self._build_zero_time_marks(x.shape[0], x.shape[1], x.device, x.dtype)

    def _decoder_time_marks(
        self,
        batch: dict[str, torch.Tensor] | torch.Tensor,
        x_mark_enc: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(batch, dict) and 'y_mark' in batch:
            marks = batch['y_mark']
            if not torch.is_tensor(marks):
                marks = torch.as_tensor(marks)
            return marks.to(device=x_mark_enc.device, dtype=x_mark_enc.dtype)
        if isinstance(batch, dict) and 'x_mark_dec' in batch:
            marks = batch['x_mark_dec']
            if not torch.is_tensor(marks):
                marks = torch.as_tensor(marks)
            return marks.to(device=x_mark_enc.device, dtype=x_mark_enc.dtype)

        known = x_mark_enc[:, -self.label_len:, :] if self.label_len > 0 else x_mark_enc[:, :0, :]
        if self.pred_len <= 0:
            return known
        if x_mark_enc.shape[1] == 0:
            future = self._build_zero_time_marks(x_mark_enc.shape[0], self.pred_len, x_mark_enc.device, x_mark_enc.dtype)
        else:
            future = x_mark_enc[:, -1:, :].repeat(1, self.pred_len, 1)
        return torch.cat([known, future], dim=1)

    def _apply_output_aggregation(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.aggregate_output is None:
            return tensor
        if self.aggregate_output != 'sum':
            raise ValueError(f'Unsupported aggregate_output={self.aggregate_output!r}')
        if tensor.ndim == 3:
            return tensor[:, :self.aggregate_steps, :].sum(dim=1)
        if tensor.ndim == 2:
            return tensor[:, :self.aggregate_steps].sum(dim=1, keepdim=True)
        raise ValueError(f'Cannot aggregate tensor with shape {tuple(tensor.shape)}')

    def _slice_output(self, output: torch.Tensor) -> torch.Tensor:
        if output.ndim == 2:
            output = output.unsqueeze(1)
        elif output.ndim != 3:
            output = output.reshape(output.shape[0], self.pred_len, -1)

        output = output[:, -self.pred_len:, :]
        if self.output_head is not None:
            if output.shape[-1] != self.output_head.in_features:
                raise ValueError(
                    f'Output head expects {self.output_head.in_features} features, got {output.shape[-1]}. '
                    'This usually means the TSLib backbone is not configured to output the expected channel count. '
                    'Consider setting `tslib_c_out: enc_in` for TSLib models that de-normalize per input-channel.'
                )
            output = self.output_head(output)
        else:
            f_dim = -1 if self.features_mode == 'MS' else 0
            output = output[:, :, f_dim:]

        if self.aggregate_output is not None:
            return self._apply_output_aggregation(output)

        if output.ndim == 3 and output.shape[1] == 1:
            output = output[:, 0, :]
        return output

    def loss_target(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Return the TSLib-comparable target tensor for loss and metrics."""
        if not isinstance(batch, dict) or 'y' not in batch:
            raise ValueError('TSLib adapters require a batch dictionary containing `y`.')
        reference = batch['x'] if torch.is_tensor(batch.get('x')) else next(self.parameters())
        y = self._as_batch_tensor(batch['y'], reference)
        if y.ndim == 2:
            return self._apply_output_aggregation(y) if self.aggregate_output is not None else y
        f_dim = -1 if self.features_mode == 'MS' else 0
        target = y[:, -self.pred_len:, f_dim:]
        if self.aggregate_output is not None:
            return self._apply_output_aggregation(target)
        if target.ndim == 3 and target.shape[1] == 1:
            target = target[:, 0, :]
        return target

    def forward(self, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Run the TSLib backbone and return the sliced forecast tensor."""
        x = batch['x'] if isinstance(batch, dict) else batch
        if x.ndim != 3:
            raise ValueError(f'Expected x with shape [batch, lookback, features], got {tuple(x.shape)}')
        if x.shape[-1] != self.input_dim:
            raise ValueError(f'Expected {self.input_dim} features, got {x.shape[-1]}')

        x_mark_enc = self._encoder_time_marks(batch, x)
        x_dec = self._build_decoder_input(batch, x)
        x_mark_dec = self._decoder_time_marks(batch, x_mark_enc)

        try:
            output = self.backbone(x, x_mark_enc, x_dec, x_mark_dec)
        except TypeError:
            output = self.backbone(x)
        if isinstance(output, tuple):
            output = output[0]
        return self._slice_output(output)
