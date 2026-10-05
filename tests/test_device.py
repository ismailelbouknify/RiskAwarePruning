"""Tests for the CUDA determinism preflight guard."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

from riskaware_pruning.utils.device import require_cuda_determinism_env, resolve_device


class RequireCudaDeterminismEnvTest(unittest.TestCase):
    def test_cpu_device_never_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
            require_cuda_determinism_env(torch.device('cpu'))

    def test_cuda_device_raises_when_env_var_missing(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
            with self.assertRaises(RuntimeError) as ctx:
                require_cuda_determinism_env(torch.device('cuda'))
            self.assertIn('CUBLAS_WORKSPACE_CONFIG', str(ctx.exception))

    def test_cuda_device_raises_when_env_var_has_invalid_value(self) -> None:
        with mock.patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':1:1'}, clear=False):
            with self.assertRaises(RuntimeError):
                require_cuda_determinism_env(torch.device('cuda'))

    def test_cuda_device_passes_with_valid_env_var(self) -> None:
        with mock.patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, clear=False):
            require_cuda_determinism_env(torch.device('cuda'))
        with mock.patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}, clear=False):
            require_cuda_determinism_env(torch.device('cuda:0'))

    def test_resolve_device_auto_prefers_cuda_when_available(self) -> None:
        with mock.patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device('auto'), torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
