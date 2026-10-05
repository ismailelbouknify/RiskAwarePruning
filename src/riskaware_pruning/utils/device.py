"""Device selection helpers."""

from __future__ import annotations

import os

import torch

# CPU is the recommended device for final results (see AGENTS.md). These are the
# only two values NVIDIA documents as making cuBLAS matmul/attention kernels
# deterministic; see https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
VALID_CUBLAS_WORKSPACE_CONFIGS = frozenset({':4096:8', ':16:8'})


def resolve_device(device: str = 'auto') -> torch.device:
    """Resolve an explicit or automatic torch device string."""
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def require_cuda_determinism_env(device: torch.device) -> None:
    """Fail fast if a CUDA device is selected without a deterministic cuBLAS workspace.

    `configure_deterministic_evaluation` (src/riskaware_pruning/utils/seed.py) calls
    `torch.use_deterministic_algorithms(True, warn_only=True)`. With `warn_only=True`,
    cuBLAS/attention matmul kernels that have no deterministic implementation silently
    fall back to nondeterministic kernels and only emit a UserWarning -- they do not
    raise. `CUBLAS_WORKSPACE_CONFIG` must be set in the environment before the CUDA
    context is created for those kernels to run deterministically at all.

    Left unset, this was the exact cause of real dense-consistency failures on
    attention-heavy models (Informer, TimesNet): a full, expensive dense re-evaluation
    would run, then fail the strict tolerance check afterwards with a confusing
    mismatch instead of an immediate, actionable error. This check runs before that
    work starts. CPU is unaffected by this and is the recommended device for final
    results.
    """
    if device.type != 'cuda':
        return
    value = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if value in VALID_CUBLAS_WORKSPACE_CONFIGS:
        return
    raise RuntimeError(
        f'CUDA device requested but CUBLAS_WORKSPACE_CONFIG is not set to a deterministic '
        f'value (got {value!r}). Dense-consistency checks require deterministic cuBLAS '
        'kernels, and PyTorch silently falls back to nondeterministic ones without this. '
        'Set it before Python starts, e.g.:\n'
        '  export CUBLAS_WORKSPACE_CONFIG=:4096:8\n'
        'then re-run this command. CPU is the recommended device for final results and does '
        'not require this variable -- use --device cpu unless you specifically need CUDA. '
        'See AGENTS.md for details.'
    )
