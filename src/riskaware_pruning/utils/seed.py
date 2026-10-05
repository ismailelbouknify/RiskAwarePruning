"""Reproducibility helpers."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


DEFAULT_EVALUATION_SEED = 2021


def configure_deterministic_evaluation(seed: int = DEFAULT_EVALUATION_SEED) -> None:
    """Force a single deterministic evaluation setup shared by every evaluator.

    This is the one place that seeds Python/NumPy/PyTorch and disables
    nondeterministic CuDNN kernel selection before running a model in eval
    mode. It must be called before dense and pruned evaluation alike so that
    both sides of a dense-consistency check are produced under the exact same
    conditions.
    """
    set_seed(seed, deterministic=True)
    if hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
