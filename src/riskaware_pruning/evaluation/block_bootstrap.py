"""Circular moving-block bootstrap with Romano-Wolf multiplicity adjustment (IJF protocol).

One set of circular block indices per replication is applied to every series of
a dataset (architectures, seeds, methods, losses, regimes), so cross-sectional
dependence and the serial dependence of overlapping five-step targets survive
resampling. Intervals are pointwise 95% percentile intervals. Romano-Wolf
step-down p-values use recentred absolute studentized statistics; Monte Carlo
p-values are `(k + 1) / (B + 1)`.
"""

from __future__ import annotations

import numpy as np

REPLICATIONS = 5000
PRIMARY_BLOCK = 20
BLOCK_LENGTHS = (20, 5, 10, 40)  # primary first, then the sensitivity lengths
ALPHA = 0.05


def circular_block_counts(n: int, block: int, replications: int, rng: np.random.Generator) -> np.ndarray:
    """`(replications, n)` multiplicity of each origin in each circular moving-block resample of size n."""
    if not 1 <= block <= n:
        raise ValueError(f'block length must be in [1, {n}]; got {block}.')
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(replications, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(replications, -1)[:, :n] % n
    counts = np.zeros((replications, n), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(replications), n), index.ravel()), 1.0)
    return counts


def normalized_weights(counts: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Resample weights for means over `mask` (ratio estimator: the subset size varies by replication)."""
    weights = counts if mask is None else counts * np.asarray(mask, dtype=float)[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        return weights / weights.sum(axis=1, keepdims=True)


def percentile_interval(replicates: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise percentile interval over the replication axis (axis 0)."""
    return (np.nanpercentile(replicates, 100 * alpha / 2, axis=0),
            np.nanpercentile(replicates, 100 * (1 - alpha / 2), axis=0))


def romano_wolf(estimate: np.ndarray, replicates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap SE, pointwise recentred p-value and Romano-Wolf step-down adjusted p-value.

    `estimate` has shape (K,), `replicates` (B, K). The family is the K columns.
    A replication without any observation of a rare regime gives NaN in that
    column: it is ignored in the SE and pointwise p-value and contributes zero
    to the step-down maximum.
    """
    estimate = np.asarray(estimate, dtype=float)
    replicates = np.asarray(replicates, dtype=float)
    b = replicates.shape[0]
    valid = np.isfinite(replicates)
    if not (np.isfinite(estimate).all() and (valid.sum(axis=0) > 1).all()):
        raise ValueError('Romano-Wolf needs finite estimates and valid bootstrap replications.')
    se = np.nanstd(replicates, axis=0, ddof=1)
    if not (se > 0).all():
        raise ValueError('Romano-Wolf needs non-degenerate bootstrap statistics.')
    centred = np.where(valid, np.abs(replicates - estimate), -np.inf)
    p_pointwise = (np.sum(centred >= np.abs(estimate), axis=0) + 1) / (valid.sum(axis=0) + 1)
    t_boot = np.where(valid, centred, 0.0) / se
    t_obs = np.abs(estimate / se)
    order = np.argsort(-t_obs)
    p_adjusted = np.empty(len(estimate))
    previous = 0.0
    for rank, j in enumerate(order):
        p = (np.sum(t_boot[:, order[rank:]].max(axis=1) >= t_obs[j]) + 1) / (b + 1)
        previous = max(previous, p)
        p_adjusted[j] = previous
    return se, p_pointwise, p_adjusted
