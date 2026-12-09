"""Similarity and distance measures between embeddings (paper Sections 4 and 6.1).

* cosine similarity and equal-weight Euclidean distance on normalised vectors (Section 4);
* first-order Wasserstein / Earth Mover's distance between colour palettes (Section 6.1),
  with ground cost ``‖μk − νm‖₂`` in RGB space.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog
from scipy.spatial.distance import cdist


def _matrix(x: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError("Expected a 2-D array with at least one feature")
    if not np.isfinite(a).all():
        raise ValueError("Values must be finite")
    return a


def cosine_similarity_matrix(x: ArrayLike) -> NDArray[np.float64]:
    """Pairwise cosine similarity of the rows of ``x``.

    A row of zeros has similarity 0 with every other row and 1 with itself.
    """
    a = _matrix(x)
    scale = np.abs(a).max(axis=1, keepdims=True)
    a = a / np.where(scale > 0, scale, 1.0)
    norms = np.linalg.norm(a, axis=1)
    safe = np.where(norms > 0, norms, 1.0)
    unit = a / safe[:, None]
    sim = unit @ unit.T
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def euclidean_distance_matrix(x: ArrayLike) -> NDArray[np.float64]:
    """Pairwise Euclidean distance of the rows of ``x`` (all coordinates weighted equally)."""
    a = _matrix(x)
    d = cdist(a, a, metric="euclidean")
    np.fill_diagonal(d, 0.0)
    return d


def color_emd(
    centroids_a: ArrayLike, shares_a: ArrayLike, centroids_b: ArrayLike, shares_b: ArrayLike
) -> float:
    """Earth Mover's distance between two weighted colour palettes (in RGB units).

    Solves ``min Σ f_km c_km`` s.t. rows sum to ``p``, columns to ``q``, ``f ≥ 0``.
    Weights are renormalised to sum to 1.
    """
    ca, p = _palette(centroids_a, shares_a)
    cb, q = _palette(centroids_b, shares_b)
    cost = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    k, m = cost.shape
    a_eq = np.zeros((k + m, k * m))
    for i in range(k):
        a_eq[i, i * m : (i + 1) * m] = 1.0
    for j in range(m):
        a_eq[k + j, j::m] = 1.0
    b_eq = np.concatenate([p, q])
    res = linprog(cost.ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not res.success:  # pragma: no cover - balanced transport problems are always feasible
        raise RuntimeError(f"EMD optimisation failed: {res.message}")
    return float(max(res.fun, 0.0))


def _palette(
    centroids: ArrayLike, shares: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    colors = np.asarray(centroids, dtype=np.float64)
    weights = np.asarray(shares, dtype=np.float64)
    if colors.ndim != 2 or colors.shape[1] != 3 or not len(colors):
        raise ValueError("Centroids must be a nonempty (k, 3) RGB array")
    if weights.ndim != 1 or len(weights) != len(colors):
        raise ValueError("Each palette needs one share per centroid")
    if not np.isfinite(colors).all() or not np.isfinite(weights).all():
        raise ValueError("Palette values must be finite")
    if np.any(colors < 0) or np.any(colors > 255):
        raise ValueError("RGB centroids must be in [0, 255]")
    if np.any(weights < 0) or weights.max() <= 0:
        raise ValueError("Shares must be non-negative with a positive sum")
    weights = weights / weights.max()
    return colors, weights / weights.sum()


def color_emd_matrix(
    palettes: Sequence[tuple[ArrayLike, ArrayLike]],
) -> NDArray[np.float64]:
    """Pairwise colour EMD for a list of ``(centroids, shares)`` palettes."""
    palettes = [_palette(*p) for p in palettes]
    n = len(palettes)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = color_emd(*palettes[i], *palettes[j])
    return out
