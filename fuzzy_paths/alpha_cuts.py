"""Alpha-cut utilities for Type-1 Gaussian generalized fuzzy numbers.

For an edge with parameters (c, sigma, h) and alpha in (0, 1],
the alpha-cut interval of a subnormal Gaussian membership (max h <= 1) is

  [ c - sigma * sqrt(-2 ln(alpha / h)),
    c + sigma * sqrt(-2 ln(alpha / h)) ]

when alpha <= h. For alpha > h, the level set is empty. In practice for
scenario construction we clamp alpha per-edge to min(alpha, h - eps) to avoid
empty intervals and keep scenarios well-defined across a graph.
"""
from __future__ import annotations

from typing import Iterable, Literal, Tuple

import numpy as np


def alpha_interval_gaussian(c: float, sigma: float, h: float, alpha: float, eps: float = 1e-12) -> Tuple[float, float]:
    """Compute alpha-cut interval for a subnormal Gaussian fuzzy number.

    Returns (lower, upper). Clamps alpha to (0, min(h, 1) - eps).
    """
    c = float(c)
    sigma = float(sigma)
    h = float(np.clip(h, eps, 1.0))
    a_eff = float(np.clip(alpha, eps, h - eps))
    # radius in terms of sigma
    rad = float(np.sqrt(max(0.0, -2.0 * np.log(a_eff / h)))) * sigma
    return c - rad, c + rad


def weights_from_alpha(
    c: np.ndarray,
    sigma: np.ndarray,
    h: np.ndarray,
    alpha: float,
    choice: Literal["upper", "lower", "mid"] = "upper",
    eps: float = 1e-12,
) -> np.ndarray:
    """Produce a deterministic weight vector from alpha-cuts.

    choice:
      - 'upper': take the upper bound of each interval (pessimistic).
      - 'lower': take the lower bound (optimistic).
      - 'mid'  : take the midpoint.
    """
    c = np.asarray(c, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    h = np.asarray(h, dtype=float).ravel()
    if not (c.shape == sigma.shape == h.shape):
        raise AssertionError("c, sigma, h must have equal shape")
    lo = np.empty_like(c)
    hi = np.empty_like(c)
    for i, (ci, si, hi_h) in enumerate(zip(c, sigma, h)):
        lo_i, hi_i = alpha_interval_gaussian(float(ci), float(si), float(hi_h), float(alpha), eps=eps)
        lo[i] = lo_i
        hi[i] = hi_i
    if choice == "upper":
        return hi
    elif choice == "lower":
        return lo
    elif choice == "mid":
        return 0.5 * (lo + hi)
    else:
        raise ValueError("choice must be one of 'upper'|'lower'|'mid'")

