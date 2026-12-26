"""Ranked fuzzy SPP solver with σ‑weighted height aggregation.

Implements two core pieces from the article:

1) Height aggregation under addition via a sigma‑weighted geometric mean.
   For a path with edges i in P, heights h_i and dispersions sigma_i, the
   aggregated height is:

       h_path = exp( sum_i (sigma_i * log(h_i)) / sum_i sigma_i )

   Heights are clipped to (eps, 1-eps) for numerical stability. For subnormal
   inputs (h_i < 1), h_path remains within input bounds, and the operation is
   associative over concatenation when sigma aggregates additively.

2) Risk‑averse ranking indices defined exactly as in the article:

       R_benefit = c + σ log10(h),    R_cost = c - σ log10(h),

   which reduce to the core when h -> 1. We keep an optional multiplier `kappa`
   (default 1) to study sensitivity, but the default reproduces the paper.

We provide a Dijkstra‑style solver that, for each vertex, maintains an aggregated
triple (c_path, sigma_path, h_path) and relaxes neighbors using the index above.

Note: The exact functional form of the ranking index can be adapted; this
module exposes components (aggregation, index, solver) for swap‑in experiments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def sigma_weighted_geometric_height(h: np.ndarray, sigma: np.ndarray, eps: float = 1e-12) -> float:
    """Compute sigma‑weighted geometric mean of heights.

    h_path = exp( sum(sigma_i * log(h_i)) / sum(sigma_i) )

    Inputs are clipped into (eps, 1-eps) for numerical safety.
    """
    h = np.clip(np.asarray(h, dtype=float).ravel(), eps, 1.0 - eps)
    sigma = np.asarray(sigma, dtype=float).ravel()
    wsum = float(np.sum(sigma))
    if wsum <= 0:
        # Fallback: unweighted geometric mean
        return float(np.exp(np.mean(np.log(h))))
    val = float(np.exp(np.sum(sigma * np.log(h)) / wsum))
    return max(eps, min(1.0 - eps, val))


def add_gaussian_path(cu: float, su: float, hu: float, ce: float, se: float, he: float, eps: float = 1e-12) -> Tuple[float, float, float]:
    """Extend a path by one edge under Gaussian fuzzy arithmetic assumptions.

    We follow an alpha‑cut additive model where core parameters add and the
    dispersion aggregates additively (L1 on sigma). Height aggregates via
    the sigma‑weighted geometric mean.
    """
    cn = float(cu + ce)
    sn = float(su + se)
    hn = sigma_weighted_geometric_height(np.array([hu, he]), np.array([su, se]), eps=eps)
    return cn, sn, hn


def _log10_height(h: float, eps: float = 1e-12) -> float:
    """Stable base-10 logarithm of h in (0,1], clipped away from zero."""
    h = float(np.clip(h, eps, 1.0))
    return float(math.log10(h))


def ranking_benefit(c: float, sigma: float, h: float, kappa: float = 1.0) -> float:
    """Benefit-type ranking index: c + σ log10(h) (scaled by optional kappa)."""
    return float(c + float(kappa) * float(sigma) * _log10_height(h))


def ranking_cost(c: float, sigma: float, h: float, kappa: float = 1.0) -> float:
    """Cost-type ranking index: c - σ log10(h) (scaled by optional kappa)."""
    return float(c - float(kappa) * float(sigma) * _log10_height(h))


@dataclass
class RankedPath:
    cost_value: float
    c: float
    sigma: float
    h: float
    prev: int


def dijkstra_ranked(
    s: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
    sigma: np.ndarray,
    h: Optional[np.ndarray],
    N: int,
    src: int,
    dst: int,
    kappa: float = 1.0,
) -> Tuple[List[int], RankedPath, Dict[int, RankedPath]]:
    """Dijkstra‑like shortest path using the risk‑averse ranking index.

    Each relaxation aggregates (c, sigma, h) with add_gaussian_path and compares
    the scalar index ranking_cost(.) for ordering. Returns the best path (node
    sequence), the final RankedPath triple for dst, and the table of settled nodes.
    """
    s = np.asarray(s, dtype=int).ravel()
    t = np.asarray(t, dtype=int).ravel()
    c = np.asarray(c, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    if h is None:
        h = np.full_like(c, 0.98)
    else:
        h = np.asarray(h, dtype=float).ravel()
    m = s.shape[0]

    # adjacency lists of edge indices for efficiency
    adj: List[List[int]] = [[] for _ in range(N + 1)]  # 1‑based
    for ei, (u, v) in enumerate(zip(s, t)):
        if 1 <= u <= N and 1 <= v <= N:
            adj[u].append(ei)

    import heapq
    INF = float("inf")
    best: Dict[int, RankedPath] = {}
    seen: Dict[int, RankedPath] = {}

    # initialize at src with neutral (c=0, sigma=0, h=1)
    start = RankedPath(cost_value=ranking_cost(0.0, 0.0, 1.0, kappa), c=0.0, sigma=0.0, h=1.0, prev=-1)
    best[src] = start
    pq: List[Tuple[float, int]] = [(start.cost_value, src)]

    while pq:
        val, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen[u] = best[u]
        if u == dst:
            break
        bp = best[u]
        for ei in adj[u]:
            v = int(t[ei])
            cn, sn, hn = add_gaussian_path(bp.c, bp.sigma, bp.h, float(c[ei]), float(sigma[ei]), float(h[ei]))
            rval = ranking_cost(cn, sn, hn, kappa)
            rp = RankedPath(cost_value=rval, c=cn, sigma=sn, h=hn, prev=u)
            if v not in best or rval < best[v].cost_value:
                best[v] = rp
                heapq.heappush(pq, (rval, v))

    # reconstruct path
    path: List[int] = []
    if dst in seen:
        # backtrack via prev using seen/best map
        cur = dst
        trail: List[int] = [cur]
        while cur != src and cur in seen:
            prev = seen[cur].prev
            if prev == -1 or prev == cur:
                break
            trail.append(prev)
            cur = prev
        path = list(reversed(trail))

    return path, seen.get(dst, best.get(dst, start)), seen
