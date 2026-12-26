"""Core Hasuike simulation utilities.

Provides the synthetic forward-graph generator plus the Monte Carlo
`hasuike_general` routine used throughout the repo's benchmarks and scripts.
"""

import numpy as np
from typing import Tuple, Optional, Sequence


def generate_forward_graph(
    N: int = 23,
    seed: int = 42,
    min_chain: bool = True,
    extra_per_node: int = 2,
    max_skip: int = 5,
    c_low: float = 12.0,
    c_high: float = 36.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a forward (i -> j, j > i) random DAG and optionally add
    a 1->N chain to guarantee a path. Returns edge parameter arrays
    c and sigma (length m).
    """
    rng = np.random.default_rng(seed)
    s_list, t_list = [], []

    # 1) Chain (guarantees a path) 1->2->...->N
    if min_chain:
        for i in range(1, N):
            s_list.append(i)
            t_list.append(i + 1)

    # 2) Additional forward edges
    for i in range(1, N):
        # From each node, add up to `extra_per_node` edges to targets
        # within at most `max_skip` steps ahead.
        possible_targets = list(range(i + 2, min(N, i + max_skip) + 1))
        rng.shuffle(possible_targets)
        for j in possible_targets[:extra_per_node]:
            s_list.append(i)
            t_list.append(j)

    s = np.asarray(s_list, dtype=int)
    t = np.asarray(t_list, dtype=int)
    m = s.shape[0]

    # 3) Edge parameters (ranges compatible with Hasuike example)
    c = rng.uniform(c_low, c_high, size=m)
    # Data-driven dispersion: sigma ~ U(0, 0.4 * c) per edge
    sigma = rng.uniform(0.0, 0.4 * c)
    sigma = np.maximum(sigma, 1e-9)  # avoid exact zeros

    return s, t, c, sigma


def hasuike_general(
    s: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
    sigma: np.ndarray,
    N: int,
    src: int,
    dst: int,
    regime: str = "high",
    Eps: float = 0.2,
    Seed: int = 42,
    nRep: int = 10,
    nIters: int = 1000,
    mode: str = "reject",
    batch: Optional[int] = None,
    h: Optional[np.ndarray] = None,
    return_all_h: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    General Hasuike simulation: takes graph and edge parameters as inputs.

    If `h` (edge heights, length m) is provided, it is used for the baseline
    weight computation instead of sampling heights. Otherwise, heights are
    sampled per replication according to `regime`.

    Returns (Error, stddev, h_last_or_all), where h has length m (edges).
    """
    from typing import Tuple as _Tuple  # for signature clarity only

    # Safety and shape checks
    s = np.asarray(s, dtype=int).ravel()
    t = np.asarray(t, dtype=int).ravel()
    c = np.asarray(c, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    if not (s.shape == t.shape == c.shape == sigma.shape):
        raise AssertionError("s, t, c, sigma must have equal length.")
    if not (1 <= src <= N and 1 <= dst <= N and src != dst):
        raise AssertionError("src/dst must be in [1,N] and distinct.")
    if not np.all((s >= 1) & (s <= N) & (t >= 1) & (t <= N)):
        raise AssertionError("s/t node ids must be within [1,N].")
    m = s.shape[0]

    # Local Dijkstra
    def _dijkstra_single_source(n_nodes, edges_s, edges_t, weights, src, dst):
        adj = [[] for _ in range(n_nodes)]
        for si, ti, wi in zip(edges_s, edges_t, weights):
            adj[si - 1].append((ti - 1, float(wi)))
        import heapq
        dist = [float("inf")] * n_nodes
        dist[src - 1] = 0.0
        pq = [(0.0, src - 1)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u == dst - 1:
                return d
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist[dst - 1]

    # Height sampler
    def _sample_heights(m, regime, epsMix, rng):
        regime_l = str(regime).lower()
        if regime_l == "high":
            h = rng.beta(8.0, 2.0, size=m)
        elif regime_l == "moderate":
            h = rng.beta(4.0, 3.0, size=m)
        elif regime_l == "low":
            h = rng.beta(2.0, 5.0, size=m)
        elif regime_l == "mixed":
            mask = rng.random(m) < epsMix
            h = rng.beta(8.0, 2.0, size=m)
            h[mask] = rng.beta(2.0, 5.0, size=mask.sum())
        elif regime_l == "mixeda":
            # If base is shorter than m, tile to length m
            base = np.array([0.20, 0.98, 0.50, 0.20, 0.98, 0.50, 0.50, 0.98, 0.20, 0.98], dtype=float)
            h = np.tile(base, int(np.ceil(m / len(base))))[:m]
        elif regime_l == "mixedb":
            base = np.array([0.98, 0.20, 0.98, 0.20, 0.20, 0.20, 0.20, 0.98, 0.20, 0.98], dtype=float)
            h = np.tile(base, int(np.ceil(m / len(base))))[:m]
        else:
            raise ValueError("Unknown regime: {}. Use high|moderate|low|mixed|mixedA|mixedB.".format(regime))
        epsS = 1e-12
        h = np.minimum(np.maximum(h, epsS), 1.0 - epsS)
        return h

    nRep = int(max(1, np.floor(nRep)))
    nIters = int(max(1, np.floor(nIters)))
    rng = np.random.default_rng(Seed)
    tol = 1e-12
    if batch is None:
        BATCH = max(4 * nIters, 4096)
    else:
        BATCH = int(max(1, batch))

    Error = np.zeros(nRep, dtype=float)
    stddev = np.zeros(nRep, dtype=float)
    if return_all_h:
        H_store = np.zeros((m, nRep), dtype=float)

    # --- Replication loop ---
    # Preprocess provided heights (if any)
    h_provided = None
    if h is not None:
        h_provided = np.asarray(h, dtype=float).ravel()
        if h_provided.shape[0] != m:
            raise AssertionError("Provided h must have same length as edges (m).")
        epsS = 1e-12
        h_provided = np.minimum(np.maximum(h_provided, epsS), 1.0 - epsS)

    for k in range(nRep):
        if h_provided is None:
            h_vals = _sample_heights(m, regime, Eps, rng)
        else:
            h_vals = h_provided
        if return_all_h:
            H_store[:, k] = h_vals

        # Baseline: w0 = c - sigma*log10(h)
        w0 = c - sigma * (np.log10(h_vals))
        d0 = _dijkstra_single_source(N, s, t, w0, src, dst)
        if not np.isfinite(d0) or d0 <= 0:
            raise RuntimeError("Invalid baseline shortest-path distance (d0). Check graph connectivity/parameters.")

        # Monte Carlo (batched)
        errpct = np.empty(nIters, dtype=float)
        filled = 0
        while filled < nIters:
            U = rng.random((m, BATCH))
            U = np.maximum(U, np.finfo(float).eps)  # avoid log(0)
            V = rng.random((m, BATCH))

            term = np.sqrt(-2.0 * np.log(U))  # natural log
            AL = c[:, None] - sigma[:, None] * term
            AR = c[:, None] + sigma[:, None] * term
            W1 = V * AL + (1.0 - V) * AR

            if mode == "clip":
                W1 = np.maximum(W1, 0.0)
                acc = np.ones(W1.shape[1], dtype=bool)
            else:
                acc = np.all(W1 >= -tol, axis=0)

            nacc = int(acc.sum())
            if nacc == 0:
                continue

            Wacc = W1[:, acc]
            dvec = np.empty(nacc, dtype=float)
            for j in range(nacc):
                dvec[j] = _dijkstra_single_source(N, s, t, Wacc[:, j], src, dst)

            errs = 100.0 * np.abs(d0 - dvec) / d0
            take = min(nIters - filled, nacc)
            errpct[filled : filled + take] = errs[:take]
            filled += take

        Error[k] = float(np.mean(errpct))
        stddev[k] = float(np.std(errpct, ddof=0))

    ref_h = h_provided if h_provided is not None else h_vals

    if return_all_h:
        base_ret = (Error, stddev, H_store)
    else:
        base_ret = (Error, stddev, ref_h)
    return base_ret
