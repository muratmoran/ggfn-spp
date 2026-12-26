"""Runtime and memory scaling of the ranked solver on induced FAA subgraphs.

Behavior:
- Loads `data/faa_paper.csv` and constructs induced subgraphs on an N/8 grid.
- Times the ranked solver on each subgraph with the heights stored in the CSV.
- Saves results to `out/benchmark_results.json`.
"""
from __future__ import annotations

import math
import os
import json
import statistics
import time
import tracemalloc
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from fuzzy_paths.ranked_solver import dijkstra_ranked

CSV_PATH = "data/faa_paper.csv"
OUT_DIR = "out"


def load_csv_graph(path: str):
    import csv
    id2idx = {}
    next_idx = 1
    s = []
    t = []
    c = []
    sigma = []
    h = []
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        def find_col(preferred, candidates):
            if preferred in cols:
                return preferred
            for cand in candidates:
                if cand in cols:
                    return cand
            return None
        s_col = find_col('source', ['source','u','from'])
        t_col = find_col('target', ['target','v','to'])
        c_col = find_col('core_c', ['core_c','c','cost','weight'])
        sig_col = find_col('sigma', ['sigma','sig'])
        h_col = find_col('height_h', ['height','h'])
        if s_col is None or t_col is None or c_col is None:
            raise RuntimeError('CSV missing required columns (source/target/core_c)')
        for row in reader:
            su = row[s_col]
            sv = row[t_col]
            if su not in id2idx:
                id2idx[su] = next_idx
                next_idx += 1
            if sv not in id2idx:
                id2idx[sv] = next_idx
                next_idx += 1
            s.append(id2idx[su])
            t.append(id2idx[sv])
            c.append(float(row[c_col]))
            sigma.append(float(row[sig_col]) if sig_col and row.get(sig_col) not in (None, '') else 2.0)
            hv = float(row[h_col]) if (h_col and row.get(h_col) not in (None, '')) else 0.98
            h.append(hv)
    N = len(id2idx)
    return (
        np.array(s, dtype=int),
        np.array(t, dtype=int),
        np.array(c, dtype=float),
        np.array(sigma, dtype=float),
        np.array(h, dtype=float),
        N,
    )


def measure_run(fn: Callable, repeats: int = 3, warmups: int = 1) -> Dict[str, Any]:
    for _ in range(warmups):
        fn()
    times = []
    peak_mem = 0
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(t1 - t0)
        peak_mem = max(peak_mem, peak)
    return {
        "time_sec_median": statistics.median(times),
        "time_sec_mean": statistics.mean(times),
        "time_sec_min": min(times),
        "tracemalloc_peak_bytes": peak_mem,
        "repeats": repeats,
    }


def induced_subgraph_arrays(s, t, c, sigma, h, k_nodes: int):
    mask = (s <= k_nodes) & (t <= k_nodes)
    return s[mask], t[mask], c[mask], sigma[mask], h[mask]


def find_reachable_dst(s: np.ndarray, t: np.ndarray, k_nodes: int, src: int = 1) -> Optional[int]:
    """Return the largest node <= k_nodes reachable from src within the induced subgraph."""
    adj = [[] for _ in range(k_nodes)]
    for si, ti in zip(s, t):
        if si <= k_nodes and ti <= k_nodes:
            adj[si - 1].append(ti)
    seen = [False] * k_nodes
    q: deque[int] = deque()
    if src > k_nodes:
        return None
    q.append(src)
    seen[src - 1] = True
    max_reach = src
    while q:
        u = q.popleft()
        max_reach = max(max_reach, u)
        for v in adj[u - 1]:
            if not seen[v - 1]:
                seen[v - 1] = True
                q.append(v)
    # pick the largest reachable node (<=k_nodes) different from src if possible
    reachable_nodes = [i + 1 for i, flag in enumerate(seen) if flag]
    if not reachable_nodes:
        return None
    if len(reachable_nodes) == 1:
        return reachable_nodes[0]
    return max(reachable_nodes)


def size_grid(n_nodes: int, parts: int = 8) -> List[int]:
    """Return an increasing grid of sizes in roughly n/parts increments, ending at n."""
    step = max(1, math.ceil(n_nodes / parts))
    raw = [min(n_nodes, step * i) for i in range(1, parts + 1)]
    return sorted(set(raw))


def bench_ranked_solver(s, t, c, sigma, h, N, sizes: List[int]):
    """Deterministic timing of ranked solver across size grid."""
    results = []
    for k in sizes:
        ss, tt, cc, sig, hh = induced_subgraph_arrays(s, t, c, sigma, h, k)
        dst = find_reachable_dst(ss, tt, k, src=1)
        if dst is None or dst == 1:
            print(f"Skipping N={k}: no reachable dst from src=1")
            continue

        def run_ranked():
            dijkstra_ranked(ss, tt, cc, sig, hh, k, src=1, dst=dst, kappa=1.0)

        r = measure_run(run_ranked, repeats=1, warmups=0)
        r.update({"N": k, "m_edges": int(ss.shape[0]), "dst": int(dst)})
        results.append(r)
        print(f"Ranked solver timing N={k}, m={ss.shape[0]}, dst={dst}: {r['time_sec_median']:.6f}s")
    return results

def save_results(outpath: str, data: dict):
    dirn = os.path.dirname(outpath)
    if dirn:
        os.makedirs(dirn, exist_ok=True)
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


if __name__ == '__main__':
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(CSV_PATH)
    print('Using CSV input for quick benchmark')
    s, t, c, sigma, h, N = load_csv_graph(CSV_PATH)
    print(f'Loaded CSV graph with N={N}, m={len(s)}')

    sizes = size_grid(N)
    print(f'Running ranked-solver timing on size grid: {sizes}')

    results = bench_ranked_solver(s, t, c, sigma, h, N, sizes)
    payload = {
        "meta": {
            "sizes": sizes,
            "nRep": 0,
            "nIters": 0,
            "csv": CSV_PATH,
            "heights": "csv",
            "mode": "ranked_solver_timing",
        },
        "results": results,
    }
    outpath = os.path.join(OUT_DIR, 'benchmark_results.json')
    save_results(outpath, payload)
    print('Saved benchmark results to', outpath)
