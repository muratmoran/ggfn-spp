#!/usr/bin/env python3
"""Scenario analysis comparing ranked vs core paths using alpha-based sampling."""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from fuzzy_paths.csv_graph_loader import load_csv_graph_with_heights
from fuzzy_paths.ranked_solver import dijkstra_ranked


def dijkstra_path(s: np.ndarray, t: np.ndarray, w: np.ndarray, N: int, src: int, dst: int) -> Tuple[float, List[int]]:
    """Heap-based SSSP returning (cost, path)."""
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(N + 1)]
    for u, v, ww in zip(s, t, w):
        if 1 <= u <= N and 1 <= v <= N:
            adj[int(u)].append((int(v), float(ww)))
    import heapq
    INF = float('inf')
    dist = [INF] * (N + 1)
    prev = [-1] * (N + 1)
    dist[src] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, ww in adj[u]:
            nd = d + ww
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if not np.isfinite(dist[dst]):
        return dist[dst], []
    path = [dst]
    cur = dst
    while cur != src and cur != -1:
        cur = prev[cur]
        if cur == -1:
            break
        path.append(cur)
    if not path or path[-1] != src:
        return dist[dst], []
    path.reverse()
    return dist[dst], path


def sample_crisp_costs(c: np.ndarray, sigma: np.ndarray, h: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    eps = 1e-12
    c = np.asarray(c, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    h = np.clip(np.asarray(h, dtype=float), eps, 1.0 - eps)
    alpha = rng.random(c.shape[0]) * h
    alpha = np.clip(alpha, eps, h - eps)
    rad = sigma * np.sqrt(np.maximum(0.0, -2.0 * np.log(alpha / h)))
    lo = c - rad
    hi = c + rad
    return rng.uniform(lo, hi)


def path_step_breakdown(
    path: List[int],
    s: np.ndarray,
    t: np.ndarray,
    base_weights: np.ndarray,
    scen_weights: np.ndarray,
    edge_map: Dict[Tuple[int, int], List[int]],
    idx2id: Dict[int, str],
) -> Tuple[float, float, List[Dict[str, object]]]:
    """Return (sum_base, sum_scen, steps) for a given path.

    Each step includes: u, v, base_w, scen_w and chosen edge indices.
    """
    steps: List[Dict[str, object]] = []
    if not path or len(path) < 2:
        return float('inf'), float('inf'), steps
    sum_base = 0.0
    sum_scen = 0.0
    for u, v in zip(path[:-1], path[1:]):
        idxs = edge_map.get((u, v), [])
        if not idxs:
            steps.append({'u': idx2id.get(u, str(u)), 'v': idx2id.get(v, str(v)), 'base_w': None, 'scen_w': None, 'edges': []})
            return float('inf'), float('inf'), steps
        bw = float(np.min(base_weights[idxs]))
        sw = float(np.min(scen_weights[idxs]))
        sum_base += bw
        sum_scen += sw
        steps.append({'u': idx2id.get(u, str(u)), 'v': idx2id.get(v, str(v)), 'base_w': bw, 'scen_w': sw, 'edges': idxs})
    return sum_base, sum_scen, steps


def path_cost(path: List[int], weights: np.ndarray, edge_map: Dict[Tuple[int, int], List[int]]) -> float:
    if not path or len(path) < 2:
        return float('inf')
    cost = 0.0
    for u, v in zip(path[:-1], path[1:]):
        idxs = edge_map.get((u, v))
        if not idxs:
            return float('inf')
        cost += float(np.min(weights[idxs]))
    return cost


def equal_paths(p: List[int], q: List[int]) -> bool:
    return len(p) == len(q) and all(pp == qq for pp, qq in zip(p, q))


def main():
    ap = argparse.ArgumentParser(description='Scenario analysis for ranked vs core paths')
    ap.add_argument('--csv', default='data/faa_paper.csv')
    ap.add_argument('--src', default=None, help='Source node id (e.g., n0)')
    ap.add_argument('--dst', default=None, help='Destination node id (e.g., n999)')
    ap.add_argument('--scenarios', type=int, default=50, help='Number of random scenarios to sample')
    ap.add_argument('--kappa', type=float, default=1.0, help='Ranking index risk weight for baseline path')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='out/regret_eval.json')
    ap.add_argument('--inspect', help='Comma-separated scenario ids to print step-by-step path costs')
    ap.add_argument('--detail-out', help='Optional file to write detailed step-by-step breakdowns')
    args = ap.parse_args()

    s, t, c, sigma, h, N, id2idx, idx2id = load_csv_graph_with_heights(args.csv)
    if args.src:
        if args.src not in id2idx:
            raise KeyError(f'src {args.src} not found')
        src = id2idx[args.src]
    else:
        src = 1
    if args.dst:
        if args.dst not in id2idx:
            raise KeyError(f'dst {args.dst} not found')
        dst = id2idx[args.dst]
    else:
        dst = N

    ranked_path_ids, ranked_summary, _ = dijkstra_ranked(s, t, c, sigma, h, N, src, dst, kappa=args.kappa)
    core_cost, core_path_ids = dijkstra_path(s, t, c, N, src, dst)
    if not core_path_ids:
        raise RuntimeError("Core cost path not found; graph may be disconnected.")

    edge_map: Dict[Tuple[int, int], List[int]] = {}
    for idx, (u, v) in enumerate(zip(s, t)):
        edge_map.setdefault((int(u), int(v)), []).append(idx)

    rng = np.random.default_rng(args.seed)
    scenario_rows = []
    dev_rank = []
    dev_core = []
    stable_rank = 0
    stable_core = 0

    inspect_set = set()
    if args.inspect:
        try:
            inspect_set = {int(x.strip()) for x in args.inspect.split(',') if x.strip()}
        except Exception:
            inspect_set = set()
    detail_f = None
    if args.detail_out:
        os.makedirs(os.path.dirname(args.detail_out) or '.', exist_ok=True)
        detail_f = open(args.detail_out, 'w', encoding='utf-8')

    base_w = c - sigma * np.log10(np.clip(h, 1e-12, 1.0))

    for sid in range(1, args.scenarios + 1):
        weights = sample_crisp_costs(c, sigma, h, rng)
        opt_cost, opt_path = dijkstra_path(s, t, weights, N, src, dst)
        cost_rank = path_cost(ranked_path_ids, weights, edge_map)
        cost_core = path_cost(core_path_ids, weights, edge_map)
        dev_r = float('nan') if not np.isfinite(opt_cost) or opt_cost <= 0 else 100.0 * (cost_rank - opt_cost) / opt_cost
        dev_c = float('nan') if not np.isfinite(opt_cost) or opt_cost <= 0 else 100.0 * (cost_core - opt_cost) / opt_cost
        dev_rank.append(dev_r)
        dev_core.append(dev_c)
        if equal_paths(ranked_path_ids, opt_path):
            stable_rank += 1
        if equal_paths(core_path_ids, opt_path):
            stable_core += 1
        row = {
            'scenario': sid,
            'opt_cost': float(opt_cost),
            'opt_path': [idx2id.get(node, str(node)) for node in opt_path],
            'rank_cost': float(cost_rank),
            'core_cost': float(cost_core),
            'dev_rank_pct': dev_r,
            'dev_core_pct': dev_c,
        }

        # Optional detailed step-by-step breakdown
        if sid in inspect_set:
            br_rank, bs_rank, steps_rank = path_step_breakdown(ranked_path_ids, s, t, base_w, weights, edge_map, idx2id)
            br_core, bs_core, steps_core = path_step_breakdown(core_path_ids, s, t, base_w, weights, edge_map, idx2id)
            row['detail_rank'] = {'base_sum': br_rank, 'scen_sum': bs_rank, 'steps': steps_rank}
            row['detail_core'] = {'base_sum': br_core, 'scen_sum': bs_core, 'steps': steps_core}
            lines = []
            lines.append(f"\n=== Scenario {sid} detailed breakdown ===\n")
            lines.append("Ranked path (u->v : base -> scen)")
            for st in steps_rank:
                lines.append(f"  {st['u']}->{st['v']}: {st['base_w']} -> {st['scen_w']}")
            lines.append(f"  sums: base={br_rank} scen={bs_rank}\n")
            lines.append("Core path (u->v : base -> scen)")
            for st in steps_core:
                lines.append(f"  {st['u']}->{st['v']}: {st['base_w']} -> {st['scen_w']}")
            lines.append(f"  sums: base={br_core} scen={bs_core}\n")
            text_block = "\n".join(lines)
            print(text_block)
            if detail_f:
                detail_f.write(text_block + "\n")

        scenario_rows.append(row)

    mean_rank = float(np.nanmean(dev_rank)) if dev_rank else float('nan')
    std_rank = float(np.nanstd(dev_rank)) if dev_rank else float('nan')
    mean_core = float(np.nanmean(dev_core)) if dev_core else float('nan')
    std_core = float(np.nanstd(dev_core)) if dev_core else float('nan')
    stability_rank = stable_rank / max(1, args.scenarios)
    stability_core = stable_core / max(1, args.scenarios)
    reliability_premium = mean_core - mean_rank

    print("Scenario  opt_cost     rank_cost    core_cost    dev_rank%   dev_core%")
    for row in scenario_rows:
        print(f"{row['scenario']:8d}  {row['opt_cost']:10.3f}  {row['rank_cost']:12.3f}  {row['core_cost']:12.3f}  {row['dev_rank_pct']:10.3f}  {row['dev_core_pct']:10.3f}")

    print("\nPath summary:")
    print(f"x_R: mean Dev%={mean_rank:.3f}  std={std_rank:.3f}  stability={stability_rank:.2%}")
    print(f"x_c: mean Dev%={mean_core:.3f}  std={std_core:.3f}  stability={stability_core:.2%}")
    print(f"Reliability premium (Dev_core - Dev_rank) = {reliability_premium:.3f}")

    payload = {
        'csv': args.csv,
        'src': idx2id.get(src, str(src)),
        'dst': idx2id.get(dst, str(dst)),
        'scenarios': args.scenarios,
        'kappa': args.kappa,
        'seed': args.seed,
        'ranked_path': [idx2id.get(node, str(node)) for node in ranked_path_ids],
        'core_path': [idx2id.get(node, str(node)) for node in core_path_ids],
        'ranked_tuple': {'c': ranked_summary.c, 'sigma': ranked_summary.sigma, 'h': ranked_summary.h},
        'core_cost': core_cost,
        'scenario_rows': scenario_rows,
        'stats': {
            'mean_dev_rank_pct': mean_rank,
            'std_dev_rank_pct': std_rank,
            'mean_dev_core_pct': mean_core,
            'std_dev_core_pct': std_core,
            'stability_rank': stability_rank,
            'stability_core': stability_core,
            'reliability_premium_pct': reliability_premium,
        },
    }
    if detail_f:
        try:
            detail_f.close()
        except Exception:
            pass

    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
