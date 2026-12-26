#!/usr/bin/env python3
"""Lower-endpoint alpha-cut costs along the ranked route (Figure 5)."""
import argparse

from fuzzy_paths.alpha_cuts import weights_from_alpha
from fuzzy_paths.csv_graph_loader import load_csv_graph_with_heights
from fuzzy_paths.ranked_solver import dijkstra_ranked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', default='data/faa_paper.csv')
    ap.add_argument('--src', default='n2')
    ap.add_argument('--dst', default='n1189')
    ap.add_argument('--kappa', type=float, default=1.0)
    ap.add_argument('--alphas', default='0.05,0.2,0.4,0.6,0.8,0.95')
    args = ap.parse_args()
    s, t, c, sigma, h, n, ids, _ = load_csv_graph_with_heights(args.csv)
    path, _, _ = dijkstra_ranked(s, t, c, sigma, h, n, ids[args.src], ids[args.dst], args.kappa)
    edges = {(int(u), int(v)): k for k, (u, v) in enumerate(zip(s, t))}
    route = [edges[e] for e in zip(path[:-1], path[1:])]
    for a in (float(x) for x in args.alphas.split(',')):
        w = weights_from_alpha(c, sigma, h, a, choice='lower')
        print(f'alpha={a:.2f}  cost={w[route].sum():.2f}')


if __name__ == '__main__':
    main()
