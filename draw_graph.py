#!/usr/bin/env python3
"""Draw any CSV edge list using NetworkX."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx


def load_graph(
    path: str,
    source_col: str,
    target_col: str,
    weight_col: str | None,
    directed: bool,
) -> nx.Graph:
    import csv

    G = nx.DiGraph() if directed else nx.Graph()
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []

        def find_col(name: str) -> str:
            candidates = [name, f"\ufeff{name}"]
            candidates.extend({
                'source': ['u', 'from'],
                'target': ['v', 'to'],
                'weight': ['core_c', 'c', 'cost'],
            }.get(name, []))
            for cand in candidates:
                if cand in cols:
                    return cand
            raise ValueError(f'Column {name} not found in {cols}')

        s_col = find_col(source_col)
        t_col = find_col(target_col)
        w_col = weight_col if weight_col else None
        if w_col:
            try:
                w_col = find_col(weight_col)
            except ValueError:
                w_col = None

        for row in reader:
            u = row[s_col]
            v = row[t_col]
            if not u or not v:
                continue
            attr = {}
            if w_col and row.get(w_col) not in (None, ''):
                try:
                    attr['weight'] = float(row[w_col])
                except Exception:
                    attr['weight'] = row[w_col]
            G.add_edge(u, v, **attr)
    return G


def main():
    ap = argparse.ArgumentParser(description='Draw a CSV edge list')
    ap.add_argument('--csv', required=True, help='Path to CSV edge list')
    ap.add_argument('--source', default='source')
    ap.add_argument('--target', default='target')
    ap.add_argument('--weight', default='core_c')
    ap.add_argument('--undirected', action='store_true', help='Treat graph as undirected')
    ap.add_argument('--out', default='graph.png')
    ap.add_argument('--layout', choices=['spring', 'kamada_kawai'], default='spring')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    G = load_graph(args.csv, args.source, args.target, args.weight, not args.undirected)
    if not G:
        raise SystemExit('Graph is empty; nothing to draw')

    if args.layout == 'spring':
        pos = nx.spring_layout(G, seed=args.seed)
    else:
        pos = nx.kamada_kawai_layout(G)

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_nodes(G, pos, node_size=50, node_color='steelblue', alpha=0.8)
    nx.draw_networkx_edges(G, pos, alpha=0.4, arrows=not args.undirected)
    plt.title(f'Graph: {Path(args.csv).name} (|V|={G.number_of_nodes()}, |E|={G.number_of_edges()})')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    plt.close()
    print('Saved', args.out)


if __name__ == '__main__':
    main()
