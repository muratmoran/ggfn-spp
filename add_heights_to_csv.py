#!/usr/bin/env python3
"""Add or fill heights for graph edge lists (CSV or DIMACS .gr).

Usage:
  python add_heights_to_csv.py [--input data/faa_paper.csv]
                               [--regime high|moderate|low|mixed]
                               [--eps 0.2] [--seed 42]
                               [--force] [--out output.csv] [--sigma-scale 0.4]

Behavior:
  - CSV mode (default): add/fill the `height_h` column as before.
  - DIMACS .gr(.gz) mode: read edge lines (`a u v w`), sample heights, and write
    a CSV with columns source,target,core_c,sigma,height_h. The output path is
    required (or defaults to `<input>.csv`).

Regimes:
  - high:     Beta(8,2)
  - moderate: Beta(4,3)
  - low:      Beta(2,5)
  - mixed:    Sample high then flip each edge to low with prob `--eps` (default 0.2)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
from typing import List, Tuple

import numpy as np


def sample_sigma_from_cost(cost: float, rng: np.random.Generator, scale: float = 0.4) -> float:
    """Sample sigma ~ U(0, scale * cost), clipped away from zero."""
    upper = max(0.0, float(scale) * float(cost))
    val = float(rng.uniform(0.0, upper)) if upper > 0 else 0.0
    return max(val, 1e-12)


def sample_heights(n: int, regime: str, eps: float, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    reg = regime.lower()
    if reg == 'high':
        h = rng.beta(8.0, 2.0, size=n)
    elif reg == 'moderate':
        h = rng.beta(4.0, 3.0, size=n)
    elif reg == 'low':
        h = rng.beta(2.0, 5.0, size=n)
    elif reg == 'mixed':
        base = rng.beta(8.0, 2.0, size=n)
        mask = rng.random(n) < float(eps)
        base[mask] = rng.beta(2.0, 5.0, size=int(mask.sum()))
        h = base
    else:
        raise SystemExit(f"Unknown regime {regime}")
    # clip away exact 0/1
    epsS = 1e-12
    h = np.minimum(np.maximum(h, epsS), 1.0 - epsS)
    return [float(x) for x in h]


def main():
    ap = argparse.ArgumentParser(description='Add/fill heights for CSV or .gr edge lists')
    ap.add_argument('--input', default='data/faa_paper.csv', help='CSV or DIMACS .gr/.gr.gz')
    ap.add_argument('--out', help='Optional output path (required for .gr input; defaults to <input>.csv)')
    ap.add_argument('--regime', default='high', choices=['high','moderate','low','mixed'])
    ap.add_argument('--eps', type=float, default=0.2, help='Flip probability for mixed regime')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--force', action='store_true', help='Regenerate entire column even if present')
    ap.add_argument('--sigma-scale', type=float, default=0.4, help='Sigma ~ U(0, scale * core_c) when exporting .gr to CSV')
    args = ap.parse_args()

    path = args.input
    if not os.path.exists(path):
        print('Input not found:', path, file=sys.stderr)
        sys.exit(2)

    if path.endswith(('.gr', '.gr.gz')):
        out_csv = args.out or (path + '.csv')
        convert_gr_with_heights(path, out_csv, args.regime, args.eps, args.seed, args.sigma_scale)
        print(f'Wrote {out_csv} with sampled heights.')
        return

    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    n = len(rows)
    if 'height_h' not in fieldnames:
        fieldnames.append('height_h')
        heights = sample_heights(n, args.regime, args.eps, args.seed)
        for i, row in enumerate(rows):
            row['height_h'] = f"{heights[i]:.6f}"
        action = 'added'
    else:
        missing_idx = [i for i, row in enumerate(rows) if (row.get('height_h') in (None, '', 'NaN'))]
        if not missing_idx and not args.force:
            print('height_h already present and complete; nothing to do.')
            return
        heights = sample_heights(n if args.force else len(missing_idx), args.regime, args.eps, args.seed)
        if args.force:
            for i, row in enumerate(rows):
                row['height_h'] = f"{heights[i]:.6f}"
            action = 'regenerated'
        else:
            for j, i in enumerate(missing_idx):
                rows[i]['height_h'] = f"{heights[j]:.6f}"
            action = f'filled {len(missing_idx)} missing'

    # Write back in place safely
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f'Updated {path}: {action} height_h values')


def convert_gr_with_heights(path: str, out_csv: str, regime: str, eps: float, seed: int, sigma_scale: float) -> None:
    """Read DIMACS .gr(.gz) file and dump CSV with sampled heights and cost-scaled sigma."""
    opener = gzip.open if path.endswith('.gz') else open
    edges: List[Tuple[int, int, float]] = []
    with opener(path, 'rt', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line or line[0] in ('c', 'p'):
                continue
            if line.startswith('a '):
                parts = line.split()
                if len(parts) >= 4:
                    u = int(parts[1])
                    v = int(parts[2])
                    w = float(parts[3])
                    edges.append((u, v, w))
    if not edges:
        raise RuntimeError('No edges found in .gr file')
    heights = sample_heights(len(edges), regime, eps, seed)
    rng = np.random.default_rng(seed)
    fieldnames = ['source', 'target', 'core_c', 'sigma', 'height_h']
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    with open(out_csv, 'w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        for (u, v, w), h in zip(edges, heights):
            sig = sample_sigma_from_cost(w, rng, scale=sigma_scale)
            writer.writerow({
                'source': str(u),
                'target': str(v),
                'core_c': f'{w:.6f}',
                'sigma': f'{sig:.6f}',
                'height_h': f'{h:.6f}',
            })


if __name__ == '__main__':
    main()
