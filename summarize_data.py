#!/usr/bin/env python3
"""Print summary statistics of the edge parameters (Table 8)."""
import argparse

import numpy as np

from fuzzy_paths.csv_graph_loader import load_csv_graph_with_heights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', default='data/faa_paper.csv')
    args = ap.parse_args()
    s, _, c, sigma, h, n, _, _ = load_csv_graph_with_heights(args.csv)
    print(f'N={n}  m={len(s)}')
    print(f"{'':8}{'min':>9}{'max':>9}{'mean':>9}{'median':>9}{'std':>9}")
    for name, x in (('core', c), ('sigma', sigma), ('height', h)):
        row = (x.min(), x.max(), x.mean(), np.median(x), x.std(ddof=1))
        print(f'{name:8}' + ''.join(f'{v:9.3f}' for v in row))


if __name__ == '__main__':
    main()
