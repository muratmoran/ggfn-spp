#!/usr/bin/env python3
"""Run the ranked fuzzy shortest-path solver on a CSV edge list."""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np

from fuzzy_paths.ranked_solver import dijkstra_ranked

DEFAULT_CSV = os.environ.get("HASUIKE_CSV_PATH", "data/example.csv")
DEFAULT_SIGMA = 2.0
DEFAULT_HEIGHT = 0.98


def _normalize_header(name: str | None) -> str:
    if name is None:
        return ""
    return name.lstrip("\ufeff").strip().rstrip(";").strip().lower()


def _clean_field(val: str | None) -> str:
    if val is None:
        return ""
    return val.strip().strip(";").strip()


def _find_column(cols: List[str], *candidates: str) -> str | None:
    norm = {_normalize_header(col): col for col in cols if col}
    for cand in candidates:
        key = _normalize_header(cand)
        if key in norm:
            return norm[key]
    return None


def load_csv_with_height(
    path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Dict[str, int]]:
    """Load CSV columns source/target/core_c[/sigma/height_h] and map ids to 1..N."""

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    s: List[int] = []
    t: List[int] = []
    c: List[float] = []
    sigma: List[float] = []
    h: List[float] = []
    id2idx: Dict[str, int] = {}
    next_idx = 1

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []

        s_col = _find_column(cols, "source", "u", "from")
        t_col = _find_column(cols, "target", "v", "to")
        c_col = _find_column(cols, "core_c", "c", "cost", "weight")
        sig_col = _find_column(cols, "sigma", "sig")
        h_col = _find_column(cols, "height_h", "height", "h")
        if s_col is None or t_col is None or c_col is None:
            raise ValueError("CSV must contain source,target,core_c columns")

        for row in reader:
            src = _clean_field(row.get(s_col))
            dst = _clean_field(row.get(t_col))
            if not src or not dst:
                continue

            if src not in id2idx:
                id2idx[src] = next_idx
                next_idx += 1
            if dst not in id2idx:
                id2idx[dst] = next_idx
                next_idx += 1

            s.append(id2idx[src])
            t.append(id2idx[dst])

            c_val = _clean_field(row.get(c_col))
            c.append(float(c_val))

            sig_val = _clean_field(row.get(sig_col)) if sig_col else ""
            sigma.append(float(sig_val) if sig_val else DEFAULT_SIGMA)

            h_val = _clean_field(row.get(h_col)) if h_col else ""
            try:
                h.append(float(h_val) if h_val else DEFAULT_HEIGHT)
            except ValueError:
                h.append(DEFAULT_HEIGHT)

    N = len(id2idx)
    if N == 0 or not s:
        raise RuntimeError(f"No edges found in {path}")

    return (
        np.array(s, dtype=int),
        np.array(t, dtype=int),
        np.array(c, dtype=float),
        np.array(sigma, dtype=float),
        np.array(h, dtype=float),
        N,
        id2idx,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ranked fuzzy SPP on a CSV edge list")
    parser.add_argument(
        "--csv",
        default=None,
        help=f"Path to CSV (default: env HASUIKE_CSV_PATH or {DEFAULT_CSV})",
    )
    parser.add_argument("--src", default=None, help="Source node id (e.g., A)")
    parser.add_argument("--dst", default=None, help="Destination node id (e.g., G)")
    parser.add_argument("--kappa", type=float, default=1.0, help="Risk aversion weight")
    args = parser.parse_args()

    csv_path = args.csv or DEFAULT_CSV
    s, t, c, sigma, h, N, id2idx = load_csv_with_height(csv_path)
    idx2id = {idx: node for node, idx in id2idx.items()}

    if args.src:
        if args.src not in id2idx:
            raise KeyError(f"src {args.src} not found in CSV ids")
        src = id2idx[args.src]
    else:
        src = 1

    if args.dst:
        if args.dst not in id2idx:
            raise KeyError(f"dst {args.dst} not found in CSV ids")
        dst = id2idx[args.dst]
    else:
        dst = N

    path, summary, _ = dijkstra_ranked(
        s,
        t,
        c,
        sigma,
        h,
        N,
        src,
        dst,
        kappa=args.kappa,
    )
    human_path = [idx2id.get(node, str(node)) for node in path]
    print("Ranked path (node ids):", human_path)
    print(
        "Aggregated tuple at dst: c={:.4f}, sigma={:.4f}, h={:.4f}".format(
            summary.c, summary.sigma, summary.h
        )
    )
    print(f"Ranking index (cost): {summary.cost_value:.6f}")


if __name__ == "__main__":
    main()
