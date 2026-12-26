"""Helpers for loading edge-list CSV files with Hasuike parameters.

Currently supports the FAA dataset as well as the simplified
`data/example.csv` case-study file. Header names are matched case-
insensitively and tolerate stray trailing semicolons produced by Excel
exports.
"""

from __future__ import annotations

import csv
from typing import List, Tuple, Dict

import numpy as np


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
    norm_cols = { _normalize_header(col): col for col in cols if col is not None }
    for cand in candidates:
        key = _normalize_header(cand)
        if key in norm_cols:
            return norm_cols[key]
    return None


def load_csv_graph_with_heights(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Dict[str, int], Dict[int, str]]:
    """Load an edge-list CSV with columns for source/target/c/sigma/height."""

    id2idx: dict[str, int] = {}
    idx2id: dict[int, str] = {}
    next_idx = 1
    s: List[int] = []
    t: List[int] = []
    c: List[float] = []
    sigma: List[float] = []
    h: List[float] = []

    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        s_col = _find_column(cols, 'source', 'u', 'from')
        t_col = _find_column(cols, 'target', 'v', 'to')
        c_col = _find_column(cols, 'core_c', 'c', 'cost', 'weight')
        sig_col = _find_column(cols, 'sigma', 'sig')
        h_col = _find_column(cols, 'height_h', 'height', 'h')
        if s_col is None or t_col is None or c_col is None:
            raise RuntimeError('CSV missing required columns (source/target/core_c)')

        for row in reader:
            src_raw = _clean_field(row.get(s_col))
            dst_raw = _clean_field(row.get(t_col))
            if not src_raw or not dst_raw:
                continue
            if src_raw not in id2idx:
                id2idx[src_raw] = next_idx
                idx2id[next_idx] = src_raw
                next_idx += 1
            if dst_raw not in id2idx:
                id2idx[dst_raw] = next_idx
                idx2id[next_idx] = dst_raw
                next_idx += 1
            s.append(id2idx[src_raw])
            t.append(id2idx[dst_raw])

            c_val = _clean_field(row.get(c_col))
            c.append(float(c_val))

            sig_val = _clean_field(row.get(sig_col)) if sig_col else ""
            sigma.append(float(sig_val) if sig_val else DEFAULT_SIGMA)

            h_val = _clean_field(row.get(h_col)) if h_col else ""
            h.append(float(h_val) if h_val else DEFAULT_HEIGHT)

    N = len(id2idx)
    return (
        np.array(s, dtype=int),
        np.array(t, dtype=int),
        np.array(c, dtype=float),
        np.array(sigma, dtype=float),
        np.array(h, dtype=float),
        N,
        id2idx,
        idx2id,
    )
