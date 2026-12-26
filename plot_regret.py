#!/usr/bin/env python3
"""Plot regret vs alpha using results from run_regret_eval.py."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description='Plot scenario costs and deviations from JSON output')
    ap.add_argument('--json', default='out/regret_eval.json')
    ap.add_argument('--out', default='regret_vs_alpha.png', help='Base output name (used if --out-cost/--out-dev not given)')
    ap.add_argument('--out-cost', help='Output image for costs plot')
    ap.add_argument('--out-dev', help='Output image for deviations plot')
    ap.add_argument('--choice', help='Select scenario choice to plot')
    args = ap.parse_args()

    data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    scenario_rows = data.get('scenario_rows')
    if not scenario_rows:
        raise SystemExit('JSON missing scenario_rows (run run_regret_eval.py first).')

    scen_ids = np.array([row['scenario'] for row in scenario_rows], dtype=float)
    opt_cost = np.array([row['opt_cost'] for row in scenario_rows], dtype=float)
    rank_cost = np.array([row['rank_cost'] for row in scenario_rows], dtype=float)
    core_cost = np.array([row['core_cost'] for row in scenario_rows], dtype=float)
    dev_rank = np.array([row['dev_rank_pct'] for row in scenario_rows], dtype=float)
    dev_core = np.array([row['dev_core_pct'] for row in scenario_rows], dtype=float)

    # Determine output filenames
    if args.out_cost:
        out_cost = args.out_cost
    else:
        stem = Path(args.out).with_suffix('').name
        out_cost = f"{stem}_costs.png"
    if args.out_dev:
        out_dev = args.out_dev
    else:
        stem = Path(args.out).with_suffix('').name
        out_dev = f"{stem}_deviations.png"

    # Plot 1: costs
    fig1, axc = plt.subplots(figsize=(8, 5))
    axc.plot(scen_ids, opt_cost, 'o-', label='Optimal cost')
    axc.plot(scen_ids, rank_cost, 's--', label='Ranked path cost')
    axc.plot(scen_ids, core_cost, '^-.', label='Core path cost')
    axc.set_xlabel('Scenario')
    axc.set_ylabel('Cost')
    axc.grid(True, ls='--', alpha=0.4)
    axc.legend(loc='best')
    axc.set_title('Scenario costs')
    fig1.tight_layout()
    plt.savefig(out_cost, dpi=150)
    plt.close(fig1)

    # Plot 2: deviations
    fig2, axd = plt.subplots(figsize=(8, 5))
    axd.plot(scen_ids, dev_rank, 'd-', color='tab:red', label='Rank Dev%')
    axd.plot(scen_ids, dev_core, 'x-', color='tab:purple', label='Core Dev%')
    axd.set_xlabel('Scenario')
    axd.set_ylabel('Deviation (%)')
    axd.axhline(0, color='k', lw=0.6)
    axd.grid(True, ls='--', alpha=0.4)
    axd.legend(loc='best')
    axd.set_title('Scenario deviations (%)')
    fig2.tight_layout()
    plt.savefig(out_dev, dpi=150)
    plt.close(fig2)

    print('Saved', out_cost)
    print('Saved', out_dev)


if __name__ == '__main__':
    main()
