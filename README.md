# Shortest Path Problem with Subnormal Gaussian Fuzzy Costs: FAA case study

Code and data for the FAA case study (Section 6) of "Shortest Path Problem with
Subnormal Gaussian Fuzzy Costs" by Hande Günay Akdemir and Murat Moran.

## Setup

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Data

Both files have 1226 nodes, 2615 directed edges and the same core costs and
dispersions; only the heights differ.

| File | Heights | Used in |
| --- | --- | --- |
| `data/faa_paper.csv` | Beta(8,2), high reliability | Tables 8-12 and Figures 2-7 |
| `data/faa_low.csv` | Beta(2,5), low reliability | Table 12, low regime |

The network topology comes from the KONECT "maayan-faa" dataset
(http://konect.cc/networks/maayan-faa). Costs, dispersions and heights are
synthetic, as described in Section 6 of the paper. The heights in
`faa_low.csv` can be regenerated with `add_heights_to_csv.py` (regime `low`,
seed 42); those in `faa_paper.csv` are provided as a fixed file.

## Reproducing the results

| Result | Command |
| --- | --- |
| Table 8 | `python summarize_data.py` |
| Table 9 | `python benchmarks.py` |
| Figure 2 | `python draw_graph.py --csv data/faa_paper.csv --out out/fig2.png` |
| Figure 5 | `python alpha_cut_costs.py` (prints the plotted values) |
| Tables 10, 11 | `python run_regret_eval.py --src n2 --dst n1189 --kappa 1.2 --out out/k12.json` |
| Figures 6, 7 | `python plot_regret.py --json out/k12.json --out-cost out/fig6.png --out-dev out/fig7.png` (after the previous row) |
| Table 12, high | `python run_regret_eval.py --src n2 --dst n1189 --kappa 1.0 --out out/high.json` |
| Table 12, low | `python run_regret_eval.py --csv data/faa_low.csv --src n2 --dst n1189 --kappa 1.0 --out out/low.json` |
| Path n6 to n1125 (Section 6.6) | `python run_regret_eval.py --src n6 --dst n1125 --kappa 1.0 --out out/n6.json` |

The robustness runs use 50 scenarios and seed 42 by default. Runtimes and peak
memory in Table 9 depend on the machine. Create `out/` first if it does not exist.

## Scope

The small-network experiments in Section 5 were run in MATLAB and are not
included here.

## Licence

The code is released under the MIT licence (see `LICENSE`). The network topology
originates from KONECT; please cite the original dataset when using it.
