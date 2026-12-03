"""Paired bootstrap 95% CIs (resampling cell types) for the key pilot comparisons.

Each cell is "mean difference A - B [CI]"; * = CI excludes 0. Ignores query-sampling noise within a type.
Usage (WSL): ~/ieee-venv/bin/python -I analyze_pilot.py results/pilot_week2_pertype.csv
"""
import sys

import numpy as np
import pandas as pd

N_BOOT = 10_000
BUDGETS = (10, 20, 40)

t = pd.read_csv(sys.argv[1], index_col="cell_type")
rng = np.random.default_rng(0)
groups = {"acc all": ("acc", t.index), "acc rare": ("acc", t.index[t.bin == "rare<0.1%"]),
          "acc common": ("acc", t.index[t.bin == "common>1%"]), "purity all": ("purity", t.index),
          "purity rare": ("purity", t.index[t.bin == "rare<0.1%"])}


def diff_ci(a: str, b: str, metric: str, rows: pd.Index) -> str:
    d = (t.loc[rows, f"{a}|{metric}"] - t.loc[rows, f"{b}|{metric}"]).to_numpy()
    boots = rng.choice(d, (N_BOOT, len(d))).mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return f"{d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}"


pairs = [("ceiling gene vs SVD80", "gene|exact|8000", "SVD80|exact|320"),
         ("ceiling gene vs scVI", "gene|exact|8000", "scVI|exact|200")]
for b in BUDGETS:
    naive = f"gene|PQ naive split|{b}"
    pairs += [(f"{b}B MAZ vs naive", f"gene|MAZ-PQ modules+zero|{b}", naive),
              (f"{b}B modules vs naive", f"gene|PQ modules|{b}", naive),
              (f"{b}B zero vs naive", f"gene|PQ naive+zero|{b}", naive),
              (f"{b}B gene naive vs SVD-OPQ", naive, f"SVD80|OPQ|{b}"),
              (f"{b}B gene naive vs scVI-OPQ", naive, f"scVI|OPQ|{b}"),
              (f"{b}B loss gene naive vs exact", naive, "gene|exact|8000"),
              (f"{b}B loss SVD-OPQ vs exact", f"SVD80|OPQ|{b}", "SVD80|exact|320")]

print(f"types: {len(t)} ({t.bin.value_counts().to_dict()}); query cells per rare type median "
      f"{t.n_query[t.bin == 'rare<0.1%'].median():.0f}, min {t.n_query.min()}")
rows = {name: {g: diff_ci(a, b, m, idx) for g, (m, idx) in groups.items()} for name, a, b in pairs}
with pd.option_context("display.width", 250, "display.max_colwidth", 30):
    print(pd.DataFrame(rows).T.to_string())
