"""Replication summary across runs (donor splits x seeds) of pilot.py.

Table 1: for each comparison, the per-run difference (A - B, mean over cell types in the group), then
         mean over runs, min..max, and how many runs share the sign of the mean.
Table 2: zero-code diagnostics per budget, averaged over runs and subspaces.
Usage (WSL): ~/ieee-venv/bin/python -I analyze_replication.py results/rep
"""
import sys
from pathlib import Path

import pandas as pd

BUDGETS = (10, 20, 40)
SWEEP = (10, 20, 40, 80, 200)
GROUPS = {"bACC all": ("acc", None), "bACC rare": ("acc", "rare<0.1%"), "bACC common": ("acc", "common>1%"),
          "LP all": ("purity", None), "LP rare": ("purity", "rare<0.1%")}

C2 = "--c2" in sys.argv  # c2.py outputs: balanced codebook training and oracle rerank vs baseline
runs = {p.name.removesuffix("_pertype.csv"): pd.read_csv(p, index_col="cell_type")
        for p in sorted(Path(sys.argv[1]).glob("*_pertype.csv"))}
if not C2:
    # Bundled embedding space differs by dataset (TS: scVI|exact|200, HLCA: scANVI|exact|120)
    EMB_EXACT = next(c.rsplit("|", 1)[0] for c in next(iter(runs.values())).columns
                     if "|exact|" in c and c.split("|")[0] not in ("gene", "PCA80", "SVD80"))
    EMB = EMB_EXACT.split("|")[0]


def c2_pairs() -> list[tuple[str, str, str]]:
    out = []
    for b in (10, 20):
        for space, base, exact in (("gene", "PQ naive split", "gene|exact|8000"), ("PCA80", "PQ", "PCA80|exact|320"),
                                   ("PCA80", "OPQ", "PCA80|exact|320")):
            naive = f"{space}|{base}|{b}"
            out += [(f"{b:>3}B {space} {base}: loss vs exact", naive, exact),
                    (f"{b:>3}B {space} {base}: balanced vs naive", f"{space}|{base} balanced|{b}", naive)]
            out += [(f"{b:>3}B {space} {base}: rerank{r} (oracle) vs naive", f"{space}|{base} +rerank{r} (oracle)|{b}",
                     naive) for r in (100, 500)]
            # Upper bound of an equal-byte two-stage (b/2 candidates + b/2 residual rerank) vs plain PQ at 2b
            if 2 * b in (10, 20):
                out.append((f"{2 * b:>3}B {space} {base}: bound {b}B+rerank500 (oracle) vs plain {2 * b}B",
                            f"{space}|{base} +rerank500 (oracle)|{b}", f"{space}|{base}|{2 * b}"))
    return out


def pairs() -> list[tuple[str, str, str]]:
    out = [("ceiling gene vs PCA80", "gene|exact|8000", "PCA80|exact|320"),
           (f"ceiling gene vs {EMB}", "gene|exact|8000", EMB_EXACT)]
    for b in SWEEP:
        naive = f"gene|PQ naive split|{b}"
        out += [(f"{b:>3}B zero vs naive", f"gene|PQ naive+zero|{b}", naive),
                (f"{b:>3}B adaptive vs naive", f"gene|PQ adaptive-zero|{b}", naive),
                (f"{b:>3}B loss naive vs exact", naive, "gene|exact|8000")]
    for b in BUDGETS:
        naive = f"gene|PQ naive split|{b}"
        out += [(f"{b:>3}B modules vs naive", f"gene|PQ modules|{b}", naive),
                (f"{b:>3}B gene naive vs PCA-OPQ", naive, f"PCA80|OPQ|{b}"),
                (f"{b:>3}B gene naive vs {EMB}-OPQ", naive, f"{EMB}|OPQ|{b}"),
                (f"{b:>3}B loss PCA-OPQ vs exact", f"PCA80|OPQ|{b}", "PCA80|exact|320")]
    return out


def run_diffs(a: str, b: str, metric: str, bin_: str | None) -> pd.Series:
    return pd.Series({name: (t if bin_ is None else t[t.bin == bin_]).eval(f"`{a}|{metric}` - `{b}|{metric}`").mean()
                      for name, t in runs.items()})


def summarize(d: pd.Series) -> str:
    m = d.mean()
    same = int(((d > 0) == (m > 0)).sum())
    held = d[~d.index.str.contains("_s0_")]  # split 0 was the C2 development split
    return f"{m:+.3f} [{d.min():+.3f}..{d.max():+.3f}] {same}/{len(d)}" + (f" s1-2 {held.mean():+.3f}" if C2 else "")


print(f"runs: {list(runs)}")
table = {name: {g: summarize(run_diffs(a, b, *spec)) for g, spec in GROUPS.items()}
         for name, a, b in (c2_pairs() if C2 else pairs())}
with pd.option_context("display.width", 300, "display.max_colwidth", 50):
    print(pd.DataFrame(table).T.to_string())

if C2:
    sys.exit()
diag = pd.concat([pd.read_csv(p) for p in sorted(Path(sys.argv[1]).glob("*_zerodiag.csv"))])
print("\nzero-code diagnostics (mean over runs and subspaces):")
print(diag.groupby("bytes")[["p0", "use_zero", "mse_std", "mse_zero", "mse_std_on_zero_rows",
                             "mse_std_on_nonzero_rows", "mse_zero_on_nonzero_rows"]].mean().round(4).to_string())
