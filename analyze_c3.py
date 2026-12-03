"""C3 summary over runs (plan 9.4a): per index configuration, mean [min..max] over runs of accuracy and cost, and
how many runs put it on the bytes/cell vs rare bACC Pareto frontier: RAM only (serialized index), RAM + refine
store on disk, and info-equivalent (code bytes, + log2(nlist)/8 for IVF). Then paired per-split differences for
the contrasts the paper states. Speed (ms/query) is reported, not part of the frontier.
scANVI (HLCA) and SCimilarity are trained on labels, so they are shown but kept off the frontier.
Usage (WSL): ~/ieee-venv/bin/python -I analyze_c3.py results/c3 [results/c3_hlca ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["space", "method", "bytes"]
SHOW = ["R@10", "rare_R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query", "ser_B", "disk_B"]
NLIST = 1024  # c3.py IVF coarse lists
ADD_ONS = ("scgpt", "rq", "extra", "fix", "scann", "resid", "scim", "rrscann", "lut256", "floatlut", "floatlut8", "review", "rev2")  # <add-on>_s*_r*.csv rows appended to the matching c3 run
OFF_FRONTIER = {"scANVI", "SCimilarity"}  # label-trained embeddings: upper bound, not fair baselines
ACC = "bACC rare<0.1%"


def frontier(cost: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """True where no other row has <= cost and >= rare bACC with one strict."""
    return ~np.array([((cost <= c) & (acc >= a) & ((cost < c) | (acc > a))).any() for c, a in zip(cost, acc)])


def summarize(d: Path) -> pd.DataFrame:
    def load(p: Path) -> pd.DataFrame:  # c3 run plus its add-on rows (c3_scgpt.py, c3_rq.py), if present
        base = pd.read_csv(p).replace({"method": {"RQ": "RQ Nqint8 (norm-limited)"}})  # plan 9.4b diagnostic
        extras = [p.with_name(p.name.replace("c3_", f"{k}_")) for k in ADD_ONS]
        return pd.concat([base] + [pd.read_csv(e) for e in extras if e.exists()]).assign(run=p.stem)

    runs = [load(p) for p in sorted(d.glob("c3_s*_r?.csv"))]
    for k in ADD_ONS:  # add-on files are optional per run, so say when some are missing
        n = len(list(d.glob(f"{k}_s*_r?.csv")))
        if n != len(runs):
            print(f"WARNING {d}: {n}/{len(runs)} {k} add-on files")
    df = pd.concat(runs, ignore_index=True)
    df["disk_B"] = df.disk_B.fillna(0.0)
    df["method"] = df.method.str.replace(r"^scmap-cell-like k\d+$", "scmap-cell-like", regex=True)  # k=sqrt(N) varies by split
    df["total_B"] = df.ser_B + df.disk_B
    # info-equivalent: code bytes plus the log2(nlist) bits that IVF list membership carries (ids, centroids excluded),
    # plus the refine store, which the reranked rows need
    nlist = df.method.str.extract(r"IVF(\d+)-")[0].astype(float).fillna(NLIST)  # "IVF256-PQ np4" etc. (c3_extra)
    # list id of a partitioned index: IVF anywhere in the name ("RR + IVF-..."), and ScaNN's 1,024-leaf tree
    partitioned = df.method.str.contains(r"(?:^|\+ )IVF") | df.method.str.contains("tree")
    df["info_B"] = df.code_B + np.where(partitioned, np.log2(nlist) / 8, 0.0) + df.disk_B
    assert df.code_B.notna().all(), "every row needs code_B for the info-equivalent frontier"
    for col, cost in (("on_front", "ser_B"), ("on_front_total", "total_B"), ("on_front_info", "info_B")):
        df[col] = False
        for _, t in df[~df.space.isin(OFF_FRONTIER)].groupby("run"):
            df.loc[t.index, col] = frontier(t[cost].to_numpy(), t[ACC].to_numpy())
    g = df.groupby(KEY, sort=False)
    out = pd.DataFrame({c: g[c].mean().map("{:.3f}".format) + " [" + g[c].min().map("{:.3f}".format) + ".."
                        + g[c].max().map("{:.3f}".format) + "]" for c in ("R@10", "rare_R@10", ACC, "bACC common>1%")})
    for c in ("ms/query", "ser_B", "disk_B"):
        out[c] = g[c].median().round(3)
    out["front RAM"] = g.on_front.sum().astype(str) + f"/{len(runs)}"
    out["front RAM+disk"] = g.on_front_total.sum().astype(str) + f"/{len(runs)}"
    out["front info"] = g.on_front_info.sum().astype(str) + f"/{len(runs)}"
    print(f"##### {d} ({len(runs)} runs)")
    return out, df


# (a, b): paired a - b in rare bACC. Seeds within a split barely differ, so the unit is the split (n=3).
CONTRASTS = [(("gene", "IVF-PQ np16", 10), ("gene", "PQ naive split", 10)),
             (("gene", "IVF-PQ np16", 10), ("gene", "PQ naive split", 20)),
             (("gene", "IVF-PQ np16", 20), ("gene", "PQ naive split", 20)),
             (("gene", "IVF-PQ np16", 20), ("gene", "exact", 8000)),
             (("PCA80", "IVF-PQ np16", 10), ("PCA80", "PQ", 10)),
             (("PCA80", "IVF-PQ np16", 10), ("PCA80", "PQ", 20)),
             (("PCA80", "OPQ", 10), ("PCA80", "PQ", 10)),
             (("PCA80", "RQ Nqint8 (norm-limited)", 10), ("PCA80", "PQ", 10)),
             (("PCA80", "RQ Ncqint8", 10), ("PCA80", "PQ", 10)),
             (("PCA80", "RQ Nfloat", 10), ("PCA80", "PQ", 10)),
             (("PCA80", "RQ Ncqint8", 20), ("PCA80", "PQ", 20)),
             (("PCA80", "RQ Nfloat", 20), ("PCA80", "PQ", 20)),
             (("PCA80", "RQ Ncqint8", 10), ("PCA80", "exact", 320)),
             (("PCA80", "RQ Nfloat", 10), ("PCA80", "exact", 320)),
             (("PCA80", "IVF-PQ np16", 10), ("PCA80", "RQ Ncqint8", 10)),
             (("PCA80", "IVF-PQ np16", 10), ("PCA80", "RQ Nfloat", 10)),
             (("CF-PCA50", "CellFishing-like", 64), ("PCA80", "PQ", 10)),
             (("scmap500", "scmap-cell-like", 63), ("PCA80", "PQ", 10)),
             (("scGPT", "exact", 2048), ("PCA80", "exact", 320)),
             (("scGPT", "OPQ", 16), ("PCA80", "PQ", 20)),
             (("SCimilarity", "exact", 512), ("PCA80", "exact", 320)),
             (("SCimilarity", "OPQ", 16), ("PCA80", "PQ", 20))]


def paired(df: pd.DataFrame) -> pd.DataFrame:
    by = df.assign(split=df.run.str.extract(r"_s(\d)_")[0]).groupby(KEY + ["split"])[ACC].mean()
    out = []
    for a, b in CONTRASTS:
        if a in by.index.droplevel("split") and b in by.index.droplevel("split"):
            diff = by.loc[a] - by.loc[b]
            out.append({"a": " ".join(map(str, a)), "b": " ".join(map(str, b)), "mean diff": round(diff.mean(), 3),
                        "per split": " ".join(f"{v:+.3f}" for v in diff), "splits a>b": f"{(diff > 0).sum()}/3"})
    return pd.DataFrame(out)


if __name__ == "__main__":
    with pd.option_context("display.width", 300, "display.max_rows", 300, "display.max_colwidth", 40):
        for arg in sys.argv[1:]:
            table, runs = summarize(Path(arg))
            print(table.to_string())
            print(f"paired rare bACC differences, per split (mean over seeds):\n{paired(runs).to_string()}")
