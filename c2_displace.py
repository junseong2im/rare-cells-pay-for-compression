"""C2 displacement diagnostic (PCA80): which reference cells does PQ drop from a query's exact top-10, which
cells replace them, and how wrong is each one's ADC distance?

Roles per query: kept (in exact and PQ top-10), dropped (exact only), intruder (PQ only).
Per pair: err = ADC^2 - exact^2 (ADC^2 = ||q - decode(code_i)||^2, also for OPQ since the rotation is orthogonal),
qerr = ||x_i - decode(code_i)||^2, same_type (ref cell's type == query's), and the ref cell's frequency bin.
Labels only group the diagnostic.
Usage (WSL): ~/ieee-venv/bin/python -I c2_displace.py <prepped.h5ad> <out.csv> [--seed N]
"""
import sys
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
import pilot as P  # noqa: E402
from c2 import C2_BUDGETS, setup  # noqa: E402
from pilot import factory_key, log, scaled_pca  # noqa: E402


def pair_rows(q: np.ndarray, nn: np.ndarray, role: str, xb: np.ndarray, xhat: np.ndarray) -> pd.DataFrame:
    """One row per (query, neighbour) pair; nn holds -1 where the role has no member at that slot."""
    qi, slot = np.nonzero(nn >= 0)
    i = nn[qi, slot]
    exact = ((q[qi] - xb[i]) ** 2).sum(1)
    return pd.DataFrame({"q": qi, "i": i, "role": role, "exact": exact,
                         "err": ((q[qi] - xhat[i]) ** 2).sum(1) - exact, "qerr": ((xb[i] - xhat[i]) ** 2).sum(1)})


def main(src: str, dst: str) -> None:
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    y_ref, y_q = codes[ref_idx], codes[q_idx]
    ref_freq = pd.Series(y_ref).value_counts(normalize=True)
    to_bin = {t: next(b for b, lo in P.BINS.items() if f > lo) for t, f in ref_freq.items()}
    xb, xq = scaled_pca(a.X[ref_idx], a.X[q_idx], train)
    flat = faiss.IndexFlatL2(xb.shape[1])
    flat.add(xb)
    gt = flat.search(xq, P.K)[1]
    out = []
    for nb in C2_BUDGETS:
        for method in ("PQ", "OPQ"):
            index = faiss.index_factory(xb.shape[1], factory_key(method, xb.shape[1], nb))
            index.train(np.ascontiguousarray(xb[train]))
            index.add(xb)
            pq = index.search(xq, P.K)[1]
            xhat = index.sa_decode(index.sa_encode(xb))
            in_pq = (gt[:, :, None] == pq[:, None, :]).any(2)
            in_gt = (pq[:, :, None] == gt[:, None, :]).any(2)
            t = pd.concat([pair_rows(xq, np.where(in_pq, gt, -1), "kept", xb, xhat),
                           pair_rows(xq, np.where(in_pq, -1, gt), "dropped", xb, xhat),
                           pair_rows(xq, np.where(in_gt, -1, pq), "intruder", xb, xhat)])
            out.append(t.assign(method=method, bytes=nb, q_bin=[to_bin[c] for c in y_q[t.q]],
                                ref_bin=[to_bin[c] for c in y_ref[t.i]], same_type=y_ref[t.i] == y_q[t.q]))
    df = pd.concat(out, ignore_index=True)
    df["ref_common"] = df.ref_bin == "common>1%"
    summary = df.groupby(["method", "bytes", "q_bin", "role"]).agg(
        n=("err", "size"), err_mean=("err", "mean"), err_median=("err", "median"), qerr=("qerr", "mean"),
        exact=("exact", "mean"), same_type=("same_type", "mean"), ref_common=("ref_common", "mean"))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dst, float_format="%.4f")
    # Does a pair's ADC error track its own qerr? (a per-cell correction only works if it does)
    corr = df.groupby(["method", "bytes", "role"])[["err", "qerr"]].corr().xs("err", level=-1)["qerr"]
    with pd.option_context("display.width", 200):
        log.info("displacement summary:\n%s", summary.round(3).to_string())
        log.info("corr(err, qerr) per role:\n%s", corr.round(3).to_string())
    log.info("wrote %s", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
