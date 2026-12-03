"""C2 ceiling for variable-rate allocation (plan 9.8d): does spending bytes unevenly help rare cell types?

Reference cells are split label-free into a sparse tier (the smallest k-means clusters in PCA space, about
SPARSE_FRAC of cells) and a dense tier. Oracle ceiling: dense tier = PQ at B/2 bytes, sparse tier = exact vectors;
both are searched and the top-10 merged by distance. A realizable version at the same average B would give the
sparse tier B/2 + 2B bytes (0.75 * B/2 + 0.25 * 2.5B = B). If even this ceiling does not beat plain PQ at B on
rare bACC while keeping common bACC, variable-rate allocation is ruled out.
ADC overestimates distance by about the cell's own quantization error, so the merge favours exact cells; the
"corr" variant subtracts the dense tier's mean quantization error (measured on its training cells; label-free).
Labels only score. Development run on TS split 0 only; not a claim.
Usage (WSL): ~/ieee-venv/bin/python -I c2_vr.py <prepped.h5ad> <out.csv> [--seed N] [--quick]
"""
import sys
from collections.abc import Callable
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
import pilot as P  # noqa: E402
from c2 import BAL_CLUSTERS, C2_BUDGETS, Rows, setup  # noqa: E402
from pilot import Scorer, dense_batches, factory_key, log, scaled_pca  # noqa: E402

SPARSE_FRAC = 0.25


def sparse_tier(xb: np.ndarray) -> np.ndarray:
    """Mask of cells in the smallest k-means clusters, whole clusters, until >= SPARSE_FRAC of cells."""
    km = faiss.Kmeans(xb.shape[1], BAL_CLUSTERS, niter=20, seed=P.SEED)
    km.train(xb)
    assign = km.index.search(xb, 1)[1][:, 0]
    sizes = np.bincount(assign, minlength=BAL_CLUSTERS)
    order = np.argsort(sizes, kind="stable")
    n_clusters = int(np.searchsorted(np.cumsum(sizes[order]), SPARSE_FRAC * len(xb))) + 1
    mask = np.isin(assign, order[:n_clusters])
    log.info("sparse tier: %d clusters, %.3f of cells, max cluster size %d", n_clusters, mask.mean(),
             sizes[order[n_clusters - 1]])
    return mask


def merge(da: np.ndarray, ia: np.ndarray, db: np.ndarray, ib: np.ndarray) -> np.ndarray:
    d, i = np.hstack([da, db]), np.hstack([ia, ib])
    return np.take_along_axis(i, np.argsort(d, 1, kind="stable")[:, : P.K], 1)


def run_space(name: str, sc: Scorer, xq: np.ndarray, gt: np.ndarray, make: Callable[[int], faiss.Index],
              rows: Rows, train: np.ndarray, sparse: np.ndarray) -> None:
    def add(index: faiss.Index, ids: np.ndarray) -> None:
        for s in range(0, len(ids), P.BATCH):
            index.add(np.ascontiguousarray(rows(ids[s : s + P.BATCH])))

    dense_ids, sparse_ids = np.flatnonzero(~sparse), np.flatnonzero(sparse)
    exact_sparse = faiss.IndexFlatL2(xq.shape[1])
    add(exact_sparse, sparse_ids)
    ds, js = exact_sparse.search(xq, P.K)
    del exact_sparse
    x_tr = np.ascontiguousarray(rows(train))
    for b in sorted({n for nb in C2_BUDGETS for n in (nb // 2, nb)}):  # plain PQ, all cells
        index = make(b)
        index.train(x_tr)
        add(index, np.arange(len(sparse)))
        sc.add(name, "plain", b, index.search(xq, P.K)[1], gt, np.nan)
    x_tr = np.ascontiguousarray(rows(train[~sparse[train]]))  # dense-tier codebook from dense-tier cells
    for nb in C2_BUDGETS:
        index = make(nb // 2)
        index.train(x_tr)
        add(index, dense_ids)
        qerr = float(((x_tr - index.sa_decode(index.sa_encode(x_tr))) ** 2).sum(1).mean())
        da, ja = index.search(xq, P.K)
        for tag, shift in (("raw", 0.0), ("corr", qerr)):
            sc.add(name, f"VR oracle {tag}", nb, merge(da - shift, dense_ids[ja], ds, sparse_ids[js]), gt, np.nan)
        log.info("%s %dB dense-tier mean qerr %.2f", name, nb, qerr)


def main(src: str, dst: str) -> None:
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    y_ref = codes[ref_idx]
    sc = Scorer(y_ref, codes[q_idx], pd.Series(y_ref).value_counts(normalize=True))
    xr, xq_s = a.X[ref_idx], a.X[q_idx]
    xb, xq = scaled_pca(xr, xq_s, train)
    sparse = sparse_tier(xb)

    flat = faiss.IndexFlatL2(xb.shape[1])
    flat.add(xb)
    gt = flat.search(xq, P.K)[1]
    sc.add("PCA80", "exact", 320, gt, gt, np.nan)
    for method in ("PQ", "OPQ"):
        run_space(f"PCA80-{method}", sc, xq, gt, lambda nb, m=method: faiss.index_factory(80, factory_key(m, 80, nb)),
                  lambda i: xb[i], train, sparse)

    d = xr.shape[1]
    flat = faiss.IndexFlatL2(d)
    for b in dense_batches(xr):
        flat.add(b)
    xq_g = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    gt = flat.search(xq_g, P.K)[1]
    del flat
    sc.add("gene", "exact", d * 4, gt, gt, np.nan)
    run_space("gene", sc, xq_g, gt, lambda nb: faiss.IndexPQ(d, nb, 8),
              lambda i: xr[i].toarray().astype(np.float32), train, sparse)

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(sc.rows)
    per_type = pd.DataFrame(sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                         for r in rows.itertuples()]
    rows.to_csv(dst, index=False, float_format="%.4f")
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    per_type.to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    with pd.option_context("display.width", 250):
        log.info("summary:\n%s", rows[["space", "method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%",
                                       "bACC mid0.1-1%", "bACC common>1%"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
