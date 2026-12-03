"""C3 add-on for the second review: same split/seed/sample/timing as c3.py.
  gene   perm + PQ 10/20/40 B: random gene permutation before the contiguous block split (mixes genes across
         sub-quantizers without a dense rotation, so sparsity is kept)
  4-bit rows retrained with k-means on 65,536 training cells, as 8-bit PQ gets (FAISS's default cap of 256 points
  per centroid gives 16-centroid sub-quantizers only 4,096): suffix " cp4096"
    gene   PQ 4-bit FastScan 10/20 B, IVF-PQ 4-bit FastScan resid np16 10/20 B
    PCA80  PQ 4-bit float-LUT 10/20 B, IVF-PQ 4-bit float-LUT np16 10/20 B, RR + PQ 4-bit FastScan 10/20 B
--check: exact rows of both spaces must reproduce the c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_rev2.py <prepped.h5ad> <out/rev2_sS_rR.csv> --seed N --check <c3_pertype.csv>
"""
import sys
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
import pilot as P  # noqa: E402
from c2 import setup  # noqa: E402
from c3 import NLIST, PQ_BUDGETS, Bench, build, timed  # noqa: E402
from pilot import dense_batches, log, scaled_pca  # noqa: E402

NPROBE = NLIST // 64
CAP = 4096  # points per centroid: 16 x 4096 = 65,536, the sample 8-bit PQ trains on (256 x 256)
FOUR_BIT = (10, 20)


def inner_pq(index: faiss.Index):
    """The ProductQuantizer inside index, through RR / IVF wrappers."""
    inner = faiss.downcast_index(index.index) if isinstance(index, faiss.IndexPreTransform) else index
    ivf = faiss.try_extract_index_ivf(inner)
    return (faiss.downcast_index(ivf) if ivf else inner).pq


def widen(index: faiss.Index) -> faiss.Index:
    inner_pq(index).cp.max_points_per_centroid = CAP
    return index


def widen_selfcheck() -> None:
    for key in ("PQ4x4fs", "PQ4x4", "IVF16,PQ4x4fsr", "RR8,PQ4x4fs", "IVF16,PQ4x4"):
        assert inner_pq(widen(faiss.index_factory(8, key))).cp.max_points_per_centroid == CAP, key
    x = np.random.default_rng(0).standard_normal((70_000, 8)).astype(np.float32)
    i, j = faiss.index_factory(8, "PQ4x4"), widen(faiss.index_factory(8, "PQ4x4"))
    i.train(x)
    j.train(x)
    assert not np.allclose(faiss.vector_to_array(i.pq.centroids), faiss.vector_to_array(j.pq.centroids))


def add_rows(b: Bench, space: str, d: int, rows: list, x_tr: np.ndarray, add, xq: np.ndarray,
             gt: np.ndarray) -> None:
    for method, nb, key in rows:
        index, bs = build(lambda: widen(faiss.index_factory(d, key)), x_tr, add)
        inner = faiss.downcast_index(index.index) if isinstance(index, faiss.IndexPreTransform) else index
        ivf = faiss.try_extract_index_ivf(inner)
        if ivf:
            ivf.nprobe = NPROBE
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add(space, f"{method} cp{CAP}", nb, nn, gt, ms, index, code_b=ivf.code_size if ivf else nb, build_s=bs)


def pca_rows(b: Bench, xb: np.ndarray, xq: np.ndarray, train: np.ndarray) -> None:
    d, x_tr = xb.shape[1], np.ascontiguousarray(xb[train])
    gt = faiss.knn(xq, xb, P.K)[1]
    b.add("PCA80", "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
    rows = [r for nb in FOUR_BIT for r in (("PQ 4-bit float-LUT", nb, f"PQ{2 * nb}x4"),
                                          (f"IVF-PQ 4-bit float-LUT np{NPROBE}", nb, f"IVF{NLIST},PQ{2 * nb}x4"),
                                          ("RR + PQ 4-bit FastScan", nb, f"RR{d},PQ{2 * nb}x4fs"))]
    add_rows(b, "PCA80", d, rows, x_tr, lambda i: i.add(xb), xq, gt)


def gene_rows(b: Bench, xr, xq_s, train: np.ndarray) -> None:
    d = xr.shape[1]
    xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    flat = faiss.IndexFlatL2(d)
    for batch in dense_batches(xr):
        flat.add(batch)
    gt = flat.search(xq, P.K)[1]
    del flat
    b.add("gene", "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
    x_tr = np.ascontiguousarray(xr[train].toarray(), dtype=np.float32)
    rows = [r for nb in FOUR_BIT for r in (("PQ 4-bit FastScan", nb, f"PQ{2 * nb}x4fs"),
                                          (f"IVF-PQ 4-bit FastScan resid np{NPROBE}", nb,
                                           f"IVF{NLIST},PQ{2 * nb}x4fsr"))]
    add_rows(b, "gene", d, rows, x_tr, lambda i: [i.add(batch) for batch in dense_batches(xr)], xq, gt)

    perm = np.random.default_rng(P.SEED + 7).permutation(d)  # one permutation per run, shared by all B
    assert sorted(perm) == list(range(d))
    xr_p, x_tr_p, xq_p = xr[:, perm], np.ascontiguousarray(x_tr[:, perm]), np.ascontiguousarray(xq[:, perm])
    for nb in PQ_BUDGETS:
        index, bs = build(lambda: faiss.index_factory(d, f"PQ{nb}"), x_tr_p,
                          lambda i: [i.add(batch) for batch in dense_batches(xr_p)])
        nn, ms = timed(lambda: index.search(xq_p, P.K)[1], len(xq_p))
        b.add("gene", "perm + PQ", nb, nn, gt, ms, index, code_b=nb, build_s=bs)


def main(src: str, dst: str, check: str) -> None:
    widen_selfcheck()
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    xr, xq_s = a.X[ref_idx], a.X[q_idx]
    xb, xq = scaled_pca(xr, xq_s, train)
    pca_rows(b, xb, xq, train)
    del xb, xq
    gene_rows(b, xr, xq_s, train)

    rows, per_type = pd.DataFrame(b.sc.rows), pd.DataFrame(b.sc.per_type)
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    ref = pd.read_csv(check, index_col="cell_type")
    cols = [c for c in per_type.columns if c.endswith(("|acc", "|purity")) and c in ref.columns]
    diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
    log.info("check vs c3 run: %d columns, max |diff| %.4g", len(cols), diff)
    assert len(cols) == 4 and diff < 1e-3, "exact rows do not reproduce the c3 run"
    keep = rows.method != "exact"
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows[keep].to_csv(dst, index=False, float_format="%.4f")
    new_cols = [c for c in per_type.columns if "|" in c and c.split("|")[1] != "exact"]
    per_type[["bin", "n_query"] + new_cols].to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type",
                                                    float_format="%.4f")
    print(rows[keep][["space", "method", "bytes", "R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query", "ser_B"]]
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--check") + 1])
