"""C3 add-on after the review (plan 10.4): rows asked for by the reviewer, same split/seed/sample/timing as c3.py.
  PCA80  PQ 4-bit float-LUT 10/20 B (IndexPQ, float ADC), IVF-PQ 4-bit float-LUT np16 10/20 B (residual)   [R2]
  PCA80  LVQ-like 4, 8, 4x4 (Aguerrebere et al. 2023: global mean, per-vector [min, max] uniform codes,
         two float16 constants; searched as exact L2 over the reconstructions, so its time is not comparable)  [R4]
  gene   RR + PQ 10/20/40 B: random 2,000 x 2,000 rotation before PQ (mixes genes across sub-quantizers)      [R3]
--check: exact rows of both spaces must reproduce the c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_review.py <prepped.h5ad> <out/review_sS_rR.csv> --seed N --check <c3_pertype.csv>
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
LVQ = ((4, 0), (8, 0), (4, 4))  # (primary bits, residual bits)


def lvq_reconstruct(x: np.ndarray, mean: np.ndarray, b1: int, b2: int) -> np.ndarray:
    """Encode and decode LVQ-b1[xb2]: per-vector bounds as float16, residual on [-delta/2, delta/2]."""
    u = x - mean
    lo = u.min(1, keepdims=True).astype(np.float16).astype(np.float32)
    span = u.max(1, keepdims=True) - lo
    delta = (np.where(span > 0, span, 1.0) / (2**b1 - 1)).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint((u - lo) / delta), 0, 2**b1 - 1)
    rec = lo + delta * q
    if b2:
        d2 = delta / (2**b2 - 1)
        q2 = np.clip(np.rint((u - rec + delta / 2) / d2), 0, 2**b2 - 1)
        rec = rec - delta / 2 + d2 * q2
    return (rec + mean).astype(np.float32)


def lvq_selfcheck() -> None:
    x = np.random.default_rng(0).standard_normal((500, 80)).astype(np.float32) * 3
    m = x.mean(0)
    err = [np.mean((lvq_reconstruct(x, m, b1, b2) - x) ** 2) for b1, b2 in LVQ]
    assert err[1] < err[0] / 100 and err[2] < err[0] / 100, err  # 8 and 4x4 bits are ~2^8 finer than 4 bits
    assert np.allclose(lvq_reconstruct(x[:1] * 0 + 1, m * 0 + 1, 4, 0), 1)  # constant vector survives


def pca_rows(b: Bench, xb: np.ndarray, xq: np.ndarray, train: np.ndarray) -> None:
    d, x_tr = xb.shape[1], np.ascontiguousarray(xb[train])
    gt = faiss.knn(xq, xb, P.K)[1]
    b.add("PCA80", "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
    for nb in (10, 20):
        for method, key in (("PQ 4-bit float-LUT", f"PQ{2 * nb}x4"),
                            (f"IVF-PQ 4-bit float-LUT np{NPROBE}", f"IVF{NLIST},PQ{2 * nb}x4")):
            index, bs = build(lambda: faiss.index_factory(d, key), x_tr, lambda i: i.add(xb))
            ivf = faiss.try_extract_index_ivf(index)
            if ivf:
                ivf.nprobe = NPROBE
            nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
            b.add("PCA80", method, nb, nn, gt, ms, index, code_b=ivf.code_size if ivf else index.sa_code_size(),
                  build_s=bs)
    mean = x_tr.mean(0)
    for b1, b2 in LVQ:
        nb = d * (b1 + b2) // 8 + 4
        flat = faiss.IndexFlatL2(d)
        flat.add(lvq_reconstruct(xb, mean, b1, b2))
        nn, ms = timed(lambda: flat.search(xq, P.K)[1], len(xq))
        b.add("PCA80", f"LVQ-like {b1}" + (f"x{b2}" if b2 else ""), nb, nn, gt, ms, code_b=nb, ser_b=float(nb))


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
    for nb in PQ_BUDGETS:
        index, bs = build(lambda: faiss.index_factory(d, f"RR{d},PQ{nb}"), x_tr,
                          lambda i: [i.add(batch) for batch in dense_batches(xr)])
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add("gene", "RR + PQ", nb, nn, gt, ms, index, code_b=nb, build_s=bs)  # ser_B includes the 16 MB rotation


def main(src: str, dst: str, check: str) -> None:
    lvq_selfcheck()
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
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean() for r in rows.itertuples()]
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
