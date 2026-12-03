"""Post-hoc C3 diagnostic (plan 9.4a): is the weak RQ row limited by its 8-bit norm rather than by its codes?
PCA80 space, same split/seed as c3.py. Rows per budget nb:
  RQ Nqint8 (c3)       RQ{nb-1}x8_Nqint8, FAISS LUT search (what c3.py reports)
  RQ decoded exact     the same codes decoded to float, exact L2 search (no norm term; nb-1 B of codes)
  RQ Ncqint8           RQ{nb-1}x8_Ncqint8: norm quantised with a 256-centroid k-means instead of uniform int8
  RQ Nfloat            RQ{nb-4}x8_Nfloat: float32 norm, same total bytes
If 'decoded exact' scales with bytes while 'Nqint8' does not, the c3 RQ row measures the norm, not RQ.
Timings are not meaningful here (single call). Usage (WSL):
  ~/ieee-venv/bin/python -I c3_rq_diag.py <prepped.h5ad> <out.csv> [--seed N]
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
from c3 import RQ_BUDGETS, Bench, build  # noqa: E402
from pilot import scaled_pca  # noqa: E402


def main(src: str, dst: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    xb, xq = scaled_pca(a.X[ref_idx], a.X[q_idx], train)
    d, x_tr = xb.shape[1], np.ascontiguousarray(xb[train])
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt = flat.search(xq, P.K)[1]
    b.add("PCA80", "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)

    def lut(key: str, method: str, nb: int) -> faiss.Index:
        index, bs = build(lambda: faiss.index_factory(d, key), x_tr, lambda i: i.add(xb))
        b.add("PCA80", method, nb, index.search(xq, P.K)[1], gt, np.nan, index, code_b=index.sa_code_size(),
              build_s=bs)
        return index

    for nb in RQ_BUDGETS:
        index = lut(f"RQ{nb - 1}x8_Nqint8", "RQ Nqint8 (c3)", nb)
        dec = faiss.IndexFlatL2(d)
        dec.add(index.sa_decode(index.sa_encode(xb)))
        b.add("PCA80", "RQ decoded exact", nb, dec.search(xq, P.K)[1], gt, np.nan, code_b=nb - 1, ser_b=nb - 1.0)
        lut(f"RQ{nb - 1}x8_Ncqint8", "RQ Ncqint8", nb)
        lut(f"RQ{nb - 4}x8_Nfloat", "RQ Nfloat", nb)

    rows, per_type = pd.DataFrame(b.sc.rows), pd.DataFrame(b.sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                         for r in rows.itertuples()]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(dst, index=False, float_format="%.4f")
    print(rows[["method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%", "bACC common>1%", "code_B", "ser_B"]]
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
