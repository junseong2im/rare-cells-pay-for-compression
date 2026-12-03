"""C3 post hoc grid change (plan 9.4a/9.4b): RQ rows with a usable norm, PCA80 space, same split/seed as c3.py.
c3.py's RQ{B-1}x8_Nqint8 is norm-limited (c3_rq_diag.py), so this adds, per budget nb in RQ_BUDGETS:
  RQ Ncqint8   RQ{nb-1}x8_Ncqint8 (norm as a 256-centroid k-means byte)
  RQ Nfloat    RQ{nb-4}x8_Nfloat  (float32 norm)
Timed like c3.py. PQ10 is re-timed as an anchor (its ms is stored in column pq10_anchor_ms; the row itself is not
saved). --check <c3 run _pertype.csv> asserts that PCA80 exact and PQ10 reproduce that c3 run.
Writes <out>.csv / <out>_pertype.csv with RQ rows only; analyze_c3.py appends them to the matching c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_rq.py <prepped.h5ad> <out.csv> --seed N --check <c3_pertype.csv>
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
from c3 import RQ_BUDGETS, Bench, build, timed  # noqa: E402
from pilot import factory_key, log, scaled_pca  # noqa: E402

VARIANTS = (("RQ Ncqint8", lambda nb: f"RQ{nb - 1}x8_Ncqint8"), ("RQ Nfloat", lambda nb: f"RQ{nb - 4}x8_Nfloat"))
ANCHOR_BYTES = 10


def main(src: str, dst: str, check: str) -> None:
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
    del flat

    def fixed(key: str, method: str, nb: int) -> float:
        index, bs = build(lambda: faiss.index_factory(d, key), x_tr, lambda i: i.add(xb))
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add("PCA80", method, nb, nn, gt, ms, index, code_b=index.sa_code_size(), build_s=bs)
        return ms

    anchor_ms = fixed(factory_key("PQ", d, ANCHOR_BYTES), "PQ", ANCHOR_BYTES)
    for nb in RQ_BUDGETS:
        for method, key in VARIANTS:
            fixed(key(nb), method, nb)

    rows, per_type = pd.DataFrame(b.sc.rows), pd.DataFrame(b.sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                         for r in rows.itertuples()]
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]

    ref = pd.read_csv(check, index_col="cell_type")
    cols = [c for c in per_type.columns if c.startswith(("PCA80|exact|", f"PCA80|PQ|{ANCHOR_BYTES}|"))
            and c.endswith(("|acc", "|purity")) and c in ref.columns]
    diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
    log.info("check vs c3 run: %d columns, max |diff| %.4g | PQ10 anchor %.3f ms/query", len(cols), diff, anchor_ms)
    assert len(cols) == 4 and diff < 1e-3, "PCA80 exact / PQ10 do not reproduce the c3 run; pairing is broken"

    keep = rows.method.str.startswith("RQ ")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows[keep].assign(pq10_anchor_ms=anchor_ms).to_csv(dst, index=False, float_format="%.4f")
    rq_cols = [c for c in per_type.columns if "|RQ " in c]
    per_type[["bin", "n_query"] + rq_cols].to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type",
                                                  float_format="%.4f")
    print(rows[["method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query", "code_B",
                "ser_B"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--check") + 1])
