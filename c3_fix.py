"""C3 add-on (plan 10, after the c3_extra diagnostic of 2026-11-30): fair-setting reruns of newer quantizers.
Diagnostic on HLCA split 0 seed 0 (external/diag/): FAISS RaBitQ's default 4-bit query quantization (qb = 4)
makes IVF-RaBitQ in gene space get worse with more probes (R@10 0.137 at nprobe 1, 0.007 at 16; 0.416 at 16 with
float queries), and PCA80 holds heavy-tailed cells (1.9% have a coordinate beyond 10 SD) that wreck 8-bit lookup
tables (FastScan R@10 0.033; 0.153 after a random rotation, 0.212 with float tables). Rows added per space:
  RaBitQ qb0, IVF-RaBitQ np16 qb0   float queries (the query is not stored, so the code size is unchanged)
  RR + PQ 4-bit FastScan 10/20 B, RR + IVF-PQ 4-bit FastScan np16 10/20 B   (PCA80 only: random rotation first)
--resid (second pass): IVF-PQ 4-bit FastScan with residual codes (factory "x4fsr"), both spaces, plus RR on PCA80.
Same split/seed/training sample/timing as c3.py; --check: exact rows of both spaces must reproduce the c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_fix.py <prepped.h5ad> <out/fix_sS_rR.csv> --seed N --check <c3_pertype.csv>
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
from c3 import NLIST, Bench, build, timed  # noqa: E402
from pilot import dense_batches, log, scaled_pca  # noqa: E402

NPROBE = NLIST // 64
RESID = "--resid" in sys.argv  # second pass (2026-11-30): only the residual IVF FastScan rows, written to resid_*


def space(b: Bench, name: str, x_tr: np.ndarray, add, xq: np.ndarray, gt: np.ndarray, rotate: bool) -> None:
    d = x_tr.shape[1]
    b.add(name, "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)

    def new(method: str, nb: int, key: str, nprobe: int = 0, qb: int | None = None) -> None:
        index, bs = build(lambda: faiss.index_factory(d, key), x_tr, add)
        ivf = faiss.try_extract_index_ivf(index)
        if nprobe:
            ivf.nprobe = nprobe
        if qb is not None:
            faiss.downcast_index(ivf if ivf else index).qb = qb
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        code = ivf.code_size if ivf else index.sa_code_size()
        b.add(name, method, nb, nn, gt, ms, index, code_b=code, build_s=bs)

    if RESID:  # the factory's IVF FastScan ("...x4fs") is built with by_residual = False; "x4fsr" codes residuals
        for nb in (10, 20):
            new(f"IVF-PQ 4-bit FastScan resid np{NPROBE}", nb, f"IVF{NLIST},PQ{2 * nb}x4fsr", NPROBE)
            if rotate:
                new(f"RR + IVF-PQ 4-bit FastScan resid np{NPROBE}", nb, f"RR{d},IVF{NLIST},PQ{2 * nb}x4fsr", NPROBE)
        return
    new("RaBitQ qb0", d // 8, "RaBitQ", qb=0)
    new(f"IVF-RaBitQ np{NPROBE} qb0", d // 8, f"IVF{NLIST},RaBitQ", NPROBE, qb=0)
    if rotate:
        for nb in (10, 20):
            new("RR + PQ 4-bit FastScan", nb, f"RR{d},PQ{2 * nb}x4fs")
            new(f"RR + IVF-PQ 4-bit FastScan np{NPROBE}", nb, f"RR{d},IVF{NLIST},PQ{2 * nb}x4fs", NPROBE)


def main(src: str, dst: str, check: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    xr, xq_s = a.X[ref_idx], a.X[q_idx]

    xb, xq = scaled_pca(xr, xq_s, train)
    space(b, "PCA80", np.ascontiguousarray(xb[train]), lambda i: i.add(xb), xq, faiss.knn(xq, xb, P.K)[1], True)
    del xb, xq

    xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    flat = faiss.IndexFlatL2(xr.shape[1])
    for batch in dense_batches(xr):
        flat.add(batch)
    gt = flat.search(xq, P.K)[1]
    del flat
    x_tr = np.ascontiguousarray(xr[train].toarray(), dtype=np.float32)
    space(b, "gene", x_tr, lambda i: [i.add(batch) for batch in dense_batches(xr)], xq, gt, False)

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
    print(rows[keep][["space", "method", "bytes", "R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query"]]
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--check") + 1])
