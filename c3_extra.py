"""C3 additions for the paper (plan 10, user request 2026-11-29): newer FAISS index families and two sensitivity
analyses, on the same split/seed as c3.py so analyze_c3.py can append the rows to the matching c3 run.
  extra_*  timed like c3.py, appended to the c3 summary:
    PCA80  RaBitQ; IVF1024-RaBitQ np16; 4-bit FastScan PQ 10/20 B; IVF1024 + 4-bit FastScan PQ np16 10/20 B;
           SQ4, SQ8, SQfp16; HNSW32 over SQ8 (ef 256); IVF256-PQ np4 and IVF4096-PQ np64 at 10/20 B
    gene   RaBitQ; IVF1024-RaBitQ np16; 4-bit FastScan PQ 10/20 B; IVF1024 + 4-bit FastScan PQ np16 10/20 B;
           IVF256-PQ np4 and IVF4096-PQ np64 at 10/20 B
  ksens_*  untimed: the kNN vote with k in K_SENS for exact search, PQ 10/20 B and IVF1024-PQ np16 10/20 B.
nprobe scales with nlist so the searched fraction stays 1/64, as in c3 (16 of 1,024 lists).
--check <c3 _pertype.csv>: exact, PQ 10/20 B and IVF-PQ np16 rows at k = 10 must reproduce that c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_extra.py <prepped.h5ad> <out/extra_sS_rR.csv> --seed N --check <c3_pertype.csv>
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
from c2 import setup  # noqa: E402
from c3 import NLIST, Bench, build, timed  # noqa: E402
from pilot import dense_batches, factory_key, log, scaled_pca  # noqa: E402

K_SENS, K_MAX = (5, 20, 50), 50
FRACTION, NLISTS, BUDGETS = 64, (256, 4096), (10, 20)
N_CHECK = 2 * 5 * 2  # spaces x (exact, PQ 10/20, IVF-PQ 10/20) x (acc, purity)


class Run:
    def __init__(self, y_ref: np.ndarray, y_q: np.ndarray) -> None:
        self.b, self.ks = Bench(y_ref, y_q), Bench(y_ref, y_q)  # b: check + new rows; ks: k-sensitivity rows
        self.new: set[str] = set()

    def space(self, name: str, x_tr: np.ndarray, add: Callable[[faiss.Index], None], xq: np.ndarray,
              gt50: np.ndarray, pq10: Callable[[], faiss.Index], pq20: Callable[[], faiss.Index],
              pq_name: str) -> None:
        d, gt = x_tr.shape[1], gt50[:, :P.K]
        self.b.add(name, "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
        for k in K_SENS:
            self.ks.add(name, f"exact k{k}", d * 4, gt50[:, :k], gt50[:, :k], np.nan, code_b=d * 4)

        def make(key: str | Callable[[], faiss.Index]) -> tuple[faiss.Index, float]:
            return build(key if callable(key) else (lambda: faiss.index_factory(d, key)), x_tr, add)

        def sens(index: faiss.Index, method: str, nb: int) -> None:
            """k = 10 check row from the first 10 of the k = 50 result, then the k-sensitivity rows."""
            nn = index.search(xq, K_MAX)[1]
            self.b.add(name, method, nb, nn[:, :P.K], gt, np.nan)
            for k in K_SENS:
                self.ks.add(name, f"{method} k{k}", nb, nn[:, :k], gt50[:, :k], np.nan)

        def new(method: str, nb: int, key: str, params: str = "", code_b: float | None = None) -> None:
            index, bs = make(key)
            if params:
                faiss.ParameterSpace().set_index_parameters(index, params)
            nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
            ivf = faiss.try_extract_index_ivf(index)
            code = code_b if code_b is not None else (ivf.code_size if ivf else index.sa_code_size())
            self.b.add(name, method, nb, nn, gt, ms, index, code_b=code, build_s=bs)
            self.new.add(method)

        for nb, mk in ((10, pq10), (20, pq20)):
            sens(make(mk)[0], pq_name, nb)
            ivf, _ = make(f"IVF{NLIST},PQ{nb}")
            faiss.ParameterSpace().set_index_parameters(ivf, f"nprobe={NLIST // FRACTION}")
            sens(ivf, f"IVF-PQ np{NLIST // FRACTION}", nb)
            del ivf
        new("RaBitQ", d // 8, "RaBitQ")
        new(f"IVF-RaBitQ np{NLIST // FRACTION}", d // 8, f"IVF{NLIST},RaBitQ", f"nprobe={NLIST // FRACTION}")
        for nb in BUDGETS:
            new("PQ 4-bit FastScan", nb, f"PQ{2 * nb}x4fs")
            new(f"IVF-PQ 4-bit FastScan np{NLIST // FRACTION}", nb, f"IVF{NLIST},PQ{2 * nb}x4fs",
                f"nprobe={NLIST // FRACTION}")
            for n in NLISTS:
                new(f"IVF{n}-PQ np{n // FRACTION}", nb, f"IVF{n},PQ{nb}", f"nprobe={n // FRACTION}")
        if name == "PCA80":  # scalar quantization and graph-over-SQ only where the bytes stay in the compressed range
            for key, nb in (("SQ4", d // 2), ("SQ8", d), ("SQfp16", 2 * d)):
                new(key, nb, key)
            new("HNSW32-SQ8 ef256", d, "HNSW32,SQ8", "efSearch=256", code_b=d)


def main(src: str, dst: str, check: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    run = Run(codes[ref_idx], codes[q_idx])
    xr, xq_s = a.X[ref_idx], a.X[q_idx]

    xb, xq = scaled_pca(xr, xq_s, train)
    d = xb.shape[1]
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt50 = flat.search(xq, K_MAX)[1]
    del flat
    run.space("PCA80", np.ascontiguousarray(xb[train]), lambda i: i.add(xb), xq, gt50,
              lambda: faiss.index_factory(d, factory_key("PQ", d, 10)),
              lambda: faiss.index_factory(d, factory_key("PQ", d, 20)), "PQ")
    del xb, xq

    d = xr.shape[1]
    xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    flat = faiss.IndexFlatL2(d)
    for batch in dense_batches(xr):
        flat.add(batch)
    gt50 = flat.search(xq, K_MAX)[1]
    del flat

    def add(index: faiss.Index) -> None:
        for batch in dense_batches(xr):
            index.add(batch)

    run.space("gene", np.ascontiguousarray(xr[train].toarray(), dtype=np.float32), add, xq, gt50,
              lambda: faiss.IndexPQ(d, 10, 8), lambda: faiss.IndexPQ(d, 20, 8), "PQ naive split")

    cats = a.obs.cell_type.cat.categories
    ref = pd.read_csv(check, index_col="cell_type")
    for bench, out in ((run.b, dst), (run.ks, dst.replace("extra_", "ksens_"))):
        rows, per_type = pd.DataFrame(bench.sc.rows), pd.DataFrame(bench.sc.per_type)
        rare = per_type.bin == "rare<0.1%"
        rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                             for r in rows.itertuples()]
        per_type.index = cats[per_type.index]
        if bench is run.b:
            cols = [c for c in per_type.columns if c.endswith(("|acc", "|purity")) and c in ref.columns]
            diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
            log.info("check vs c3 run: %d columns, max |diff| %.4g", len(cols), diff)
            assert len(cols) == N_CHECK and diff < 1e-3, "exact / PQ / IVF-PQ rows do not reproduce the c3 run"
            rows = rows[rows.method.isin(run.new)]
            per_type = per_type[["bin", "n_query"] + [c for c in per_type.columns
                                                      if "|" in c and c.split("|")[1] in run.new]]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out, index=False, float_format="%.4f")
        per_type.to_csv(out.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
        print(rows[["space", "method", "bytes", "R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query", "code_B",
                    "ser_B"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--check") + 1])
