"""C3 post hoc diagnostic (plan 9.4b): why does IVF-PQ beat exhaustive PQ on rare types at equal code bytes?
Per space (PCA80, gene) and IVF budget nb, the index is built exactly as c3.run_ivf, then:
  qerr     squared reconstruction error on c2's per-type reference sample (sa_decode(sa_encode(x)) = centroid +
           decoded residual), next to c2's PQ rows from its _qerr.csv; 'IVF centroid only' is the error of the
           coarse centroid alone (the 1.25 B the list id carries)
  np1024   search over every list (no candidate filter), untimed; np16 is re-run and must reproduce the c3 run
Checks: PQ10 qerr reproduces c2 (PCA80 PQ, gene PQ naive split), IVF code = nb + 2 B, IVF error < centroid-only.
Usage (WSL): ~/ieee-venv/bin/python -I c3_qerr.py <prepped.h5ad> <out.csv> --seed N --c2 <c2 _qerr.csv>
             --c3 <c3 _pertype.csv>   -> <out>.csv (search rows), <out>_qerr.csv (per-type qerr incl. c2 PQ rows)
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
from c2 import QERR_PER_TYPE, setup, summarize_qerr  # noqa: E402
from c3 import IVF_BUDGETS, NLIST, Bench  # noqa: E402
from pilot import dense_batches, factory_key, log, scaled_pca  # noqa: E402

CHECK_NPROBE, ANCHOR_BYTES = 16, 10
C2_PQ = {"PCA80": "PQ", "gene": "PQ naive split"}  # c2's exhaustive PQ rows, the comparison for IVF-PQ


def arg(flag: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1]


class Diag:
    def __init__(self, b: Bench, sel_y: np.ndarray, cats: pd.Index) -> None:
        self.b, self.y, self.cats, self.qerr = b, sel_y, cats, []

    def add_qerr(self, x: np.ndarray, recon: np.ndarray, space: str, method: str, nb: int) -> float:
        err = ((x - recon) ** 2).sum(1)
        t = pd.DataFrame({"qerr": err, "qerr_rel": err / np.maximum((x**2).sum(1), 1e-12)}).groupby(self.y).mean()
        t.index = self.cats[t.index]
        self.qerr.append(t.assign(space=space, method=method, bytes=nb))
        return float(err.mean())

    def space(self, space: str, x_tr: np.ndarray, add: Callable[[faiss.Index], None], x_sel: np.ndarray,
              xq: np.ndarray, gt: np.ndarray, anchor: faiss.Index) -> None:
        d = x_tr.shape[1]
        self.b.add(space, "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
        anchor.train(x_tr)
        self.add_qerr(x_sel, anchor.sa_decode(anchor.sa_encode(x_sel)), space, "anchor " + C2_PQ[space], ANCHOR_BYTES)
        for nb in IVF_BUDGETS:
            index = faiss.index_factory(d, f"IVF{NLIST},PQ{nb}")
            index.train(x_tr)
            add(index)
            assert index.sa_code_size() == nb + 2, f"IVF code is {index.sa_code_size()} B, expected list id + {nb}"
            ivf = faiss.extract_index_ivf(index)
            err = self.add_qerr(x_sel, index.sa_decode(index.sa_encode(x_sel)), space, "IVF-PQ", nb)
            cents = ivf.quantizer.reconstruct_n(0, ivf.nlist)
            cen = self.add_qerr(x_sel, cents[ivf.quantizer.search(x_sel, 1)[1][:, 0]], space, "IVF centroid only", nb)
            log.info("%s IVF-PQ%d qerr %.4f vs centroid only %.4f", space, nb, err, cen)
            assert err < cen, "IVF decode is not centroid + residual"
            for p in (CHECK_NPROBE, NLIST):
                ivf.nprobe = p
                self.b.add(space, f"IVF-PQ np{p}", nb, index.search(xq, P.K)[1], gt, np.nan, code_b=nb, ser_b=np.nan)
            del index


def main(src: str, dst: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    y_ref, cats = codes[ref_idx], a.obs.cell_type.cat.categories
    ref_freq = pd.Series(y_ref).value_counts(normalize=True)
    ref_bin = pd.Series({cats[t]: next(b for b, lo in P.BINS.items() if f > lo) for t, f in ref_freq.items()})
    rng = np.random.default_rng(P.SEED + 1)  # c2.main's qerr sample: same stream, same order
    sel = pd.DataFrame({"i": rng.permutation(len(y_ref))}).assign(t=lambda df: y_ref[df.i])
    sel = np.sort(sel.groupby("t").head(QERR_PER_TYPE).i.to_numpy())
    diag = Diag(Bench(y_ref, codes[q_idx]), y_ref[sel], cats)

    xr, xq_s = a.X[ref_idx], a.X[q_idx]
    xb, xq = scaled_pca(xr, xq_s, train)
    d = xb.shape[1]
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt = flat.search(xq, P.K)[1]
    del flat
    diag.space("PCA80", np.ascontiguousarray(xb[train]), lambda i: i.add(xb), xb[sel], xq, gt,
               faiss.index_factory(d, factory_key("PQ", d, ANCHOR_BYTES)))
    del xb, xq

    d = xr.shape[1]
    xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    flat = faiss.IndexFlatL2(d)
    for batch in dense_batches(xr):
        flat.add(batch)
    gt = flat.search(xq, P.K)[1]
    del flat

    def add(index: faiss.Index) -> None:
        for batch in dense_batches(xr):
            index.add(batch)

    diag.space("gene", np.ascontiguousarray(xr[train].toarray(), dtype=np.float32), add,
               np.ascontiguousarray(xr[sel].toarray(), dtype=np.float32), xq, gt, faiss.IndexPQ(d, ANCHOR_BYTES, 8))

    # checks: the PQ anchors reproduce c2's qerr, np16 reproduces the c3 run
    c2 = pd.read_csv(arg("--c2"), index_col="cell_type")
    new = pd.concat(diag.qerr)
    for space, method in C2_PQ.items():
        ref = c2[(c2.space == space) & (c2.method == method) & (c2.bytes == ANCHOR_BYTES)].qerr
        mine = new[(new.space == space) & (new.method == "anchor " + method)].qerr
        rel = ((mine - ref.loc[mine.index]).abs() / ref.loc[mine.index]).max()
        log.info("check %s %s%d qerr vs c2: %d types, max rel diff %.3g", space, method, ANCHOR_BYTES, len(mine), rel)
        assert len(mine) == len(ref) and rel < 1e-3, "qerr sample or codebook does not reproduce c2"
    rows, per_type = pd.DataFrame(diag.b.sc.rows), pd.DataFrame(diag.b.sc.per_type)
    per_type.index = cats[per_type.index]
    c3 = pd.read_csv(arg("--c3"), index_col="cell_type")
    cols = [c for c in per_type.columns if f"|IVF-PQ np{CHECK_NPROBE}|" in c and c.endswith(("|acc", "|purity"))]
    diff = (per_type[cols] - c3.loc[per_type.index, cols]).abs().max().max()
    log.info("check IVF-PQ np%d vs c3 run: %d columns, max |diff| %.4g", CHECK_NPROBE, len(cols), diff)
    assert len(cols) == 2 * 2 * len(IVF_BUDGETS) and diff < 1e-3, "IVF index does not reproduce the c3 run"

    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean() for r in rows.itertuples()]
    base = c2[c2.method.isin(C2_PQ.values()) & c2.bytes.isin(IVF_BUDGETS)]
    d10 = c2.groupby(["space", c2.index]).d10_query.first()
    new["d10_query"] = [d10[(s, t)] for s, t in zip(new.space, new.index)]
    qerr = pd.concat([base, new[~new.method.str.startswith("anchor")]])
    summarize_qerr(qerr, ref_bin)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(dst, index=False, float_format="%.4f")
    qerr.to_csv(dst.replace(".csv", "_qerr.csv"), index_label="cell_type", float_format="%.6f")
    print(rows[["space", "method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%", "bACC common>1%"]]
          .round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
