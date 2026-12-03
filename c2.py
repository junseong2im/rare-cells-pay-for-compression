"""C2 diagnostics: where does the rare-type loss under PQ come from? (plan 9.3, 9.7)

1. Oracle rerank: take the baseline PQ's ADC top-R and rerank it with exact distances (uncompressed vectors).
   If this recovers the rare loss, candidate generation is fine and an equal-byte reranker (9.3a) can help;
   if not, the true neighbours never reach the top R and only better codes (9.3b / training) can.
   Not equal-bytes: it reads raw vectors, so it is an upper bound, labelled "(oracle)".
2. Quantization error by cell type: squared reconstruction error of reference cells (up to QERR_PER_TYPE per type),
   absolute and relative to ||x||^2, next to the queries' exact squared distance to their 10th neighbour (d10).
   Labels are used here only to group the diagnostic, never to build an index.

Query set, training sample and baselines are rebuilt exactly as pilot.main does (same rng call order), so the
baseline rows pair with pilot.py runs; --check <pilot _pertype.csv> asserts that they match.
Usage (WSL): ~/ieee-venv/bin/python -I c2.py <prepped.h5ad> <out.csv> [--seed N] [--quick] [--check <pertype.csv>]
"""
import sys
from collections.abc import Callable
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir; pilot.py lives here
import pilot as P  # noqa: E402  # parses --seed / --quick from sys.argv
from pilot import Scorer, dense_batches, factory_key, log, scaled_pca, timed_search

C2_BUDGETS = (10, 20)  # 40B loss (~-0.015) is inside run-to-run noise of paired differences (plan 9.7)
RERANK_R = (50, 100, 500)
QERR_PER_TYPE = 300
RERANK_FLOATS = 25_000_000  # dense floats gathered per rerank chunk (~100 MB)
BAL_CLUSTERS = 1000  # fixed a priori; ~950 cells/cluster on TS, about the size of a rare (<0.1%) type

Rows = Callable[[np.ndarray], np.ndarray]  # reference-local indices -> dense float32 rows


def setup(a: ad.AnnData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror of the sampling in pilot.main; keep the rng calls in the same order."""
    rng = np.random.default_rng(P.SEED)
    ref_idx = np.flatnonzero((a.obs.split == "reference").to_numpy())
    if P.N_REF_QUICK:
        ref_idx = np.sort(rng.choice(ref_idx, P.N_REF_QUICK, replace=False))
    codes = a.obs.cell_type.cat.codes.to_numpy()
    q_pool = np.flatnonzero((a.obs.split == "query").to_numpy() & np.isin(codes, codes[ref_idx]))
    q_df = pd.DataFrame({"i": rng.permutation(q_pool)}).assign(t=lambda df: codes[df.i])
    q_idx = np.sort(q_df.groupby("t").head(P.CAP_PER_TYPE).i.to_numpy())
    train = np.sort(rng.choice(len(ref_idx), min(P.N_TRAIN, len(ref_idx)), replace=False))
    return ref_idx, q_idx, train, codes


def rerank(cands: np.ndarray, xq: np.ndarray, rows: Rows) -> np.ndarray:
    n, r = cands.shape
    step = max(1, RERANK_FLOATS // (r * xq.shape[1]))
    out = np.empty((n, P.K), np.int64)
    for s in range(0, n, step):
        c = cands[s : s + step]
        x = rows(c.ravel()).reshape(len(c), r, -1)
        dist = ((x - xq[s : s + step, None, :]) ** 2).sum(-1)
        dist[c < 0] = np.inf  # -1 = no candidate (IVF/HNSW); rows(-1) fetched the last row, never rank it
        out[s : s + step] = np.take_along_axis(c, np.argsort(dist, 1)[:, : P.K], 1)
    return out


def balanced_train(xb: np.ndarray, n: int) -> np.ndarray:
    """Label-free density-flattened codebook sample: k-means the reference in PCA space, then draw at most `cap`
    cells per cluster, with cap the smallest value giving >= n cells. Diagnostics showed rare cells are quantized
    ~2x worse because k-means codebooks follow density; this gives sparse regions more training weight."""
    km = faiss.Kmeans(xb.shape[1], BAL_CLUSTERS, niter=20, seed=P.SEED)
    km.train(xb)
    assign = km.index.search(xb, 1)[1][:, 0]
    sizes = np.bincount(assign, minlength=BAL_CLUSTERS)
    cap = next(c for c in range(1, sizes.max() + 1) if np.minimum(sizes, c).sum() >= n)
    rng = np.random.default_rng(P.SEED + 2)
    df = pd.DataFrame({"i": rng.permutation(len(xb))}).assign(c=lambda d: assign[d.i])
    out = np.sort(df.groupby("c").head(cap).i.to_numpy())
    log.info("balanced sample: %d cells, cap %d/cluster, %d of %d clusters below cap", len(out), cap,
             (sizes < cap).sum(), BAL_CLUSTERS)
    return out


class Space:
    """One feature space: exact search, then baseline PQ + oracle rerank + quantization error per budget."""

    def __init__(self, name: str, xq: np.ndarray, rows: Rows, flat: faiss.Index, sc: Scorer,
                 sel: np.ndarray, y_sel: np.ndarray) -> None:
        self.name, self.xq, self.rows, self.sc = name, xq, rows, sc
        dist, self.gt = flat.search(xq, P.K)
        sc.add(name, "exact", flat.d * 4, self.gt, self.gt, np.nan)
        self.d10 = pd.Series(dist[:, -1]).groupby(sc.y_q).mean()
        self.x_sel, self.y_sel = rows(sel), y_sel
        self.qerr: list[pd.DataFrame] = []

    def evaluate(self, method: str, nb: int, index: faiss.Index, rerank_r: tuple[int, ...] = RERANK_R) -> None:
        nn, ms = timed_search(index, self.xq)
        self.sc.add(self.name, method, nb, nn, self.gt, ms)
        _, cands = index.search(self.xq, max(rerank_r, default=P.K))
        for r in rerank_r:
            self.sc.add(self.name, f"{method} +rerank{r} (oracle)", nb, rerank(cands[:, :r], self.xq, self.rows),
                        self.gt, np.nan)
        x = self.x_sel
        err = ((x - index.sa_decode(index.sa_encode(x))) ** 2).sum(1)
        t = pd.DataFrame({"qerr": err, "qerr_rel": err / np.maximum((x**2).sum(1), 1e-12)}).groupby(self.y_sel).mean()
        self.qerr.append(t.assign(d10_query=self.d10, space=self.name, method=method, bytes=nb))


def summarize_qerr(q: pd.DataFrame, bins: pd.Series) -> None:
    q = q.assign(bin=bins.reindex(q.index).to_numpy(), ratio=q.qerr / q.d10_query)
    log.info("quantization error by bin (mean over cell types; ratio = qerr / query d10):\n%s",
             q.groupby(["space", "method", "bytes", "bin"])[["qerr_rel", "qerr", "d10_query", "ratio"]].mean()
             .round(4).to_string())


def main(src: str, dst: str) -> None:
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    y_ref = codes[ref_idx]
    ref_freq = pd.Series(y_ref).value_counts(normalize=True)
    sc = Scorer(y_ref, codes[q_idx], ref_freq)
    ref_bin = pd.Series({t: next(b for b, lo in P.BINS.items() if f > lo) for t, f in ref_freq.items()})
    rng = np.random.default_rng(P.SEED + 1)  # separate stream: must not shift pilot's sampling
    sel = pd.DataFrame({"i": rng.permutation(len(y_ref))}).assign(t=lambda df: y_ref[df.i])
    sel = np.sort(sel.groupby("t").head(QERR_PER_TYPE).i.to_numpy())
    log.info("seed %d | reference %d | queries %d | qerr cells %d", P.SEED, len(ref_idx), len(q_idx), len(sel))

    xr, xq_s = a.X[ref_idx], a.X[q_idx]
    xb, xq = scaled_pca(xr, xq_s, train)
    flat = faiss.IndexFlatL2(xb.shape[1])
    flat.add(xb)
    pca = Space("PCA80", xq, lambda i: xb[i], flat, sc, sel, y_ref[sel])
    # Same space (PCA fit on `train`), only the codebook training sample changes; same bytes, same search.
    samples = {"": (train, RERANK_R), " balanced": (balanced_train(xb, len(train)), ())}
    for nb in C2_BUDGETS:
        for method in ("PQ", "OPQ"):
            for tag, (idx, rr) in samples.items():
                index = faiss.index_factory(xb.shape[1], factory_key(method, xb.shape[1], nb))
                index.train(np.ascontiguousarray(xb[idx]))
                index.add(xb)
                pca.evaluate(method + tag, nb, index, rr)

    d = xr.shape[1]
    flat = faiss.IndexFlatL2(d)
    for b in dense_batches(xr):
        flat.add(b)
    gene = Space("gene", np.ascontiguousarray(xq_s.toarray(), dtype=np.float32),
                 lambda i: np.ascontiguousarray(xr[i].toarray(), dtype=np.float32), flat, sc, sel, y_ref[sel])
    del flat
    for tag, (idx, rr) in samples.items():
        xs = np.ascontiguousarray(xr[idx].toarray(), dtype=np.float32)
        for nb in C2_BUDGETS:
            index = faiss.IndexPQ(d, nb, 8)
            index.train(xs)
            for b in dense_batches(xr):
                index.add(b)
            gene.evaluate("PQ naive split" + tag, nb, index, rr)
        del xs

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sc.rows).to_csv(dst, index=False, float_format="%.4f")
    per_type = pd.DataFrame(sc.per_type)
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    per_type.to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    qerr = pd.concat(pca.qerr + gene.qerr)
    summarize_qerr(qerr, ref_bin)
    qerr.index = a.obs.cell_type.cat.categories[qerr.index]
    qerr.to_csv(dst.replace(".csv", "_qerr.csv"), index_label="cell_type", float_format="%.6f")
    log.info("wrote %s (+ _pertype, _qerr)", dst)

    if "--check" in sys.argv:  # baseline rows must reproduce the paired pilot run
        ref = pd.read_csv(sys.argv[sys.argv.index("--check") + 1], index_col="cell_type")
        cols = [c for c in per_type.columns if c in ref.columns and c.endswith(("|acc", "|purity"))]
        diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
        log.info("check vs pilot: %d columns, max |diff| %.4g", len(cols), diff)
        assert cols and diff < 1e-3, "baseline does not reproduce the pilot run; pairing is broken"


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
