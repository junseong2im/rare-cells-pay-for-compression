"""C3 benchmark: memory / speed / rare-cell accuracy of standard ANN indexes and prior-work-like indexes (plan 9.4a).

Grid is fixed in plan 9.4a; same grid on every run. Query set, training sample and exhaustive PQ rows are rebuilt
exactly as pilot.main does, so `--check <pilot _pertype.csv>` asserts the pairing. Missing neighbours (-1 from
IVF / HNSW) are scored as misses through a sentinel reference label that never matches a query.
Timing: 12-thread batch over all queries, one warm-up then the median of TIMING_REPEATS (plan 9.4a); refine rows
read raw rows from RAM, so their latency is not disk latency.
Prior-work-like baselines follow the defaults in the original code (scmap `indexCell`; CellFishing.jl `CellIndex`);
deviations are listed in plan 9.4a.
Usage (WSL): ~/ieee-venv/bin/python -I c3.py <prepped.h5ad> <out.csv> [--seed N] [--quick] [--check <pertype.csv>]
"""
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
import pilot as P  # noqa: E402
from c2 import rerank, setup  # noqa: E402
from pilot import Scorer, dense_batches, factory_key, log, scaled_pca  # noqa: E402

PQ_BUDGETS, RQ_BUDGETS, IVF_BUDGETS = (10, 20, 40), (10, 20), (10, 20)
NLIST, NPROBE, REFINE_NPROBE, REFINE_R = 1024, (1, 4, 16, 64), 16, (100, 500)
HNSW_M, EF_SEARCH = 32, (16, 64, 256)
EMB_BYTES = 16  # scGPT-style 16 B/cell setting, on the bundled embedding (not scGPT itself)
SCMAP_GENES, SCMAP_CHUNK, SCMAP_ITER = 500, 10, 50
CF_DIMS, CF_BITS, CF_HASHES, CF_SUPERBIT = 50, 128, 4, 50
TIMING_REPEATS = 3


class Bench:
    """Scorer plus cost columns; -1 neighbours map to a sentinel reference row with a label no query has."""

    def __init__(self, y_ref: np.ndarray, y_q: np.ndarray) -> None:
        self.n_ref = len(y_ref)
        self.sc = Scorer(np.append(y_ref, y_ref.max() + 1), y_q, pd.Series(y_ref).value_counts(normalize=True))

    def add(self, space: str, method: str, nb: int, nn: np.ndarray, gt: np.ndarray, ms: float,
            index: faiss.Index | None = None, code_b: float = np.nan, disk_b: float = 0.0, build_s: float = np.nan,
            ser_b: float | None = None) -> None:
        missing = int((nn < 0).sum())
        self.sc.add(space, method, nb, np.where(nn < 0, self.n_ref, nn), gt, ms)
        if ser_b is None and index is not None:
            ser_b = len(faiss.serialize_index(index)) / self.n_ref
        self.sc.rows[-1].update(n_missing=missing, code_B=code_b, ser_B=ser_b, disk_B=disk_b, build_s=build_s)
        if missing:
            log.info("  %d missing neighbours (scored as misses)", missing)


def timed(fn: Callable[[], np.ndarray], n_q: int, repeats: int = TIMING_REPEATS) -> tuple[np.ndarray, float]:
    """One warm-up call (its result is returned), then the median of `repeats` timed calls; repeats=0 times the
    single call instead."""
    t = time.perf_counter()
    out = fn()
    ts = [time.perf_counter() - t]
    if repeats:
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
    return out, float(np.median(ts)) * 1e3 / n_q


def build(make: Callable[[], faiss.Index], x_train: np.ndarray, add: Callable[[faiss.Index], None]
          ) -> tuple[faiss.Index, float]:
    t = time.perf_counter()
    index = make()
    index.train(x_train)
    add(index)
    return index, time.perf_counter() - t


def run_ivf(b: Bench, space: str, d: int, xq: np.ndarray, gt: np.ndarray, x_train: np.ndarray,
            add: Callable[[faiss.Index], None], rows: Callable[[np.ndarray], np.ndarray], disk_b: float) -> None:
    for nb in IVF_BUDGETS:
        index, bs = build(lambda: faiss.index_factory(d, f"IVF{NLIST},PQ{nb}"), x_train, add)
        ivf, ser = faiss.extract_index_ivf(index), len(faiss.serialize_index(index)) / b.n_ref
        for p in NPROBE:
            ivf.nprobe = p
            nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
            b.add(space, f"IVF-PQ np{p}", nb, nn, gt, ms, code_b=nb, ser_b=ser, build_s=bs)
        ivf.nprobe = REFINE_NPROBE
        for r in REFINE_R:
            nn, ms = timed(lambda: rerank(index.search(xq, r)[1], xq, rows), len(xq))
            b.add(space, f"IVF-PQ np{REFINE_NPROBE} +refine{r}", nb, nn, gt, ms, code_b=nb, ser_b=ser,
                  disk_b=disk_b, build_s=bs)


def run_dense(b: Bench, space: str, xb: np.ndarray, xq: np.ndarray, train: np.ndarray) -> None:
    d, x_tr = xb.shape[1], np.ascontiguousarray(xb[train])
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt, ms = timed(lambda: flat.search(xq, P.K)[1], len(xq))
    b.add(space, "exact", d * 4, gt, gt, ms, code_b=d * 4, ser_b=d * 4.0)
    del flat

    def fixed(key: str, method: str, nb: int) -> None:
        index, bs = build(lambda: faiss.index_factory(d, key), x_tr, lambda i: i.add(xb))
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add(space, method, nb, nn, gt, ms, index, code_b=index.sa_code_size(), build_s=bs)

    for nb in PQ_BUDGETS:
        for method in ("PQ", "OPQ"):
            fixed(factory_key(method, d, nb), method, nb)
    for nb in RQ_BUDGETS:
        fixed(f"RQ{nb - 1}x8_Nqint8", "RQ", nb)  # 1 of the nb bytes holds the norm -> LUT search, not decode
    run_ivf(b, space, d, xq, gt, x_tr, lambda i: i.add(xb), lambda i: xb[i], d * 4.0)

    index, bs = build(lambda: faiss.IndexHNSWFlat(d, HNSW_M), x_tr, lambda i: i.add(xb))
    ser = len(faiss.serialize_index(index)) / b.n_ref
    for ef in EF_SEARCH:
        index.hnsw.efSearch = ef
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add(space, f"HNSW{HNSW_M} ef{ef}", d * 4, nn, gt, ms, code_b=d * 4, ser_b=ser, build_s=bs)
    if b.sc.rows[-1]["R@10"] < 0.9:
        log.warning("self-check: %s HNSW ef%d R@10 %.3f < 0.9", space, EF_SEARCH[-1], b.sc.rows[-1]["R@10"])


def run_gene(b: Bench, xr: sp.csr_matrix, xq_s: sp.csr_matrix, train: np.ndarray) -> None:
    d = xr.shape[1]
    xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
    flat = faiss.IndexFlatL2(d)
    for batch in dense_batches(xr):
        flat.add(batch)
    gt, ms = timed(lambda: flat.search(xq, P.K)[1], len(xq), repeats=0)  # ~2 min per pass: single timed call
    b.add("gene", "exact", d * 4, gt, gt, ms, code_b=d * 4, ser_b=d * 4.0)
    del flat

    def add(index: faiss.Index) -> None:
        for batch in dense_batches(xr):
            index.add(batch)

    x_tr = np.ascontiguousarray(xr[train].toarray(), dtype=np.float32)
    for nb in PQ_BUDGETS:
        index, bs = build(lambda: faiss.IndexPQ(d, nb, 8), x_tr, add)
        nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
        b.add("gene", "PQ naive split", nb, nn, gt, ms, index, code_b=nb, build_s=bs)
    # raw log-norm rows on disk: float32 value + uint16 gene id per nonzero, int32 row offset
    disk = (xr.nnz * 6 + 4 * (xr.shape[0] + 1)) / xr.shape[0]
    log.info("gene refine store: %.1f nonzeros/cell -> %.1f B/cell", xr.nnz / xr.shape[0], disk)
    run_ivf(b, "gene", d, xq, gt, x_tr, add, lambda i: xr[i].toarray().astype(np.float32), disk)


def scmap_genes(x: sp.csr_matrix) -> np.ndarray:
    """scmap selectFeatures/linearModel: log2(dropout %) ~ mean expression; top residuals, in gene order."""
    drop = 100 * (1 - np.asarray((x > 0).mean(0)).ravel())
    mean = np.asarray(x.mean(0)).ravel()
    ok = np.flatnonzero((drop > 0) & (drop < 100))
    fit = np.polyfit(mean[ok], np.log2(drop[ok]), 1)
    resid = np.log2(drop[ok]) - np.polyval(fit, mean[ok])
    return np.sort(ok[np.argsort(-resid)[:SCMAP_GENES]])


def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.where(n > 0, n, 1), dtype=np.float32)


def run_scmap(b: Bench, xr: sp.csr_matrix, xq_s: sp.csr_matrix, train: np.ndarray) -> None:
    """scmap-cell-like: M = 500/10 chunks, k = floor(sqrt(N)) k-means centroids per chunk, codes = cluster ids,
    centroids re-normalised, exhaustive cosine ADC."""
    t0 = time.perf_counter()
    genes = scmap_genes(xr[train])
    xb = l2norm(xr[:, genes].toarray())
    xq = np.ascontiguousarray(xq_s[:, genes].toarray(), dtype=np.float32)  # scmap leaves queries unnormalised
    m, k = SCMAP_GENES // SCMAP_CHUNK, math.isqrt(b.n_ref)
    nbits = math.ceil(math.log2(k))
    raw = np.full((m, 2**nbits, SCMAP_CHUNK), 1e6, np.float32)  # padding rows never win an assignment
    for j in range(m):
        km = faiss.Kmeans(SCMAP_CHUNK, k, niter=SCMAP_ITER, seed=P.SEED + j)
        km.train(np.ascontiguousarray(xb[train, j * SCMAP_CHUNK : (j + 1) * SCMAP_CHUNK]))
        raw[j, :k] = km.centroids
    index = faiss.IndexPQ(SCMAP_GENES, m, nbits, faiss.METRIC_INNER_PRODUCT)
    faiss.copy_array_to_vector(raw.ravel(), index.pq.centroids)
    index.is_trained = True
    codes = index.sa_encode(xb)  # nearest raw centroid = k-means cluster id
    normed = raw.copy()
    normed[:, :k] = raw[:, :k] / np.maximum(np.linalg.norm(raw[:, :k], axis=2, keepdims=True), 1e-12)
    faiss.copy_array_to_vector(normed.ravel(), index.pq.centroids)
    index.add_sa_codes(codes)
    bs = time.perf_counter() - t0

    flat = faiss.IndexFlatIP(SCMAP_GENES)
    flat.add(xb)
    gt, ms = timed(lambda: flat.search(l2norm(xq), P.K)[1], len(xq))
    b.add("scmap500", "exact cosine", SCMAP_GENES * 4, gt, gt, ms, code_b=SCMAP_GENES * 4, ser_b=SCMAP_GENES * 4.0)
    nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
    b.add("scmap500", f"scmap-cell-like k{k}", index.sa_code_size(), nn, gt, ms, index,
          code_b=index.sa_code_size(), build_s=bs)


def cf_projections(rng: np.random.Generator) -> list[np.ndarray]:
    """CellFishing generate_random_projections: Gaussian blocks of `superbit` rows, orthogonalised by QR."""
    q, r = divmod(CF_BITS, CF_SUPERBIT)
    sizes = [CF_SUPERBIT] * q + [r] * (r > 0)
    return [np.vstack([np.linalg.qr(rng.standard_normal((CF_DIMS, s)))[0].T for s in sizes]).astype(np.float32)
            for _ in range(CF_HASHES)]


def run_cellfishing(b: Bench, xr: sp.csr_matrix, xq_s: sp.csr_matrix, train: np.ndarray) -> None:
    """CellFishing-like: z-score + PCA 50, 4 x 128-bit sign LSH, per-hash Hamming kNN, union reranked by the
    summed 512-bit Hamming distance."""
    t0 = time.perf_counter()
    xs = xr[train]
    mean = np.asarray(xs.mean(0)).ravel()
    var = np.asarray(xs.multiply(xs).mean(0)).ravel() - mean**2
    scale = sp.diags(np.where(var > 1e-6, 1 / np.sqrt(np.maximum(var, 1e-6)), 1.0).astype(np.float32))
    pca = PCA(CF_DIMS, svd_solver="arpack", random_state=P.SEED).fit(xs @ scale)
    xb, xq = (np.ascontiguousarray(pca.transform(x @ scale), dtype=np.float32) for x in (xr, xq_s))
    projs = cf_projections(np.random.default_rng(P.SEED + 3))
    codes_b = [np.packbits(xb @ p.T >= 0, axis=1) for p in projs]
    tables = []
    for c in codes_b:
        t = faiss.IndexBinaryFlat(CF_BITS)
        t.add(c)
        tables.append(t)
    bs = time.perf_counter() - t0

    def search() -> np.ndarray:
        codes_q = [np.packbits(xq @ p.T >= 0, axis=1) for p in projs]
        cands = np.sort(np.hstack([t.search(c, P.K)[1] for t, c in zip(tables, codes_q)]), 1)
        dist = sum(np.bitwise_count(cb[cands] ^ cq[:, None, :]).sum(-1, dtype=np.int32)
                   for cb, cq in zip(codes_b, codes_q)).astype(np.float32)
        dist[:, 1:][cands[:, 1:] == cands[:, :-1]] = np.inf  # same cell found by several hashes
        return np.take_along_axis(cands, np.argsort(dist, 1, kind="stable")[:, : P.K], 1)

    flat = faiss.IndexFlatL2(CF_DIMS)
    flat.add(xb)
    gt, ms = timed(lambda: flat.search(xq, P.K)[1], len(xq))
    b.add("CF-PCA50", "exact", CF_DIMS * 4, gt, gt, ms, code_b=CF_DIMS * 4, ser_b=CF_DIMS * 4.0)
    nn, ms = timed(search, len(xq))
    ser = sum(len(faiss.serialize_index_binary(t)) for t in tables) / b.n_ref
    b.add("CF-PCA50", "CellFishing-like", CF_HASHES * CF_BITS // 8, nn, gt, ms, code_b=CF_HASHES * CF_BITS / 8,
          ser_b=ser, build_s=bs)


def run_emb(b: Bench, name: str, emb: np.ndarray, ref_idx: np.ndarray, q_idx: np.ndarray,
            train: np.ndarray) -> None:
    xb, xq = (np.ascontiguousarray(emb[i], dtype=np.float32) for i in (ref_idx, q_idx))
    d = xb.shape[1]
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt, ms = timed(lambda: flat.search(xq, P.K)[1], len(xq))
    b.add(name, "exact", d * 4, gt, gt, ms, code_b=d * 4, ser_b=d * 4.0)
    index, bs = build(lambda: faiss.index_factory(d, factory_key("OPQ", d, EMB_BYTES)),
                      np.ascontiguousarray(xb[train]), lambda i: i.add(xb))
    nn, ms = timed(lambda: index.search(xq, P.K)[1], len(xq))
    b.add(name, "OPQ", EMB_BYTES, nn, gt, ms, index, code_b=index.sa_code_size(), build_s=bs)


def main(src: str, dst: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    log.info("seed %d | reference %d | queries %d | threads %d", P.SEED, len(ref_idx), len(q_idx),
             faiss.omp_get_max_threads())
    xr, xq_s = a.X[ref_idx], a.X[q_idx]
    emb = a.obsm["X_emb"] if "X_emb" in a.obsm else a.obsm["X_scvi"]
    run_emb(b, a.uns["prep"].get("emb_name", "scVI"), emb, ref_idx, q_idx, train)
    run_dense(b, "PCA80", *scaled_pca(xr, xq_s, train), train)
    run_cellfishing(b, xr, xq_s, train)
    run_scmap(b, xr, xq_s, train)
    run_gene(b, xr, xq_s, train)

    rows = pd.DataFrame(b.sc.rows)
    per_type = pd.DataFrame(b.sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                         for r in rows.itertuples()]
    assert np.allclose(rows.loc[rows.method.str.startswith("exact"), "R@10"], 1.0), "exact rows must have R@10 = 1"
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(dst, index=False, float_format="%.4f")
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    per_type.to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        log.info("summary:\n%s", rows[["space", "method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%",
                                       "bACC common>1%", "ms/query", "code_B", "ser_B", "disk_B", "n_missing"]]
                 .round(3).to_string())
    log.info("wrote %s (+ _pertype)", dst)

    if "--check" in sys.argv:  # exhaustive PQ / exact rows must reproduce the paired pilot run
        ref = pd.read_csv(sys.argv[sys.argv.index("--check") + 1], index_col="cell_type")
        cols = [c for c in per_type.columns if c in ref.columns and c.endswith(("|acc", "|purity"))]
        diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
        log.info("check vs pilot: %d columns, max |diff| %.4g", len(cols), diff)
        assert cols and diff < 1e-3, "baseline does not reproduce the pilot run; pairing is broken"


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
