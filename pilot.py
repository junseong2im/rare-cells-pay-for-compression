"""Pilot: at equal bytes/cell, compare PQ variants in several spaces on held-out-donor queries.

Spaces: gene (2,000 HVG log-expression), PCA-80 (per-gene unit variance, centered; fit on reference),
SVD-80 (uncentered, kept for comparison with the first run), scVI-50 (bundled embedding).
Gene space: budget sweep of naive split / +zero code / adaptive zero code, plus co-expression modules at 10/20/40 B.

Metrics (per query, then averaged per cell type):
  R@10   retrieval fidelity: share of the exact top-10 neighbours (same space) the index returns.
  LP@10  neighbour label purity: share of the returned 10 neighbours whose cell type equals the query's.
  bACC   kNN label transfer: majority vote of the 10 neighbours is the query's cell type (no trained classifier).
Usage (WSL): ~/ieee-venv/bin/python -I pilot.py <prepped.h5ad> <out.csv> [--seed N] [--quick]
"""
import logging
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import f1_score

K = 10
BUDGETS = (10, 20, 40)  # bytes/cell = sub-quantizers x 8 bits; each divides 2,000 and DENSE_DIM
SWEEP_BUDGETS = (10, 20, 40, 80, 200)  # gene-space zero-code sweep: subspace width 200 -> 10 genes
DENSE_DIM = 80
BATCH = 50_000
HELD_FRAC = 0.2  # share of the codebook-training sample held out to pick zero vs standard codebook
BINS = {"common>1%": 0.01, "mid0.1-1%": 0.001, "rare<0.1%": 0.0}  # lower bound of reference frequency
QUICK = "--quick" in sys.argv
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
CAP_PER_TYPE, N_TRAIN, N_REF_QUICK = (10, 10_000, 30_000) if QUICK else (200, 100_000, None)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("pilot")


def dense_batches(x: sp.csr_matrix, perm: np.ndarray | None = None) -> Iterator[np.ndarray]:
    for s in range(0, x.shape[0], BATCH):
        b = x[s : s + BATCH].toarray()
        yield np.ascontiguousarray(b if perm is None else b[:, perm], dtype=np.float32)


def as_dense(x: sp.csr_matrix, perm: np.ndarray | None = None) -> np.ndarray:
    return np.vstack(list(dense_batches(x, perm)))


def timed_search(index: faiss.Index, xq: np.ndarray) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    _, nn = index.search(xq, K)
    return nn, (time.perf_counter() - t) * 1e3 / len(xq)


class Scorer:
    """Per-type R@10 / LP@10 / bACC, binned by the true type's reference frequency."""

    def __init__(self, y_ref: np.ndarray, y_q: np.ndarray, ref_freq: pd.Series) -> None:
        self.y_ref, self.y_q = y_ref, y_q
        f = ref_freq.reindex(np.unique(y_q)).to_numpy()
        self.type_bin = pd.Series([next(b for b, lo in BINS.items() if fr > lo) for fr in f], index=np.unique(y_q))
        self.rows: list[dict] = []
        self.per_type: dict[str, pd.Series] = {"bin": self.type_bin, "n_query": pd.Series(y_q).value_counts()}

    def add(self, space: str, method: str, nbytes: int, nn: np.ndarray, gt: np.ndarray, ms: float) -> None:
        nn_lab = self.y_ref[nn]
        pred = np.array([np.bincount(r).argmax() for r in nn_lab])
        by_type = pd.DataFrame({"acc": pred == self.y_q, "purity": (nn_lab == self.y_q[:, None]).mean(1),
                                "recall": (nn[:, :, None] == gt[:, None, :]).any(2).mean(1)}).groupby(self.y_q).mean()
        rare = self.type_bin == "rare<0.1%"
        row = {"space": space, "method": method, "bytes": nbytes, "R@10": by_type.recall.mean(),
               "macroF1": f1_score(self.y_q, pred, labels=np.unique(self.y_q), average="macro"),
               "LP@10": by_type.purity.mean(), "rare_LP@10": by_type.purity[rare].mean(), "ms/query": ms}
        for b in BINS:
            row[f"bACC {b}"] = by_type.acc[self.type_bin == b].mean()
        self.rows.append(row)
        for metric in ("acc", "purity", "recall"):
            self.per_type[f"{space}|{method}|{nbytes}|{metric}"] = by_type[metric]
        log.info("%-6s %-22s %5dB R@10=%.3f LP@10=%.3f rareLP=%.3f bACC rare=%.3f common=%.3f", space, method, nbytes,
                 row["R@10"], row["LP@10"], row["rare_LP@10"], row["bACC rare<0.1%"], row["bACC common>1%"])


def gene_modules(svd: TruncatedSVD, n_modules: int) -> np.ndarray:
    """Equal-size co-expression modules: k-means on normalized gene loadings, then capacity-limited greedy assignment.
    Returns a gene permutation that makes each module a contiguous PQ subspace."""
    emb = (svd.components_.T * svd.singular_values_).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    km = faiss.Kmeans(emb.shape[1], n_modules, niter=50, seed=SEED)
    km.train(emb)
    dist = ((emb[:, None, :] - km.centroids[None]) ** 2).sum(-1)
    cap, assign, size = len(emb) // n_modules, np.full(len(emb), -1), np.zeros(n_modules, int)
    for flat in np.argsort(dist, axis=None):
        g, m = divmod(int(flat), n_modules)
        if assign[g] < 0 and size[m] < cap:
            assign[g], size[m] = m, size[m] + 1
    assert (assign >= 0).all() and (size == cap).all()
    return np.argsort(assign, kind="stable")


def kmeans_centroids(x: np.ndarray, k: int) -> np.ndarray:
    km = faiss.Kmeans(x.shape[1], k, niter=25, seed=SEED)
    km.train(np.ascontiguousarray(x))
    return km.centroids


def nearest_sq_dist(x: np.ndarray, cents: np.ndarray) -> np.ndarray:
    index = faiss.IndexFlatL2(cents.shape[1])
    index.add(np.ascontiguousarray(cents))
    return index.search(np.ascontiguousarray(x), 1)[0][:, 0]


def zero_codebook(sub: np.ndarray) -> np.ndarray:
    """Code 0 = all-zero subvector; codes 1..255 = k-means on the nonzero subvectors only."""
    cents = np.zeros((256, sub.shape[1]), np.float32)
    nz = sub[np.abs(sub).sum(1) > 0]
    if len(nz):
        k = min(255, len(nz))
        cents[1 : k + 1] = kmeans_centroids(nz, k)
    return cents


def train_custom(index: faiss.IndexPQ, sample: np.ndarray, mode: str, nbytes: int, diag: list[dict]) -> None:
    """mode 'zero': zero codebook in every subspace.
    mode 'adaptive': per subspace, keep whichever of zero / standard codebook has lower held-out MSE (unsupervised),
    and log the error decomposition used to explain where the zero code pays off."""
    m, dsub = index.pq.M, index.pq.dsub
    n_fit = int(len(sample) * (1 - HELD_FRAC))
    cents = np.zeros((m, 256, dsub), np.float32)
    for j in range(m):
        sub = np.ascontiguousarray(sample[:, j * dsub : (j + 1) * dsub])
        if mode == "zero":
            cents[j] = zero_codebook(sub)
            continue
        fit, held = sub[:n_fit], sub[n_fit:]
        c_zero, c_std = zero_codebook(fit), kmeans_centroids(fit, 256)
        e_zero, e_std = nearest_sq_dist(held, c_zero), nearest_sq_dist(held, c_std)
        is0 = np.abs(held).sum(1) == 0
        use_zero = e_zero.mean() < e_std.mean()
        cents[j] = c_zero if use_zero else c_std
        diag.append({"bytes": nbytes, "subspace": j, "p0": is0.mean(), "mse_std": e_std.mean(),
                     "mse_zero": e_zero.mean(), "mse_std_on_zero_rows": e_std[is0].mean() if is0.any() else 0.0,
                     "mse_std_on_nonzero_rows": e_std[~is0].mean(), "mse_zero_on_nonzero_rows": e_zero[~is0].mean(),
                     "use_zero": use_zero})
    faiss.copy_array_to_vector(cents.ravel(), index.pq.centroids)
    index.is_trained = True


def run_gene_space(xr: sp.csr_matrix, xq_s: sp.csr_matrix, train: np.ndarray, svd: TruncatedSVD,
                   sc: Scorer, diag: list[dict]) -> None:
    d = xr.shape[1]
    flat = faiss.IndexFlatL2(d)
    for b in dense_batches(xr):
        flat.add(b)
    xq = as_dense(xq_s)
    gt, ms = timed_search(flat, xq)
    del flat
    sc.add("gene", "exact", d * 4, gt, gt, ms)
    xs = as_dense(xr[train])
    for nb in SWEEP_BUDGETS:
        variants = [("PQ naive split", None, "std"), ("PQ naive+zero", None, "zero"),
                    ("PQ adaptive-zero", None, "adaptive")]
        if nb in BUDGETS:
            perm = gene_modules(svd, nb)
            variants += [("PQ modules", perm, "std"), ("MAZ-PQ modules+zero", perm, "zero")]
        for method, p, mode in variants:
            index = faiss.IndexPQ(d, nb, 8)
            sample = xs if p is None else np.ascontiguousarray(xs[:, p])
            if mode == "std":
                index.train(sample)
            else:
                train_custom(index, sample, mode, nb, diag)
            for b in dense_batches(xr, p):
                index.add(b)
            nn, ms = timed_search(index, xq if p is None else np.ascontiguousarray(xq[:, p]))
            sc.add("gene", method, nb, nn, gt, ms)


def factory_key(method: str, d: int, nb: int) -> str:
    """Rotate into DENSE_DIM dims when the budget does not divide d (scVI-50)."""
    if method == "PQ":
        return f"PQ{nb}" if d % nb == 0 else f"RR{DENSE_DIM},PQ{nb}"
    return f"OPQ{nb},PQ{nb}" if d % nb == 0 else f"OPQ{nb}_{DENSE_DIM},PQ{nb}"


def run_dense_space(space: str, xb: np.ndarray, xq: np.ndarray, train: np.ndarray, methods: tuple[str, ...],
                    sc: Scorer) -> None:
    d = xb.shape[1]
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    gt, ms = timed_search(flat, xq)
    sc.add(space, "exact", d * 4, gt, gt, ms)
    for nb in BUDGETS:
        for method in methods:
            index = faiss.index_factory(d, factory_key(method, d, nb))
            index.train(np.ascontiguousarray(xb[train]))
            index.add(xb)
            nn, ms = timed_search(index, xq)
            sc.add(space, method, nb, nn, gt, ms)


def scaled_pca(xr: sp.csr_matrix, xq: sp.csr_matrix, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard baseline: per-gene unit variance (stats from the reference train sample), centered PCA."""
    xs = xr[train]
    mean = np.asarray(xs.mean(0)).ravel()
    var = np.asarray(xs.multiply(xs).mean(0)).ravel() - mean**2
    scale = sp.diags(np.where(var > 1e-6, 1 / np.sqrt(np.maximum(var, 1e-6)), 1.0).astype(np.float32))
    pca = PCA(DENSE_DIM, svd_solver="arpack", random_state=SEED).fit(xs @ scale)
    return pca.transform(xr @ scale).astype(np.float32), pca.transform(xq @ scale).astype(np.float32)


def main(src: str, dst: str) -> None:
    rng = np.random.default_rng(SEED)
    a = ad.read_h5ad(src)
    ref_idx = np.flatnonzero((a.obs.split == "reference").to_numpy())
    if N_REF_QUICK:
        ref_idx = np.sort(rng.choice(ref_idx, N_REF_QUICK, replace=False))
    codes = a.obs.cell_type.cat.codes.to_numpy()
    y_ref = codes[ref_idx]
    q_pool = np.flatnonzero((a.obs.split == "query").to_numpy() & np.isin(codes, y_ref))
    q_df = pd.DataFrame({"i": rng.permutation(q_pool)}).assign(t=lambda df: codes[df.i])
    q_idx = np.sort(q_df.groupby("t").head(CAP_PER_TYPE).i.to_numpy())
    sc = Scorer(y_ref, codes[q_idx], pd.Series(y_ref).value_counts(normalize=True))
    log.info("seed %d | query donors %s | reference %d | queries %d over %d types | bins %s", SEED,
             a.uns["prep"]["query_donors"], len(ref_idx), len(q_idx), len(sc.type_bin),
             sc.type_bin.value_counts().to_dict())

    train = np.sort(rng.choice(len(ref_idx), min(N_TRAIN, len(ref_idx)), replace=False))
    xr, xq = a.X[ref_idx], a.X[q_idx]
    svd = TruncatedSVD(DENSE_DIM, random_state=SEED).fit(xr[train])
    emb = a.obsm["X_emb"] if "X_emb" in a.obsm else a.obsm["X_scvi"]  # first TS prep stored it as X_scvi
    run_dense_space(a.uns["prep"].get("emb_name", "scVI"), np.ascontiguousarray(emb[ref_idx], dtype=np.float32),
                    np.ascontiguousarray(emb[q_idx], dtype=np.float32), train, ("OPQ",), sc)
    run_dense_space("SVD80", svd.transform(xr).astype(np.float32), svd.transform(xq).astype(np.float32), train,
                    ("OPQ",), sc)
    run_dense_space("PCA80", *scaled_pca(xr, xq, train), train, ("PQ", "OPQ"), sc)
    diag: list[dict] = []
    run_gene_space(xr, xq, train, svd, sc, diag)

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sc.rows).to_csv(dst, index=False, float_format="%.4f")
    per_type = pd.DataFrame(sc.per_type)
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    per_type.to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    pd.DataFrame(diag).to_csv(dst.replace(".csv", "_zerodiag.csv"), index=False, float_format="%.6f")
    log.info("wrote %s (+ _pertype, _zerodiag)", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
