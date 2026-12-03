"""Sanity check of prep_data.py output: HVG detection rates, and exact-kNN cell-type accuracy
of HVG space (TruncatedSVD 50, fit on reference only) vs the bundled scVI embedding.

Usage (WSL): ~/ieee-venv/bin/python -I check_prep.py data/processed/ts10x_hvg2000.h5ad
"""
import sys

import anndata as ad
import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score

K = 10
N_QUERY = 5000

a = ad.read_h5ad(sys.argv[1])
x = a.X.tocsc()
detect = np.diff(x.indptr) / a.n_obs
print(f"cells {a.n_obs}, HVG {a.n_vars}, nnz/cell {a.X.nnz / a.n_obs:.0f}, cells with 0 HVG counts "
      f"{(np.diff(a.X.indptr) == 0).sum()}")
print("HVG detection rate quantiles (5/25/50/75/95%):", np.round(np.quantile(detect, [.05, .25, .5, .75, .95]), 4))

ref = (a.obs.split == "reference").to_numpy()
seen = a.obs.cell_type.isin(set(a.obs.cell_type[ref])).to_numpy()
q_idx = np.random.default_rng(0).choice(np.flatnonzero(~ref & seen), N_QUERY, replace=False)
y_ref, y_q = a.obs.cell_type.to_numpy()[ref], a.obs.cell_type.to_numpy()[q_idx]


def knn_scores(xb: np.ndarray, xq: np.ndarray) -> tuple[float, float]:
    index = faiss.IndexFlatL2(xb.shape[1])
    index.add(np.ascontiguousarray(xb, dtype="float32"))
    _, nn = index.search(np.ascontiguousarray(xq, dtype="float32"), K)
    pred = [max(set(row), key=list(row).count) for row in y_ref[nn]]
    return float(np.mean(np.array(pred) == y_q)), float(f1_score(y_q, pred, average="macro"))


svd = TruncatedSVD(50, random_state=0).fit(a.X[ref])
for name, xb, xq in [("HVG-SVD50", svd.transform(a.X[ref]), svd.transform(a.X[q_idx])),
                     ("scVI50", a.obsm["X_scvi"][ref], a.obsm["X_scvi"][q_idx])]:
    acc, f1 = knn_scores(xb, xq)
    print(f"{name:10s} exact kNN (k={K}) on {N_QUERY} held-out-donor cells: acc={acc:.3f} macro-F1={f1:.3f}")
