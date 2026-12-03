"""Smoke test: libraries import and FAISS exact vs PQ search runs on a real Tabula Sapiens h5ad.

Usage (WSL): ~/ieee-venv/bin/python -I check_env.py data/ts/kidney.h5ad
"""
import sys

import anndata as ad
import faiss
import numpy as np
import scanpy as sc
from cellxgene_census import experimental

K = 10

adata = ad.read_h5ad(sys.argv[1])
print(adata)
for col in ("cell_type", "donor_id", "tissue", "assay"):
    print(f"{col}: {adata.obs[col].nunique() if col in adata.obs else 'MISSING'}")
print("cellxgene_census.experimental.find_nearest_obs exists:", hasattr(experimental, "find_nearest_obs"))

# Raw counts -> log-normalize -> 2,000 HVG -> PCA 50
if adata.raw is not None:
    adata = ad.AnnData(adata.raw.X, obs=adata.obs, var=adata.raw.var)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
sc.pp.pca(adata, n_comps=50)
x = np.ascontiguousarray(adata.obsm["X_pca"], dtype="float32")
labels = adata.obs["cell_type"].astype(str).to_numpy()

# Query = smallest donor (donor-level split); fall back to random 10% if only one donor
donors = adata.obs["donor_id"].astype(str).to_numpy()
counts = adata.obs["donor_id"].value_counts()
if len(counts) > 1:
    is_query = donors == counts.index[-1]
    print(f"query donor {counts.index[-1]}: {is_query.sum()} cells")
else:
    is_query = np.random.default_rng(0).random(len(x)) < 0.1
    print("WARNING: single donor, random 10% query split")
xb, xq = x[~is_query], x[is_query]
yb, yq = labels[~is_query], labels[is_query]


def knn_acc(idx: np.ndarray) -> float:
    votes = [max(set(row), key=list(row).count) for row in yb[idx]]
    return float(np.mean(np.array(votes) == yq))


exact = faiss.IndexFlatL2(x.shape[1])
exact.add(xb)
_, gt = exact.search(xq, K)
print(f"exact       200 B/cell  recall@{K}=1.000  kNN acc={knn_acc(gt):.3f}")

for m in (10, 25):
    pq = faiss.IndexPQ(x.shape[1], m, 8)
    pq.train(xb)
    pq.add(xb)
    _, idx = pq.search(xq, K)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(idx, gt)])
    assert 0 < recall <= 1, recall
    print(f"PQ m={m:<3}  {m:>4} B/cell  recall@{K}={recall:.3f}  kNN acc={knn_acc(idx):.3f}")

print("ENV_OK")
