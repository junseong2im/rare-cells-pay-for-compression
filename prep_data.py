"""Week-1 data prep: Tabula Sapiens All Cells -> 10x cells, donor-level query split, 2,000-HVG log-normalized matrix.

Reads the 45 GB h5ad in row chunks. Never use read_h5ad on it (even backed): it holds 4 full matrices and OOMs.
Usage (WSL): ~/ieee-venv/bin/python -I prep_data.py <src.h5ad> <dst.h5ad> [split_seed] [ts|hlca]
The split seed picks the query donors and the HVG sample; 0 with "ts" reproduces the first split (TSP15, TSP2).
Output: obs["cell_type"] is the evaluation label (HLCA: harmonized ann_finest_level), obsm["X_emb"] the
dataset's bundled embedding (TS: scVI-50, HLCA: scANVI-30, which was trained with these labels).
"""
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset

SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
CHUNK = 50_000
N_HVG = 2000
HVG_SAMPLE_FRAC = 0.15
QUERY_FRAC = (0.08, 0.15)
CONFIGS = {
    "ts": {"assays": ("10x 3' v3", "10x 5' v2"), "label": "cell_type", "emb": "X_scvi", "emb_name": "scVI",
           "obs": ["cell_type", "cell_type_ontology_term_id", "donor_id", "tissue", "assay"]},
    "hlca": {"assays": None, "label": "ann_finest_level", "emb": "X_scanvi_emb", "emb_name": "scANVI",
             "obs": ["ann_finest_level", "cell_type", "donor_id", "study", "tissue", "assay"]},
}
CFG = CONFIGS[sys.argv[4] if len(sys.argv) > 4 else "ts"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("prep")


def log_normalize(x: sp.csr_matrix) -> sp.csr_matrix:
    """Scale each cell to 10,000 counts, then log1p (same as scanpy normalize_total + log1p)."""
    totals = np.asarray(x.sum(axis=1)).ravel()
    x = (sp.diags((1e4 / np.maximum(totals, 1)).astype(np.float32)) @ x).astype(np.float32).tocsr()
    x.data = np.log1p(x.data)
    return x


def pick_query_donors(donors: pd.Series, rng: np.random.Generator) -> list[str]:
    """Hold out whole donors, in seeded random order, until the query set is 8-15% of cells."""
    counts = donors.value_counts()
    total, n, chosen = counts.sum(), 0, []
    for d in rng.permutation(counts.index.to_numpy()):
        if (n + counts[d]) / total <= QUERY_FRAC[1]:
            chosen.append(str(d))
            n += counts[d]
        if n / total >= QUERY_FRAC[0]:
            break
    assert QUERY_FRAC[0] <= n / total <= QUERY_FRAC[1], n / total
    return chosen


def iter_rows(raw: object, keep: np.ndarray) -> Iterator[sp.csr_matrix]:
    """Yield the kept rows of raw/X, CHUNK rows of the file at a time."""
    for start in range(0, raw.shape[0], CHUNK):
        rows = keep[start : start + CHUNK]
        if rows.any():
            log.info("rows %d / %d", start, raw.shape[0])
            yield raw[start : start + CHUNK][rows]


def main(src: str, dst: str) -> None:
    rng = np.random.default_rng(SEED)
    with h5py.File(src, "r") as f:
        obs = read_elem(f["obs"])[CFG["obs"]]
        if CFG["label"] != "cell_type":
            obs = obs.rename(columns={"cell_type": "cell_type_cl"}).rename(columns={CFG["label"]: "cell_type"})
        var = read_elem(f["raw/var"])
        emb = f[f"obsm/{CFG['emb']}"][:]
        raw = sparse_dataset(f["raw/X"])

        is10x = obs["assay"].isin(CFG["assays"]).to_numpy() if CFG["assays"] else np.ones(len(obs), bool)
        donors = obs["donor_id"].astype(str)
        query_donors = pick_query_donors(donors[is10x], rng)
        is_query = donors.isin(query_donors).to_numpy()
        log.info("10x cells %d | query donors %s", is10x.sum(), query_donors)

        # Pass 1: HVG from a sample of reference cells only, so query donors cannot leak into gene choice
        sample = is10x & ~is_query & (rng.random(len(obs)) < HVG_SAMPLE_FRAC)
        hv = ad.AnnData(sp.vstack([log_normalize(c) for c in iter_rows(raw, sample)], format="csr"), var=var)
        sc.pp.highly_variable_genes(hv, n_top_genes=N_HVG, flavor="seurat")
        hvg = np.flatnonzero(hv.var["highly_variable"].to_numpy())
        del hv
        log.info("HVG selected from %d cells", sample.sum())

        # Pass 2: every 10x cell, normalized over all genes, then HVG columns kept
        x = sp.vstack([log_normalize(c)[:, hvg] for c in iter_rows(raw, is10x)], format="csr")

    out_obs = obs[is10x].copy()
    for c in out_obs.select_dtypes("category"):
        out_obs[c] = out_obs[c].cat.remove_unused_categories()
    out_obs["split"] = pd.Categorical(np.where(is_query[is10x], "query", "reference"))
    out = ad.AnnData(x, obs=out_obs, var=var.iloc[hvg][["feature_name"]].copy())
    out.obsm["X_emb"] = emb[is10x]
    out.uns["prep"] = {"seed": SEED, "query_donors": query_donors, "n_hvg": N_HVG, "hvg_sample_frac": HVG_SAMPLE_FRAC,
                       "assays": list(CFG["assays"] or ["all"]), "label": CFG["label"], "emb_name": CFG["emb_name"]}

    # Self-checks
    ref, qry = out.obs[out.obs.split == "reference"], out.obs[out.obs.split == "query"]
    assert out.n_obs == is10x.sum() and out.n_vars == N_HVG
    assert not set(ref.donor_id) & set(qry.donor_id), "donor leak between splits"
    assert np.isfinite(out.X.data).all() and (out.X.data >= 0).all()

    unseen = ~qry.cell_type.isin(set(ref.cell_type))
    freq = ref.cell_type.value_counts(normalize=True)
    freq = freq[freq > 0]
    log.info("reference %d cells, %d donors | query %d cells, %d donors", len(ref), ref.donor_id.nunique(),
             len(qry), qry.donor_id.nunique())
    log.info("query cell types %d, of which absent from reference %d (%d cells)",
             qry.cell_type.nunique(), qry.cell_type[unseen].nunique(), unseen.sum())
    log.info("reference cell types >1%% %d | 0.1-1%% %d | <0.1%% %d",
             (freq > 0.01).sum(), ((freq <= 0.01) & (freq > 0.001)).sum(), (freq <= 0.001).sum())
    log.info("X nnz %d (%.0f per cell), indices %s", out.X.nnz, out.X.nnz / out.n_obs, out.X.indices.dtype)

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(dst)
    log.info("wrote %s", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
