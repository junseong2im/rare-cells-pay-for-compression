"""SCimilarity v1.1 cell embeddings for every cell of a prepped atlas.
SCimilarity's documented path: raw counts -> align_dataset(gene symbols, model gene order) -> lognorm_counts
(per 10k, log1p) -> CellEmbedding.get_embeddings (128-d, unit norm). Raw counts are read from <raw.h5ad> raw/X in
row blocks with h5py (the Tabula Sapiens file must never be opened with read_h5ad); duplicated gene symbols keep
their first column. Output npz (emb, obs_names) has the scgpt_embed.py schema, so c3_scgpt.py --name SCimilarity reads it.
Runs in ~/scgpt-venv (GPU torch) with the minimal package copy in external/scim_min.
Usage (WSL): ~/scgpt-venv/bin/python -I scim_embed.py <raw.h5ad> <prepped.h5ad> <model_dir> <out.npz>
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "external" / "scim_min"))
import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from scimilarity.cell_embedding import CellEmbedding  # noqa: E402
from scimilarity.utils import align_dataset, lognorm_counts  # noqa: E402

BLOCK = 20_000  # raw rows per block: dense aligned block is 20k x 28,231 float32 = 2.3 GB


def names(g: h5py.Group) -> pd.Index:
    return pd.Index(g[g.attrs["_index"]][:].astype(str))


def symbols(var: h5py.Group) -> np.ndarray:
    fn = var["feature_name"]
    return fn["categories"][:].astype(str)[fn["codes"][:]]


def main(raw: str, prepped: str, model: str, dst: str) -> None:
    with h5py.File(prepped, "r") as f:
        want = names(f["obs"])
    ce = CellEmbedding(model, use_gpu=True)
    with h5py.File(raw, "r") as f:
        pos = names(f["obs"]).get_indexer(want)
        assert (pos >= 0).all(), f"{(pos < 0).sum()} prepped cells missing from the raw file"
        sym = symbols(f["raw/var"])
        keep = ~pd.Index(sym).duplicated()
        print(f"{len(want):,} cells; {len(sym):,} genes, {int((~keep).sum())} duplicate symbols dropped; "
              f"{int(np.isin(sym[keep], ce.gene_order).sum()):,} of {len(ce.gene_order):,} model genes present",
              flush=True)
        x = f["raw/X"]
        indptr = x["indptr"][:]
        order = np.argsort(pos)
        emb = np.zeros((len(want), ce.latent_dim), np.float32)
        for s in range(0, indptr.size - 1, BLOCK):
            e = min(s + BLOCK, indptr.size - 1)
            sel = order[(pos[order] >= s) & (pos[order] < e)]  # output rows whose raw row is in this block
            if not len(sel):
                continue
            lo, hi = indptr[s], indptr[e]
            blk = sp.csr_matrix((x["data"][lo:hi], x["indices"][lo:hi], indptr[s : e + 1] - lo),
                                shape=(e - s, len(sym)))[pos[sel] - s][:, keep].astype(np.float32)
            a = ad.AnnData(X=blk, var=pd.DataFrame(index=sym[keep]))
            a.layers["counts"] = a.X.copy()
            a = lognorm_counts(align_dataset(a, ce.gene_order))
            emb[sel] = ce.get_embeddings(np.asarray(a.X.todense(), np.float32))
            print(f"rows {s:,}-{e:,}: {len(sel):,} cells", flush=True)
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1, atol=1e-3), f"embeddings not unit norm: {norms.min():.3f}..{norms.max():.3f}"
    np.savez(dst, emb=emb, obs_names=want.to_numpy(dtype=str))
    print("wrote", dst, emb.shape)


if __name__ == "__main__":
    main(*sys.argv[1:5])
