"""scGPT whole-human cell embeddings (zero-shot, <cls> token, L2-normalised) for a prepped atlas (plan 9.4a).

Input is the prepped 2,000-HVG log-normalised matrix; scGPT bins each cell's nonzero values by within-cell rank,
which log-normalisation does not change, so binning equals binning raw counts over the same genes. Genes missing
from the scGPT vocabulary are dropped by scgpt.embed_data. Embedded in chunks because embed_data densifies X.
Embeddings do not depend on the query split, so one file per atlas serves all splits (rows follow obs order;
obs_names are saved for the join).
Runs in its own venv (WSL): ~/scgpt-venv/bin/python -I scgpt_embed.py <prepped.h5ad> <out.npz> [--n N]
"""
import json
import os
import sys

import anndata as ad
import numpy as np
import torch
from scgpt.tasks import embed_data

MODEL_DIR = os.environ.get("SCGPT_MODEL_DIR", "models/scgpt_human")
CHUNK = 100_000
SEED = 0


def main(src: str, dst: str, n: int | None) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    a = ad.read_h5ad(src)
    if n:
        a = a[:n].copy()
    # cells with no nonzero vocabulary gene crash scGPT binning; they get a zero vector (no information)
    vocab = json.load(open(f"{MODEL_DIR}/vocab.json"))
    in_vocab = a.var.feature_name.isin(vocab).to_numpy()
    print(f"HVGs in vocabulary: {in_vocab.sum()} of {a.n_vars}", flush=True)
    ok = np.asarray((a.X[:, in_vocab] != 0).sum(1)).ravel() > 0
    print(f"cells without vocabulary genes (zero vector): {(~ok).sum()} {a.obs_names[~ok].tolist()}", flush=True)
    rows = np.flatnonzero(ok)
    parts = []
    for s in range(0, len(rows), CHUNK):
        chunk = ad.AnnData(a.X[rows[s : s + CHUNK]], var=a.var[["feature_name"]].copy())
        # return_new_adata=True breaks on current anndata (AnnData(dtype=...)); obsm keeps the row order
        out = embed_data(chunk, MODEL_DIR, gene_col="feature_name", batch_size=64, use_fast_transformer=False)
        parts.append(np.asarray(out.obsm["X_scGPT"], dtype=np.float32))
        print(f"cells {s + len(parts[-1])} / {len(rows)}", flush=True)
    emb = np.zeros((a.n_obs, 512), np.float32)
    emb[rows] = np.vstack(parts)
    assert emb.shape == (a.n_obs, 512) and np.isfinite(emb).all(), emb.shape
    np.savez(dst, emb=emb, obs_names=a.obs_names.to_numpy(dtype=str))
    print(f"wrote {dst} {emb.shape}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else None)
