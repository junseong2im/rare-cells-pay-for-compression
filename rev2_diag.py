"""Second-review diagnostics (descriptive, no new index rows).
  donors <ts|hlca>      : query donors per split, their overlap, reference cells shared by the splits, and rare
                          reference types that are never scored because no split has query cells of them
  displace <h5ad> <out> : gene space, PQ 10 B (first split and seed): role of each neighbour (kept / dropped /
                          intruder) with exact distance, ADC error and reconstruction error, as c2_displace.py does
                          for PCA80; plus, for PQ 10/20/40 B, how many gene blocks are all zero and how far an
                          all-zero block is from the nearest PQ centroid (the error a reserved zero code removes)
Usage (WSL): ~/ieee-venv/bin/python -I rev2_diag.py donors ts
             ~/ieee-venv/bin/python -I rev2_diag.py displace <prepped.h5ad> <out_prefix> --seed 0
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir

FILES = {"ts": ["data/processed/ts10x_hvg2000.h5ad"] + [f"data/processed/ts10x_hvg2000_s{s}.h5ad" for s in (1, 2)],
         "hlca": [f"data/processed/hlca_hvg2000_s{s}.h5ad" for s in range(3)]}


def obs_col(h: h5py.File, name: str) -> np.ndarray:
    g = h["obs"][name]
    cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]])
    return cats[g["codes"][:]]


def donors(atlas: str) -> None:
    splits = []
    for f in FILES[atlas]:
        with h5py.File(f, "r") as h:
            splits.append(pd.DataFrame({k: obs_col(h, k) for k in ("donor_id", "split", "cell_type")}))
    n = len(splits[0])
    assert all(len(s) == n and (s.donor_id.to_numpy() == splits[0].donor_id.to_numpy()).all() for s in splits)
    qd = [set(s.donor_id[s.split == "query"]) for s in splits]
    print(f"{atlas}: {n} cells, {splits[0].donor_id.nunique()} donors")
    for i, d in enumerate(qd):
        print(f"  split {i}: {len(d)} query donors, {np.mean(splits[i].split == 'query'):.3f} of cells")
    for i in range(3):
        for j in range(i + 1, 3):
            shared_ref = np.mean((splits[i].split == "reference").to_numpy() & (splits[j].split == "reference").to_numpy())
            print(f"  splits {i},{j}: {len(qd[i] & qd[j])} shared query donors; {shared_ref:.3f} of cells in both references")
    never_q = set(splits[0].donor_id) - set().union(*qd)
    size = splits[0].donor_id.value_counts(normalize=True)
    print(f"  donors never in a query set: {len(never_q)} ({size[list(never_q)].sum():.3f} of cells); "
          f"largest {size.head(3).round(3).to_dict()}")
    # rare reference types (<= 0.1 %) with no query cell in any split are never scored
    unscored = []
    for i, s in enumerate(splits):
        ref_f = s.cell_type[s.split == "reference"].value_counts(normalize=True)
        rare = set(ref_f[ref_f <= 0.001].index)
        q_types = set(s.cell_type[s.split == "query"])
        unscored.append({t for t in rare if t not in q_types})
        print(f"  split {i}: {len(rare)} rare reference types, {len(rare & q_types)} scored")
    never = set.intersection(*unscored)
    only_big = [t for t in never if set(splits[0].donor_id[splits[0].cell_type == t]) <= never_q]
    print(f"  rare in every split and never scored: {len(never)}; of these, all cells in never-query donors: "
          f"{len(only_big)}")


def displace(src: str, dst: str) -> None:
    import anndata as ad
    import faiss

    import pilot as P
    from c2 import setup
    from c2_displace import pair_rows
    from pilot import dense_batches, log

    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    y_ref, y_q = codes[ref_idx], codes[q_idx]
    ref_freq = pd.Series(y_ref).value_counts(normalize=True)
    to_bin = {t: next(b for b, lo in P.BINS.items() if f > lo) for t, f in ref_freq.items()}
    xr = a.X[ref_idx]
    xq = np.ascontiguousarray(a.X[q_idx].toarray(), dtype=np.float32)
    d = xr.shape[1]
    flat = faiss.IndexFlatL2(d)
    for batch in dense_batches(xr):
        flat.add(batch)
    gt = flat.search(xq, P.K)[1]
    del flat
    x_tr = np.ascontiguousarray(xr[train].toarray(), dtype=np.float32)
    tr_bin = np.array([to_bin[c] for c in y_ref[train]])

    zero_rows = []
    for nb in (10, 20, 40):
        index = faiss.index_factory(d, f"PQ{nb}")
        index.train(x_tr)
        w = d // nb
        cent = faiss.vector_to_array(index.pq.centroids).reshape(nb, 256, w)
        zero_err = (cent ** 2).sum(2).min(1)  # squared distance of an all-zero block to its nearest centroid
        blocks = x_tr.reshape(len(x_tr), nb, w)
        is_zero = ~blocks.any(2)
        rec = index.sa_decode(index.sa_encode(x_tr)).reshape(len(x_tr), nb, w)
        blk_err = ((blocks - rec) ** 2).sum(2)
        for bn in ("all", "rare<0.1%", "common>1%"):
            m = np.ones(len(x_tr), bool) if bn == "all" else tr_bin == bn
            zero_rows.append(dict(bytes=nb, genes_per_block=w, cells=bn, zero_block_frac=is_zero[m].mean(),
                                  zero_block_err=blk_err[m][is_zero[m]].mean() if is_zero[m].any() else np.nan,
                                  nonzero_block_err=blk_err[m][~is_zero[m]].mean(),
                                  min_centroid_sq_norm_median=float(np.median(zero_err))))
        if nb == 10:
            for batch in dense_batches(xr):
                index.add(batch)
            pq = index.search(xq, P.K)[1]
    zero = pd.DataFrame(zero_rows)

    ids = np.unique(np.concatenate([gt.ravel(), pq.ravel()]))
    ids = ids[ids >= 0]
    local = np.full(len(ref_idx), -1)
    local[ids] = np.arange(len(ids))
    xb = np.ascontiguousarray(xr[ids].toarray(), dtype=np.float32)
    xhat = index.sa_decode(index.sa_encode(xb))
    in_pq = (gt[:, :, None] == pq[:, None, :]).any(2)
    in_gt = (pq[:, :, None] == gt[:, None, :]).any(2)
    gl, pl = local[gt], local[pq]
    t = pd.concat([pair_rows(xq, np.where(in_pq, gl, -1), "kept", xb, xhat),
                   pair_rows(xq, np.where(in_pq, -1, gl), "dropped", xb, xhat),
                   pair_rows(xq, np.where(in_gt, -1, pl), "intruder", xb, xhat)])
    t = t.assign(q_bin=[to_bin[c] for c in y_q[t.q]], same_type=y_ref[ids[t.i]] == y_q[t.q])
    summary = t.groupby(["q_bin", "role"]).agg(n=("err", "size"), exact=("exact", "mean"), err=("err", "mean"),
                                               qerr=("qerr", "mean"), same_type=("same_type", "mean"))
    corr = t.groupby("role")[["err", "qerr"]].corr().xs("err", level=-1)["qerr"]
    corr["all"] = t[["err", "qerr"]].corr().loc["err", "qerr"]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{dst}_displace.csv", float_format="%.4f")
    zero.to_csv(f"{dst}_zeroblocks.csv", index=False, float_format="%.5f")
    with pd.option_context("display.width", 200):
        log.info("gene PQ 10 B displacement:\n%s", summary.round(3).to_string())
        log.info("corr(err, qerr):\n%s", corr.round(3).to_string())
        log.info("zero blocks:\n%s", zero.round(4).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "donors":
        donors(sys.argv[2])
    else:
        displace(sys.argv[2], sys.argv[3])
