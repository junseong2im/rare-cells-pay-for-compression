"""Why 4-bit ScaNN AH and FAISS FastScan collapse on PCA80 (results, newer quantizers), on one run.
Prints the share of reference cells with a PCA80 coordinate beyond 10 SD; recall@10 against exact search of
10-byte ScaNN AH (with the share of its returned scores that are exactly zero), FAISS 4-bit PQ with 8-bit
(FastScan) and float lookup tables; the same after clipping at 5 and 10 SD; and ScaNN AH on synthetic Gaussian
data with the same per-dimension variances. Descriptive only, writes nothing.
Usage (WSL): ~/ieee-venv/bin/python -I scann_lut_diag.py <prepped.h5ad>   (paper: data/processed/hlca_hvg2000_s0.h5ad)
"""
import os
import sys
from pathlib import Path

import anndata as ad
import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, os.environ.get("SCANN_PKG_DIR", str(Path(__file__).resolve().parent / "external" / "scann_pkgs")))
import scann  # noqa: E402

from c2 import setup  # noqa: E402
from pilot import scaled_pca  # noqa: E402

K = 10
DIMS_PER_BLOCK = 4  # 80 dims in 20 blocks of 4-bit codes = 10 bytes, as the 10-byte ScaNN rows of c3_scann.py
AH_TRAIN = 100_000


def recall(nn: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(nn, gt)]))


def scann_ah(xb: np.ndarray, xq: np.ndarray, gt: np.ndarray) -> str:
    s = scann.scann_ops_pybind.builder(xb, K, "squared_l2").score_ah(
        DIMS_PER_BLOCK, hash_type="lut16", training_sample_size=AH_TRAIN).build()
    nn, dist = s.search_batched(xq, final_num_neighbors=K)
    return f"ScaNN AH R@10 {recall(nn, gt):.4f} (zero scores {(dist == 0).mean():.3f})"


def faiss_pq(key: str, xb: np.ndarray, xq: np.ndarray, train: np.ndarray, gt: np.ndarray) -> str:
    idx = faiss.index_factory(xb.shape[1], key)
    idx.train(np.ascontiguousarray(xb[train]))
    idx.add(xb)
    return f"FAISS {key} R@10 {recall(idx.search(xq, K)[1], gt):.4f}"


def report(tag: str, xb: np.ndarray, xq: np.ndarray, train: np.ndarray) -> None:
    xb, xq = np.ascontiguousarray(xb, dtype=np.float32), np.ascontiguousarray(xq, dtype=np.float32)
    gt = faiss.knn(xq, xb, K)[1]
    print(f"{tag}: {scann_ah(xb, xq, gt)}; {faiss_pq('PQ20x4fs', xb, xq, train, gt)}; "
          f"{faiss_pq('PQ20x4', xb, xq, train, gt)}", flush=True)


def main(src: str) -> None:
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, _ = setup(a)
    xb, xq = scaled_pca(a.X[ref_idx], a.X[q_idx], train)
    sd = xb.std(0)
    z = np.abs(xb / sd).max(1)
    print(f"{len(xb):,} reference cells; share with a coordinate beyond 10 SD {(z > 10).mean():.4f}, "
          f"max {z.max():.1f} SD", flush=True)
    report("unclipped", xb, xq, train)
    for c in (5, 10):
        report(f"clipped at {c} SD", np.clip(xb, -c * sd, c * sd), np.clip(xq, -c * sd, c * sd), train)
    rng = np.random.default_rng(0)
    g = (rng.standard_normal((len(xb) + len(xq), xb.shape[1])) * sd).astype(np.float32)
    report("synthetic Gaussian, same SDs", g[:len(xb)], g[len(xb):], train)


if __name__ == "__main__":
    main(sys.argv[1])
