"""Census scale experiment: memory, build time, query time and recall@10 of
compressed indexes on Census scVI embeddings of 1M, 10M and all 96.6M primary human cells (CELLxGENE 2025-11-08).
Recall only: Census labels come from many studies at different granularity, so no rare-type accuracy here.
Queries: the 1,000 cells with the smallest random key; base N: the next N keys (nested 1M < 10M < all).
Indexes per N: exact (flat L2, ground truth and timing); PQ M = 10, 25 (8-bit, 10/25 B); IVF-PQ with nlist ~ sqrt(N)
(1,024 / 4,096 / 16,384) and nprobe = nlist/64; HNSW32 over floats where it fits in RAM (N <= 10M).
Training sample: 1,000,000 base cells (k-means needs >= 39 points per centroid; 16,384 lists -> 640k).
The full base is streamed from the memmap once; every index is filled in the same pass.
Usage (WSL, nothing else heavy running): ~/ieee-venv/bin/python -I scale.py [N ...]
Output: census/scale_results.csv (one row per N x index), appended as each N finishes.
"""
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DIM, K, NQ, NTRAIN, CHUNK, SEED, THREADS = 50, 10, 1000, 1_000_000, 2_000_000, 0, 12
NLIST = {1_000_000: 1024, 10_000_000: 4096}  # all cells: 16,384


def keys(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).random(n)


def rank_bounds(key: np.ndarray, n_base: int) -> tuple[float, float]:
    """Key thresholds: queries have key < q_hi, base has q_hi <= key < b_hi."""
    q_hi = np.partition(key, NQ)[NQ]
    b_hi = np.inf if n_base >= len(key) - NQ else np.partition(key, NQ + n_base)[NQ + n_base]
    return q_hi, b_hi


def stream(mm: np.memmap, sel):
    """Yield the selected rows of each sequential chunk (sequential reads avoid random-access memmap overhead)."""
    for s in range(0, len(mm), CHUNK):
        m = sel(s, min(s + CHUNK, len(mm)))
        if m.any():
            yield np.ascontiguousarray(mm[s : s + CHUNK][m])


def timed_search(index: faiss.Index, xq: np.ndarray) -> tuple[np.ndarray, float]:
    index.search(xq[:50], K)  # warm-up
    ts, nn = [], None
    for _ in range(3):
        t = time.perf_counter()
        nn = index.search(xq, K)[1]
        ts.append(time.perf_counter() - t)
    return nn, 1000 * float(np.median(ts)) / len(xq)


def recall(nn: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(nn, gt)]))


def ser_bytes(index: faiss.Index) -> int:
    return len(faiss.serialize_index(index))


def run(n_base: int, mm: np.memmap, key: np.ndarray, xq: np.ndarray, xt: np.ndarray) -> list[dict]:
    """xt: the 1M smallest-key base cells, i.e. the 1M base itself and the training sample of every N."""
    q_hi, b_hi = rank_bounds(key, n_base)
    n_base = int(((key >= q_hi) & (key < b_hi)).sum())
    in_base = lambda s, e: (key[s:e] >= q_hi) & (key[s:e] < b_hi)  # noqa: E731
    chunks = [xt] if n_base == len(xt) else stream(mm, in_base)  # chunk order = row order, as gt ids assume
    nlist = NLIST.get(n_base, 16384)
    print(f"N={n_base:,} queries {len(xq)} train {len(xt):,} nlist {nlist}", flush=True)

    specs = {f"PQ{m}": faiss.IndexPQ(DIM, m, 8) for m in (10, 25)}
    for m in (10, 25):
        specs[f"IVF{nlist}-PQ{m} np{nlist // 64}"] = faiss.index_factory(DIM, f"IVF{nlist},PQ{m}")
    build = {}
    for name, idx in specs.items():
        t = time.perf_counter()
        idx.train(xt)
        build[name] = time.perf_counter() - t
    hnsw = faiss.IndexHNSWFlat(DIM, 32) if n_base <= 10_000_000 else None
    if hnsw is not None:
        hnsw.hnsw.efConstruction = 40
    flat = faiss.IndexFlatL2(DIM)
    d_best = np.full((len(xq), K), np.inf, np.float32)
    i_best = np.full((len(xq), K), -1, np.int64)
    offset = 0
    for x in chunks:
        d, i = faiss.knn(xq, x, K)  # exact neighbours of this chunk, merged below
        d_all, i_all = np.hstack([d_best, d]), np.hstack([i_best, i + offset])
        o = np.argsort(d_all, axis=1)[:, :K]
        d_best, i_best = np.take_along_axis(d_all, o, 1), np.take_along_axis(i_all, o, 1)
        for name, idx in specs.items():
            t = time.perf_counter()
            idx.add(x)
            build[name] += time.perf_counter() - t
        if hnsw is not None:
            t = time.perf_counter()
            hnsw.add(x)
            build["HNSW32"] = build.get("HNSW32", 0.0) + time.perf_counter() - t
            flat.add(x)
        offset += len(x)
    assert offset == n_base, (offset, n_base)
    gt = i_best
    rows = []
    if hnsw is not None:  # exact timing only where the floats fit in RAM next to the other indexes
        nn, ms = timed_search(flat, xq)
        rows.append(dict(method="exact", code_B=4 * DIM, ser_B=4 * DIM, build_s=0.0, ms_query=ms, R10=recall(nn, gt)))
        del flat
        for ef in (64, 256):
            hnsw.hnsw.efSearch = ef
            nn, ms = timed_search(hnsw, xq)
            rows.append(dict(method=f"HNSW32 ef{ef}", code_B=4 * DIM, ser_B=ser_bytes(hnsw) / n_base,
                             build_s=build["HNSW32"], ms_query=ms, R10=recall(nn, gt)))
        del hnsw
    for name, idx in specs.items():
        ivf = faiss.try_extract_index_ivf(idx)
        if ivf is not None:
            ivf.nprobe = nlist // 64
        nn, ms = timed_search(idx, xq)
        code = ivf.code_size if ivf is not None else idx.sa_code_size()
        rows.append(dict(method=name, code_B=code, ser_B=ser_bytes(idx) / n_base, build_s=build[name],
                         ms_query=ms, R10=recall(nn, gt)))
    for r in rows:
        r.update(N=n_base, nlist=nlist)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    return rows


def main() -> None:
    faiss.omp_set_num_threads(THREADS)
    n = len(np.load(OUT / "joinids.npy", mmap_mode="r"))
    assert len((OUT / "done.txt").read_text().split()) == -(-n // 1_000_000), "fetch_emb.py has not finished"
    mm = np.memmap(OUT / "emb_primary.f32", np.float32, "r", shape=(n, DIM))
    key = keys(n)
    q_hi = np.partition(key, NQ)[NQ]
    t_hi = np.partition(key, NQ + NTRAIN)[NQ + NTRAIN]
    xq, xt = [], []  # one pass for the queries and the 1M base / training sample
    for s in range(0, n, CHUNK):
        k, x = key[s : s + CHUNK], mm[s : s + CHUNK]
        xq.append(np.ascontiguousarray(x[k < q_hi]))
        xt.append(np.ascontiguousarray(x[(k >= q_hi) & (k < t_hi)]))
    xq, xt = np.concatenate(xq), np.concatenate(xt)
    assert len(xq) == NQ and len(xt) == NTRAIN, (len(xq), len(xt))
    sizes = [int(a) for a in sys.argv[1:]] or [NTRAIN, 10_000_000, n]
    out = OUT / "scale_results.csv"
    for size in sizes:
        rows = pd.DataFrame(run(size, mm, key, xq, xt))
        rows.to_csv(out, mode="a", header=not out.exists(), index=False, float_format="%.5g")
    print("SCALE_DONE")


if __name__ == "__main__":
    main()
