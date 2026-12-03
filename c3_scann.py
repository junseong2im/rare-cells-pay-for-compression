"""C3 add-on (plan 10, user request 2026-11-29): ScaNN rows, same split/seed/queries as c3.py, timed like c3.py.
Per space (PCA80, gene) and code size B in {10, 20} bytes (4-bit asymmetric hashing, lut16):
  ScaNN AH            exhaustive asymmetric hashing (no tree), dimensions per block = d / (2B)
  ScaNN tree+AH l16   1,024 partitions, 16 searched (the 1/64 fraction used for IVF), same AH codes
No reordering (it would read float vectors, i.e. not an equal-memory index). Squared L2, as for FAISS; the
anisotropic threshold is left at ScaNN's default (none) because it targets inner-product search.
ScaNN trains on its own random sample of TRAIN_SAMPLE reference cells (the FAISS rows use a fixed 100,000-cell
sample). --check <c3 _pertype.csv>: exact rows of both spaces must reproduce that c3 run.
--rot (plan 10.1 follow-up): PCA80 only, rotated first by the random orthogonal matrix FAISS's "RR80" prefix uses
(seed 12345), as the fix for 8-bit lookup tables on heavy-tailed coordinates; rows "RR + ScaNN ...".
--lut256 (plan 10.1 follow-up): PCA80 only, 8-bit AH codes (hash_type lut256, d/B dimensions per block, the
layout of 8-bit PQ at B bytes) to test whether the PCA80 collapse is specific to the 4-bit lut16 mode.
--float-lut (plan 10.1 follow-up, with or without --lut256): PCA80 only, same codes but floating-point lookup tables.
The Python builder hard-codes int8 tables, so the generated text config is edited (lookup_type -> FLOAT).
ScaNN lives outside the venv (SCANN_DIR); install: pip install --no-deps --target $SCANN_DIR <scann wheel> protobuf
Usage (WSL): ~/ieee-venv/bin/python -I c3_scann.py <prepped.h5ad> <out/scann_sS_rR.csv> --seed N --check <c3_pertype.csv> [--rot | --lut256] [--float-lut]
"""
import os
import sys
import tempfile
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
SCANN_DIR = os.environ.get("SCANN_PKG_DIR", str(Path(__file__).resolve().parent / "external" / "scann_pkgs"))
sys.path.insert(0, SCANN_DIR)
import scann  # noqa: E402

import pilot as P  # noqa: E402
from c2 import setup  # noqa: E402
from c3 import Bench, timed  # noqa: E402
from pilot import dense_batches, log, scaled_pca  # noqa: E402

BUDGETS, LEAVES, LEAVES_SEARCHED, TRAIN_SAMPLE = (10, 20), 1024, 16, 100_000
LUT256, FLOAT_LUT = "--lut256" in sys.argv, "--float-lut" in sys.argv
INT_LUT = {"lut16": "lookup_type: INT8_LUT16\n", "lut256": "lookup_type: INT8\n"}  # what score_ah writes
ROT, RR_SEED = "--rot" in sys.argv, 12345  # 12345: the seed FAISS's RandomRotationMatrix uses when trained


def dir_bytes(searcher: object) -> int:
    with tempfile.TemporaryDirectory() as d:
        searcher.serialize(d)
        return sum(p.stat().st_size for p in Path(d).iterdir())


def space(b: Bench, name: str, xb: np.ndarray, xq: np.ndarray, prefix: str = "", extra_b: float = 0.0) -> None:
    d, n = xb.shape[1], len(xb)
    gt = faiss.knn(xq, xb, P.K)[1]  # exact neighbours without copying xb into an index
    b.add(name, "exact", d * 4, gt, gt, np.nan, code_b=d * 4, ser_b=d * 4.0)
    hash_type, dims, suffix = ("lut256", lambda nb: d // nb, " 8-bit") if LUT256 else ("lut16", lambda nb: d // (2 * nb), "")
    suffix += " float-LUT" if FLOAT_LUT else ""
    for nb in BUDGETS:
        for method, tree in ((prefix + "ScaNN AH" + suffix, False), (prefix + "ScaNN tree+AH l16" + suffix, True)):
            builder = scann.scann_ops_pybind.builder(xb, P.K, "squared_l2")
            if tree:
                builder = builder.tree(num_leaves=LEAVES, num_leaves_to_search=LEAVES_SEARCHED,
                                       training_sample_size=TRAIN_SAMPLE)
            builder = builder.score_ah(dims(nb), hash_type=hash_type, training_sample_size=TRAIN_SAMPLE)
            t = pd.Timestamp.now()
            if FLOAT_LUT:
                cfg = builder.create_config()
                assert cfg.count(INT_LUT[hash_type]) == 1, "unexpected ScaNN config"
                cfg = cfg.replace(INT_LUT[hash_type], "lookup_type: FLOAT\n")
                searcher = scann.scann_ops_pybind.create_searcher(xb, cfg)
            else:
                searcher = builder.build()
            bs = (pd.Timestamp.now() - t).total_seconds()
            nn, ms = timed(lambda: searcher.search_batched_parallel(xq, final_num_neighbors=P.K)[0].astype(np.int64),
                           len(xq))
            b.add(name, method, nb, nn, gt, ms, code_b=nb, ser_b=dir_bytes(searcher) / n + extra_b, build_s=bs)
            del searcher


def main(src: str, dst: str, check: str) -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src)
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    xr, xq_s = a.X[ref_idx], a.X[q_idx]

    xb, xq = scaled_pca(xr, xq_s, train)
    if ROT:  # orthogonal, so exact neighbours (and the check) are unchanged; the matrix is stored with the index
        rr = faiss.RandomRotationMatrix(xb.shape[1], xb.shape[1])
        rr.init(RR_SEED)
        xb, xq = rr.apply(xb), rr.apply(xq)
        space(b, "PCA80", xb, xq, "RR + ", xb.shape[1] ** 2 * 4 / len(xb))
    else:
        space(b, "PCA80", xb, xq)
    del xb, xq

    if not (ROT or LUT256 or FLOAT_LUT):
        xq = np.ascontiguousarray(xq_s.toarray(), dtype=np.float32)
        xb = np.empty((xr.shape[0], xr.shape[1]), np.float32)  # ScaNN needs the whole matrix in memory
        s = 0
        for batch in dense_batches(xr):
            xb[s : s + len(batch)] = batch
            s += len(batch)
        space(b, "gene", xb, xq)

    rows, per_type = pd.DataFrame(b.sc.rows), pd.DataFrame(b.sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean() for r in rows.itertuples()]
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    ref = pd.read_csv(check, index_col="cell_type")
    cols = [c for c in per_type.columns if c.endswith(("|acc", "|purity")) and c in ref.columns]
    diff = (per_type[cols] - ref.loc[per_type.index, cols]).abs().max().max()
    log.info("check vs c3 run: %d columns, max |diff| %.4g", len(cols), diff)
    assert len(cols) == (2 if ROT or LUT256 or FLOAT_LUT else 4) and diff < 1e-3, "exact rows do not reproduce the c3 run"
    keep = rows.method.str.contains("ScaNN")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows[keep].to_csv(dst, index=False, float_format="%.4f")
    per_type[["bin", "n_query"] + [c for c in per_type.columns if "ScaNN" in c]].to_csv(
        dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    print(rows[keep][["space", "method", "bytes", "R@10", "bACC rare<0.1%", "bACC common>1%", "ms/query",
                      "ser_B"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--check") + 1])
