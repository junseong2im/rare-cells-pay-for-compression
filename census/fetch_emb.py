"""Fetch the Census 2025-11-08 human scVI embedding (CxG-czi-15, 50-d) of all primary cells into a float32 memmap.
Resumable: chunks already written are listed in done.txt.
Output: census/emb_primary.f32 (n x 50, rows in soma_joinid order), census/joinids.npy, census/done.txt
Usage (WSL): ~/census-venv/bin/python -I fetch_emb.py
"""
from pathlib import Path

import numpy as np
import tiledbsoma as soma

import cellxgene_census

V, DIM, CHUNK = "2025-11-08", 50, 1_000_000
OUT = Path(__file__).resolve().parent
URI = f"s3://cellxgene-contrib-public/contrib/cell-census/soma/{V}/CxG-czi-15"
CTX = soma.SOMATileDBContext(tiledb_config={"vfs.s3.no_sign_request": "true", "vfs.s3.region": "us-west-2"})


def joinids() -> np.ndarray:
    p = OUT / "joinids.npy"
    if not p.exists():
        with cellxgene_census.open_soma(census_version=V) as c:
            obs = c["census_data"]["homo_sapiens"].obs
            j = obs.read(value_filter="is_primary_data == True", column_names=["soma_joinid"]).concat()
        np.save(p, np.sort(j["soma_joinid"].to_numpy()))
    return np.load(p)


def main() -> None:
    j = joinids()
    n = len(j)
    path = OUT / "emb_primary.f32"
    mm = np.memmap(path, np.float32, "r+" if path.exists() else "w+", shape=(n, DIM))
    done_file = OUT / "done.txt"
    done = set(map(int, done_file.read_text().split())) if done_file.exists() else set()
    with soma.open(URI, context=CTX) as e:
        for c, s in enumerate(range(0, n, CHUNK)):
            if c in done:
                continue
            ids = j[s : s + CHUNK]
            t = e.read(coords=(ids, slice(None))).tables().concat()
            rows = np.searchsorted(ids, t["soma_dim_0"].to_numpy())
            block = np.full((len(ids), DIM), np.nan, np.float32)
            block[rows, t["soma_dim_1"].to_numpy()] = t["soma_data"].to_numpy()
            assert not np.isnan(block).any(), f"chunk {c}: missing embedding values"
            mm[s : s + len(ids)] = block
            mm.flush()
            with done_file.open("a") as f:
                f.write(f"{c}\n")
            print(f"chunk {c + 1}/{-(-n // CHUNK)} rows {s}-{s + len(ids)}", flush=True)
    print("FETCH_DONE", n, "cells")


if __name__ == "__main__":
    main()
