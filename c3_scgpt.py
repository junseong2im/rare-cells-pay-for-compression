"""C3 add-on (plan 9.4a): scGPT whole-human zero-shot embedding rows (exact + OPQ16), same queries/reference as
c3.py for the given split and seed. Embeddings come from scgpt_embed.py (one npz per atlas, joined on obs_names).
Run after the c3 batch so timings are not disturbed. Writes <out>.csv / <out>_pertype.csv with c3 columns;
analyze_c3.py appends these rows to the matching c3 run.
Usage (WSL): ~/ieee-venv/bin/python -I c3_scgpt.py <prepped.h5ad> <emb.npz> <out.csv> [--seed N] [--name SPACE]
--name labels the space (default scGPT); SCimilarity rows use --name SCimilarity with scim_embed.py output.
"""
import sys
from pathlib import Path

import anndata as ad
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from c2 import setup  # noqa: E402
from c3 import Bench, run_emb  # noqa: E402


def main(src: str, emb_file: str, dst: str, name: str = "scGPT") -> None:
    faiss.omp_set_num_threads(12)
    a = ad.read_h5ad(src, backed="r")
    z = np.load(emb_file)
    emb = pd.DataFrame(z["emb"], index=z["obs_names"]).reindex(a.obs_names).to_numpy(np.float32)
    assert np.isfinite(emb).all(), "embedding file does not cover every cell of the prepped file"
    ref_idx, q_idx, train, codes = setup(a)
    b = Bench(codes[ref_idx], codes[q_idx])
    run_emb(b, name, emb, ref_idx, q_idx, train)
    rows, per_type = pd.DataFrame(b.sc.rows), pd.DataFrame(b.sc.per_type)
    rare = per_type.bin == "rare<0.1%"
    rows["rare_R@10"] = [per_type.loc[rare, f"{r.space}|{r.method}|{r.bytes}|recall"].mean()
                         for r in rows.itertuples()]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(dst, index=False, float_format="%.4f")
    per_type.index = a.obs.cell_type.cat.categories[per_type.index]
    per_type.to_csv(dst.replace(".csv", "_pertype.csv"), index_label="cell_type", float_format="%.4f")
    print(rows[["space", "method", "bytes", "R@10", "rare_R@10", "bACC rare<0.1%", "bACC common>1%",
                "ms/query", "ser_B"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "scGPT")
