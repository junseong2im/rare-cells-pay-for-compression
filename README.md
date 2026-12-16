# Rare Cell Types Pay for Compression: A Donor-Split Benchmark of Compressed Vector Indexes for Single-Cell Atlas Search

Code, per-cell-type benchmark results, and table/figure generation scripts accompanying the manuscript *"Rare Cell Types Pay for Compression: A Donor-Split Benchmark of Compressed Vector Indexes for Single-Cell Atlas Search"*.

## What Is Included

To support immediate verification without downloading ~85 GB of raw single-cell atlases and Census embeddings, this repository includes:

- **All benchmark and diagnostic scripts** (`prep_data.py`, `pilot.py`, `c2*.py`, `c3*.py`, `rev2_diag.py`, `scann_lut_diag.py`, `scgpt_embed.py`, `scim_embed.py`, `census/fetch_emb.py`, `census/scale.py`, and batch runners `rep_*.sh`).
- **Complete per-cell-type and run-level results** under `results/` (all 12 runs: 2 atlases × 3 donor splits × 2 seeds, including rows summarized in the paper and additional rows noted as available in the repository, such as PCA80 ScaNN tree and 20-byte PCA80 ScaNN runs, plus 65k-retrained 4-bit baselines) and `census/scale_results.csv` (1M, 10M, and 96.6M Census scVI cells).
- **Table and figure reproduction scripts & outputs**:
  - `paper_tables.py` → `paper/tables/tab_*.tex` (Tables 1–9)
  - `fig_c3.py` + `fig_paper.R` → `figures/figR_{example,forest,pareto}.pdf` (Figs. 1–3)
  - `fig_scale_lut.py` → `figures/figR_scale_lut.pdf` (Fig. 4)

## Repository Structure

```text
.
├── prep_data.py              # Donor-held-out splits (3 splits/atlas) and 2,000-HVG selection
├── pilot.py                  # Initial baseline runs and self-check references
├── c2.py, c2_vr.py,          # Rare-aware quantization variants (negative results) & displacement diagnostics
│   c2_displace.py
├── c3.py                     # Main benchmark grid (Exact, PQ, OPQ, RQ, IVF-PQ, HNSW, CellFishing/scmap-like)
├── c3_rq.py, c3_rq_diag.py   # Residual quantization norm variants (int8, k-means, float)
├── c3_scgpt.py,              # Zero-shot scGPT and SCimilarity v1.1 embedding benchmarks
│   scgpt_embed.py, scim_embed.py
├── c3_extra.py, c3_fix.py,   # Newer quantizers (RaBitQ, 4-bit FastScan, ScaNN, SQ, LVQ-like,
│   c3_scann.py, c3_review.py,# float LUTs, 65k retraining, random rotation/permutation)
│   c3_rev2.py, rev2_diag.py
├── scann_lut_diag.py         # Why 4-bit ScaNN AH / FastScan collapse on PCA80 (output: results/diag/)
├── c3_qerr.py                # All-list IVF diagnostic & reconstruction-error ratios (Table 5)
├── census/
│   ├── fetch_emb.py          # Stream 96.6M Census 2025-11-08 scVI embeddings
│   ├── scale.py              # 1M / 10M / 96.6M scaling benchmark (Table 7, Fig. 4b)
│   └── scale_results.csv     # Saved scale benchmark results
├── analyze_c3.py             # Paired split-level aggregation and noise-threshold analysis
├── tau.py                    # Recomputes the noise thresholds tau from results/ (output: results/diag/)
├── paper_tables.py           # Generates paper/tables/tab_*.tex from results/ (+ data/processed/*.h5ad, see below)
├── fig_c3.py                 # Exports plotting CSVs (figures/fig_*_data.csv)
├── fig_paper.R               # Generates Figs. 1–3 (ggplot2)
├── fig_scale_lut.py          # Generates Fig. 4 (matplotlib)
├── rep_*.sh                  # End-to-end batch scripts (override PYTHON / SCGPT_PYTHON as needed)
├── results/                  # Per-cell-type and summary CSVs for all runs
├── figures/                  # Plotting CSVs and vector PDFs for Figs. 1–4
├── paper/tables/             # Generated LaTeX tables (Tables 1–9)
├── requirements.txt          # Core Python packages
└── requirements.lock.txt     # Exact pinned environment (Python 3.12, FAISS 1.16.0)
```

## Quick Verification from Saved Results

1. **Install core Python dependencies** (see `requirements.lock.txt` for exact versions):
   ```bash
   pip install -r requirements.txt matplotlib
   ```
2. **Re-generate Fig. 4 directly from saved results**:
   ```bash
   python fig_scale_lut.py
   ```
3. **Re-generate Figs. 1–3 from `figures/fig_*_data.csv`** (requires R with `ggplot2`, `ggrepel`, `scales`):
   ```bash
   Rscript fig_paper.R
   ```
4. **Regenerating the LaTeX tables** (`python paper_tables.py`) also needs the preprocessed atlases in `data/processed/` (from `prep_data.py`, see below): Tables 1–2 and the rare-bin cutoff sensitivity read cell-type frequencies from them. The committed `paper/tables/*.tex` are the outputs used in the manuscript.
5. **Recompute the noise thresholds** (results only, no atlas needed): `python tau.py` prints tau = 0.022 (Tabula Sapiens) and 0.051 (HLCA) and checks them against `paper_tables.TAU`.
6. **Inspect full per-cell-type results and summary statistics**:
   - Main grid & newer quantizers: `results/c3/` (Tabula Sapiens) and `results/c3_hlca/` (HLCA core)
   - Reconstruction-error diagnostics: `results/c3_qerr/`
   - Rare-aware negative-result variants: `results/c2/`, `results/c2_hlca/`, `results/c2_vr/`
   - 96.6M Census scale results: `census/scale_results.csv`
   - Collapse diagnostic and noise thresholds: `results/diag/` (outputs of `scann_lut_diag.py` and `tau.py`)

## Full End-to-End Reproduction

### Public Datasets & Models
Both single-cell atlases are publicly available on [CZ CELLxGENE Discover](https://cellxgene.cziscience.com) (schema 7.1.0, downloaded 28 November 2026):
- **Tabula Sapiens ("All Cells")**: dataset version `1c88f927-bcbb-4bb1-9881-281842945a2d`, collection `e5f58829-1a66-40b5-a624-9046778e74f5` (filtered to 10x Genomics 3' v3 and 5' v2 chemistries; 1,093,048 cells).
- **HLCA core**: dataset version `688185ad-11c2-4172-a53a-f4f1f4076860`, collection `6f6d381a-7701-4781-935c-db10d30de293` (584,944 cells).
- **CELLxGENE Census scale experiment**: release `2025-11-08`, 50-dimensional human scVI embedding `CxG-czi-15` (96,591,226 primary cells).
- **Optional embeddings**: scGPT whole-human checkpoint (set `SCGPT_MODEL_DIR`) and [SCimilarity v1.1](https://zenodo.org/records/10685499).

### Execution Order
1. Prepare the 3 donor-held-out splits and 2,000 HVGs per atlas with `prep_data.py` (see `check_prep.py` to verify zero donor leakage).
2. Run the pilot references (`rep_batch.sh`) and main grid (`rep_c3.sh`), followed by RQ norm variants (`rep_c3_rq.sh`), embeddings (`rep_c3_scgpt.sh`, `rep_c3_scim.sh`), newer quantizers (`rep_c3_extra.sh`, `rep_c3_scann.sh`, `rep_c3_fix.sh`, `rep_c3_floatlut.sh`, `rep_c3_floatlut8.sh`, `rep_c3_lut256.sh`, `rep_c3_resid.sh`, `rep_c3_rrscann.sh`, `rep_review.sh`, `rep_rev2.sh`), diagnostics (`rep_c3_qerr.sh`), and rare-aware variants (`rep_c2.sh`).
3. Run the Census scale benchmark with `census/fetch_emb.py` and `census/scale.py`.
4. Regenerate all tables and figures with `paper_tables.py`, `fig_c3.py`, `fig_paper.R`, and `fig_scale_lut.py`.

## License

Code and benchmark results in this repository are released under the **MIT License** (see [LICENSE](LICENSE)). External datasets and pretrained models (Tabula Sapiens, HLCA, CELLxGENE Census, scGPT, SCimilarity) remain subject to their respective original licenses.
