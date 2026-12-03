"""Paper tables (LaTeX) straight from the result files, so no table number is retyped by hand (plan 9.4b).
Unit of inference is the donor split (n = 3): per-run bin means over cell types, seeds averaged within a split,
then differences per split; "k/3" counts the splits whose difference has the sign of the mean.
Usage (WSL): ~/ieee-venv/bin/python -I paper_tables.py   -> paper/tables/*.tex
"""
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from analyze_c3 import summarize  # noqa: E402

OUT = Path("paper/tables")
RARE, MID, COMMON = "rare<0.1%", "mid0.1-1%", "common>1%"
BINS = {"common>1%": 0.01, "mid0.1-1%": 0.001, "rare<0.1%": 0.0}  # pilot.BINS: lower bound of reference frequency
ATLASES = {
    "TS": dict(c3="results/c3", rep="results/rep", c2="results/c2", qerr="results/c3_qerr/ts",
               h5=["data/processed/ts10x_hvg2000.h5ad"] + [f"data/processed/ts10x_hvg2000_s{s}.h5ad" for s in (1, 2)]),
    "HLCA": dict(c3="results/c3_hlca", rep="results/rep_hlca", c2="results/c2_hlca", qerr="results/c3_qerr/hlca",
                 h5=[f"data/processed/hlca_hvg2000_s{s}.h5ad" for s in range(3)]),
}
# seed-noise thresholds of the methods section (sec:stats); a difference beyond it with all splits agreeing is
# "consistent" and printed bold, since two-decimal rounding alone cannot show it
TAU = {"TS": 0.022, "HLCA": 0.051}
RUN = re.compile(r"_s(\d)_r(\d)_pertype\.csv$")


def runs(d: str, prefix: str, extras: tuple[str, ...] = ()) -> dict[tuple[int, int], pd.DataFrame]:
    """Per-type tables keyed by (split, seed); add-on files of the same run are joined column-wise."""
    out = {}
    for p in sorted(Path(d).glob(f"{prefix}_s?_r?_pertype.csv")):
        t = pd.read_csv(p, index_col="cell_type")
        for e in extras:
            add = pd.read_csv(p.with_name(p.name.replace(f"{prefix}_", f"{e}_", 1)), index_col="cell_type")
            t = t.join(add.drop(columns=["bin", "n_query"]))
        out[tuple(map(int, RUN.search(p.name).groups()))] = t
    assert len(out) == 6, f"{d}/{prefix}: {len(out)} runs, expected 6"
    return out


def per_split(rs: dict, a: str, b: str | None, bin_: str | None, metric: str = "acc") -> pd.Series:
    """a - b (or a alone) per split; a, b are 'space|method|bytes'; bin_ None = all types."""
    def m(t: pd.DataFrame, key: str) -> float:
        rows = t if bin_ is None else t[t.bin == bin_]
        return rows[f"{key}|{metric}"].mean()
    d = pd.Series({k: m(t, a) - (m(t, b) if b else 0.0) for k, t in rs.items()})
    return d.groupby(level=0).mean()


def num(v: float, sign: bool = True) -> str:
    if abs(v) < 5e-3:  # rounds to zero: no sign
        return "0.00"
    return (f"{v:+.2f}" if sign else f"{v:.2f}").replace("-", "$-$")


def cell(d: pd.Series, tau: float | None = None) -> str:
    if abs(d.mean()) < 5e-4:  # no direction to count
        return "0.00"
    agree = int((np.sign(d) == np.sign(d.mean())).sum())
    m = num(d.mean())
    if tau is not None and agree == len(d) and abs(d.mean()) > tau:
        m = rf"{{\bfseries {m}}}"  # ieeeaccess.cls redefines \textbf, which breaks on the $-$ inside
    return f"{m} ({agree}/{len(d)})"


def ms_fmt(ms: float, ivf: bool = False) -> str:
    """Milliseconds per query with at most two decimals."""
    if np.isnan(ms):
        return "--"
    if ms >= 0.1:
        return f"{ms:.2f}"
    if ivf:  # nprobe <= 16 batches are too short to rank against each other
        return r"$<$0.1"
    return f"{ms:.2f}" if ms >= 0.01 else "$<$0.01"


def write(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / f"{name}.tex")


def ref_bins(h5: str) -> pd.Series:
    obs = ad.read_h5ad(h5, backed="r").obs
    f = obs.cell_type[obs.split == "reference"].value_counts(normalize=True)
    return pd.Series({t: next(b for b, lo in BINS.items() if v > lo) for t, v in f[f > 0].items()})


def tab_data(c3: dict[str, dict]) -> None:
    rows = []
    for atlas, cfg in ATLASES.items():
        stats = []
        for s, h5 in enumerate(cfg["h5"]):
            obs = ad.read_h5ad(h5, backed="r").obs
            pt = c3[atlas][(s, 0)]
            stats.append(dict(cells=len(obs), donors=obs.donor_id.nunique(),
                              q_donors=obs.donor_id[obs.split == "query"].nunique(),
                              ref=int((obs.split == "reference").sum()), q_eval=int(pt.n_query.sum()),
                              **{b: int((pt.bin == b).sum()) for b in BINS}))
        st = pd.DataFrame(stats)

        def rng(c: str) -> str:
            return f"{st[c].min():,}" if st[c].min() == st[c].max() else f"{st[c].min():,}--{st[c].max():,}"
        rows.append(f"{'Tabula Sapiens' if atlas == 'TS' else atlas} & {rng('cells')} & {rng('donors')} & {rng('q_donors')} & {rng('ref')} & "
                    f"{rng('q_eval')} & {rng(RARE)} / {rng(MID)} / {rng(COMMON)} \\\\")
    write("tab_data", [r"\begin{tabular}{lrrrrrc}", r"\toprule",
                       r"Atlas & Cells & Donors & Query donors & Reference cells & Queries scored & "
                       r"Types rare / mid / common \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


LOSS = [("gene", "PQ naive split", b) for b in (10, 20, 40)] + \
       [("PCA80", m, b) for m in ("PQ", "OPQ") for b in (10, 20, 40)]
EXACT = {"gene": "gene|exact|8000", "PCA80": "PCA80|exact|320"}
LABEL = {"PQ naive split": "PQ", "PQ": "PQ", "OPQ": "OPQ"}


def tab_loss(c3: dict[str, dict]) -> None:
    rows = []
    for space in ("gene", "PCA80"):
        ex = [num(per_split(c3[a], EXACT[space], None, b).mean(), sign=False)
              for a in ATLASES for b in (RARE, MID, COMMON)]
        rows.append(f"{'Gene' if space == 'gene' else 'PCA80'} & exact (bACC) & " + " & ".join(ex) + r" \\")
        for sp, m, b in (r for r in LOSS if r[0] == space):
            cells = [cell(per_split(c3[a], f"{sp}|{m}|{b}", EXACT[sp], bn), TAU[a])
                     for a in ATLASES for bn in (RARE, MID, COMMON)]
            rows.append(f" & {LABEL[m]} {b} B & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    write("tab_loss", [r"\begin{tabular}{llcccccc}", r"\toprule",
                       r" & & \multicolumn{3}{c}{Tabula Sapiens} & \multicolumn{3}{c}{HLCA} \\",
                       r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
                       r"Space & Index & rare & mid & common & rare & mid & common \\", r"\midrule",
                       *rows[:-1], r"\bottomrule", r"\end{tabular}"])


MAIN = [("gene", "exact", 8000, "Gene", "Exact"),
        ("gene", "PQ naive split", 10, "", "PQ"), ("gene", "PQ naive split", 20, "", "PQ"),
        ("gene", "PQ naive split", 40, "", "PQ"),
        ("gene", "IVF-PQ np16", 10, "", "IVF-PQ (nprobe 16)"), ("gene", "IVF-PQ np16", 20, "", "IVF-PQ (nprobe 16)"),
        ("gene", "IVF-PQ np16 +refine500", 10, "", "IVF-PQ + refine 500"),
        ("PCA80", "exact", 320, "PCA80", "Exact"),
        ("PCA80", "PQ", 10, "", "PQ"), ("PCA80", "PQ", 20, "", "PQ"), ("PCA80", "PQ", 40, "", "PQ"),
        ("PCA80", "OPQ", 10, "", "OPQ"), ("PCA80", "OPQ", 20, "", "OPQ"), ("PCA80", "OPQ", 40, "", "OPQ"),
        ("PCA80", "RQ Nqint8 (norm-limited)", 10, "", "RQ (int8 norm)$^\\dagger$"),
        ("PCA80", "RQ Ncqint8", 10, "", "RQ (k-means norm)"), ("PCA80", "RQ Nfloat", 10, "", "RQ (float norm)"),
        ("PCA80", "RQ Ncqint8", 20, "", "RQ (k-means norm)"), ("PCA80", "RQ Nfloat", 20, "", "RQ (float norm)"),
        ("PCA80", "IVF-PQ np16", 10, "", "IVF-PQ (nprobe 16)"), ("PCA80", "IVF-PQ np16", 20, "", "IVF-PQ (nprobe 16)"),
        ("PCA80", "IVF-PQ np16 +refine500", 10, "", "IVF-PQ + refine 500"),
        ("PCA80", "HNSW32 ef64", 320, "", "HNSW (ef 64)"), ("PCA80", "HNSW32 ef256", 320, "", "HNSW (ef 256)"),
        ("CF-PCA50", "exact", 200, "Prior-work-like", "Exact, CF-PCA50"),
        ("CF-PCA50", "CellFishing-like", 64, "", "CellFishing-like"),
        ("scmap500", "exact cosine", 2000, "", "Exact cosine, scmap500"),
        ("scmap500", "scmap-cell-like", 63, "", "scmap-cell-like"),
        ("scGPT", "exact", 2048, "scGPT (zero-shot)", "Exact"), ("scGPT", "OPQ", 16, "", "OPQ"),
        ("SCimilarity", "exact", 512, r"SCimilarity$^\ddagger$", "Exact"), ("SCimilarity", "OPQ", 16, "", "OPQ"),
        ("bundled", "exact", 0, "Bundled embedding$^\\S$", "Exact"), ("bundled", "OPQ", 16, "", "OPQ")]
BUNDLED = {"TS": ("scVI", 200), "HLCA": ("scANVI", 120)}  # per-atlas embedding and its exact size (bytes)
FS, IFS, IFSR = "PQ 4-bit FastScan", "IVF-PQ 4-bit FastScan np16", "IVF-PQ 4-bit FastScan resid np16"
# newer quantizers (c3_extra.py library defaults; c3_fix.py fair settings; c3_scann.py), plan 10.1
NEWER = [("gene", FS, 10, "Gene", "PQ 4-bit FastScan"), ("gene", FS, 20, "", "PQ 4-bit FastScan"),
         ("gene", IFS, 10, "", "IVF-PQ 4-bit FastScan, no residual$^a$"),
         ("gene", IFSR, 10, "", "IVF-PQ 4-bit FastScan"), ("gene", IFSR, 20, "", "IVF-PQ 4-bit FastScan"),
         ("gene", "ScaNN AH", 10, "", "ScaNN AH"), ("gene", "ScaNN AH", 20, "", "ScaNN AH"),
         ("gene", "ScaNN tree+AH l16", 10, "", "ScaNN tree + AH$^b$"), ("gene", "ScaNN tree+AH l16", 20, "", "ScaNN tree + AH$^b$"),
         ("gene", "RaBitQ", 250, "", "RaBitQ, 4-bit query$^c$"), ("gene", "RaBitQ qb0", 250, "", "RaBitQ"),
         ("gene", "IVF-RaBitQ np16", 250, "", "IVF-RaBitQ, 4-bit query$^c$"),
         ("gene", "IVF-RaBitQ np16 qb0", 250, "", "IVF-RaBitQ (nprobe 16)"),
         ("PCA80", FS, 10, "PCA80", "PQ 4-bit FastScan$^d$"), ("PCA80", FS, 20, "", "PQ 4-bit FastScan$^d$"),
         ("PCA80", "RR + " + FS, 10, "", "Rotation + PQ 4-bit FastScan"),
         ("PCA80", "RR + " + FS, 20, "", "Rotation + PQ 4-bit FastScan"),
         ("PCA80", "RR + " + IFSR, 10, "", "Rotation + IVF-PQ 4-bit FastScan"),
         ("PCA80", "RR + " + IFSR, 20, "", "Rotation + IVF-PQ 4-bit FastScan"),
         ("PCA80", "ScaNN AH", 10, "", "ScaNN AH$^d$"),
         ("PCA80", "RR + ScaNN AH", 10, "", "Rotation + ScaNN AH$^d$"),
         ("PCA80", "ScaNN AH 8-bit", 10, "", "ScaNN AH, 8-bit codes$^d$"),
         ("PCA80", "ScaNN AH float-LUT", 10, "", "ScaNN AH, float tables$^e$"),
         ("PCA80", "ScaNN AH 8-bit float-LUT", 10, "", "ScaNN AH, 8-bit codes, float tables$^e$"),
         ("PCA80", "RaBitQ qb0", 10, "", "RaBitQ"), ("PCA80", "IVF-RaBitQ np16 qb0", 10, "", "IVF-RaBitQ (nprobe 16)"),
         ("PCA80", "SQ4", 40, "", "SQ 4-bit"), ("PCA80", "SQ8", 80, "", "SQ 8-bit"), ("PCA80", "SQfp16", 160, "", "SQ fp16"),
         ("PCA80", "HNSW32-SQ8 ef256", 80, "", "HNSW over SQ8 (ef 256)"),
         # further baselines (c3_review.py, plan 10.4; c3_rev2.py)
         ("PCA80", "PQ 4-bit float-LUT", 10, "", "PQ 4-bit, float tables$^f$"),
         ("PCA80", "PQ 4-bit float-LUT", 20, "", "PQ 4-bit, float tables$^f$"),
         ("PCA80", "IVF-PQ 4-bit float-LUT np16", 10, "", "IVF-PQ 4-bit, float tables$^f$"),
         ("PCA80", "IVF-PQ 4-bit float-LUT np16", 20, "", "IVF-PQ 4-bit, float tables$^f$"),
         ("PCA80", "LVQ-like 4", 44, "", "LVQ-like 4-bit$^f$"), ("PCA80", "LVQ-like 8", 84, "", "LVQ-like 8-bit$^f$"),
         ("PCA80", "LVQ-like 4x4", 84, "", "LVQ-like 4$\\times$4-bit$^f$"),
         ("gene", "RR + PQ", 10, "Gene", "Rotation + PQ$^f$"), ("gene", "RR + PQ", 20, "", "Rotation + PQ$^f$"),
         ("gene", "RR + PQ", 40, "", "Rotation + PQ$^f$"),
         ("gene", "perm + PQ", 10, "", "Permutation + PQ$^f$"), ("gene", "perm + PQ", 20, "", "Permutation + PQ$^f$"),
         ("gene", "perm + PQ", 40, "", "Permutation + PQ$^f$")]


def tab_main(spec: list[tuple] = MAIN, name: str = "tab_main") -> None:
    dfs = {a: summarize(Path(cfg["c3"]))[1] for a, cfg in ATLASES.items()}
    rows = []
    for space, method, nb, sp_label, m_label in spec:
        if sp_label and rows:
            rows.append(r"\midrule")
        cells, codes = [], []
        for a, df in dfs.items():
            sp, b_ = (BUNDLED[a][0], BUNDLED[a][1] if method == "exact" else nb) if space == "bundled" else (space, nb)
            g = df[(df.space == sp) & (df.method == method) & (df.bytes == b_)]
            assert len(g) == 6, (a, sp, method, b_, len(g))
            codes.append(f"{g.code_B.median():g}")
            ram = f"{g.ser_B.median():.1f}" + (f"\\,+\\,{g.disk_B.median():.0f}d" if g.disk_B.median() > 0 else "")
            ms_s = "--" if "LVQ" in method else ms_fmt(g["ms/query"].median(), any(k in method for k in ("IVF", "HNSW", "tree")))
            cells += [ram, ms_s, f"{g['R@10'].mean():.2f}", f"{g['bACC rare<0.1%'].mean():.2f}",
                      f"{g['bACC common>1%'].mean():.2f}"]
        code = codes[0] if codes[0] == codes[1] else "/".join(codes)
        rows.append(f"{sp_label} & {m_label} & {code} & " + " & ".join(cells) + r" \\")
    head = r"RAM B & ms/q & R@10 & rare & common"
    write(name, [r"\begin{tabular}{llr|rrrrr|rrrrr}", r"\toprule",
                       r" & & & \multicolumn{5}{c|}{Tabula Sapiens} & \multicolumn{5}{c}{HLCA} \\",
                       rf"Space & Index & code B & {head} & {head} \\", r"\midrule", *rows, r"\bottomrule",
                       r"\end{tabular}"])


PAIRS = [("gene|IVF-PQ np16|10", "gene|PQ naive split|10"), ("gene|IVF-PQ np16|10", "gene|PQ naive split|20"),
         ("gene|IVF-PQ np16|20", "gene|PQ naive split|20"), ("gene|IVF-PQ np16|20", "gene|exact|8000"),
         ("PCA80|IVF-PQ np16|10", "PCA80|PQ|10"), ("PCA80|IVF-PQ np16|10", "PCA80|PQ|20"),
         ("PCA80|OPQ|10", "PCA80|PQ|10"),
         ("PCA80|RQ Ncqint8|10", "PCA80|PQ|10"), ("PCA80|RQ Nfloat|10", "PCA80|PQ|10"),
         ("PCA80|RQ Ncqint8|20", "PCA80|PQ|20"), ("PCA80|RQ Nfloat|20", "PCA80|PQ|20"),
         ("PCA80|IVF-PQ np16 +refine500|10", "PCA80|exact|320"), ("gene|IVF-PQ np16 +refine500|10", "gene|exact|8000"),
         ("CF-PCA50|CellFishing-like|64", "PCA80|PQ|10"), ("scmap500|scmap-cell-like|63", "PCA80|PQ|10"),
         ("scGPT|exact|2048", "PCA80|exact|320"), ("scGPT|OPQ|16", "PCA80|PQ|20"),
         # newer quantizers at fair settings (plan 10.1), each against the closest-sized classic index of its space
         ("gene|PQ 4-bit FastScan|10", "gene|PQ naive split|10"),
         ("gene|IVF-PQ 4-bit FastScan resid np16|10", "gene|IVF-PQ np16|10"),
         ("gene|ScaNN AH|10", "gene|PQ naive split|10"),
         ("gene|IVF-RaBitQ np16 qb0|250", "gene|IVF-PQ np16|20"),
         ("PCA80|RR + PQ 4-bit FastScan|10", "PCA80|PQ|10"),
         ("PCA80|RR + ScaNN AH|10", "PCA80|PQ|10"),
         ("PCA80|ScaNN AH 8-bit|10", "PCA80|PQ|10"),
         ("PCA80|ScaNN AH float-LUT|10", "PCA80|PQ|10"), ("PCA80|ScaNN AH 8-bit float-LUT|10", "PCA80|PQ|10"),
         ("PCA80|IVF-RaBitQ np16 qb0|10", "PCA80|IVF-PQ np16|20"), ("PCA80|SQ8|80", "PCA80|exact|320"),
         ("PCA80|HNSW32-SQ8 ef256|80", "PCA80|HNSW32 ef256|320"),
         # added after peer review (plan 10.4)
         ("gene|RR + PQ|10", "gene|PQ naive split|10"), ("gene|IVF-PQ np16|10", "gene|RR + PQ|10"),
         ("gene|IVF-PQ np16|20", "gene|RR + PQ|20"),
         ("PCA80|PQ 4-bit float-LUT|10", "PCA80|PQ|10"),
         ("PCA80|IVF-PQ 4-bit float-LUT np16|10", "PCA80|IVF-PQ np16|10"),
         ("PCA80|LVQ-like 4|44", "PCA80|SQ4|40"), ("PCA80|LVQ-like 8|84", "PCA80|SQ8|80"),
         ("gene|perm + PQ|10", "gene|PQ naive split|10"), ("gene|IVF-PQ np16|10", "gene|perm + PQ|10"),
         ("gene|IVF-PQ np16|20", "gene|perm + PQ|20"),
         ("gene|PQ 4-bit FastScan cp4096|10", "gene|PQ 4-bit FastScan|10"),
         ("gene|PQ 4-bit FastScan cp4096|10", "gene|PQ naive split|10"),
         ("PCA80|PQ 4-bit float-LUT cp4096|10", "PCA80|PQ|10"),
         ("PCA80|OPQ|10", "gene|PQ naive split|10")]
SHORT = {"PQ naive split": "PQ", "IVF-PQ np16": "IVF-PQ", "IVF-PQ np16 +refine500": "IVF-PQ + refine 500",
         "RQ Ncqint8": "RQ (k-means norm)", "RQ Nfloat": "RQ (float norm)", "CellFishing-like": "CellFishing-like",
         "scmap-cell-like": "scmap-cell-like", "exact": "exact", "PQ": "PQ", "OPQ": "OPQ",
         "PQ 4-bit FastScan": "PQ-4bit", "IVF-PQ 4-bit FastScan np16": "IVF-PQ-4bit", "RaBitQ": "RaBitQ",
         "IVF-RaBitQ np16": "IVF-RaBitQ", "SQ8": "SQ8",
         "IVF-PQ 4-bit FastScan resid np16": "IVF-PQ-4bit", "ScaNN AH": "ScaNN AH", "IVF-RaBitQ np16 qb0": "IVF-RaBitQ",
         "RR + PQ 4-bit FastScan": "rot.+PQ-4bit", "RR + ScaNN AH": "rot.+ScaNN AH", "ScaNN AH 8-bit": "ScaNN AH-8bit", "ScaNN AH float-LUT": "ScaNN AH float-LUT", "ScaNN AH 8-bit float-LUT": "ScaNN AH-8bit float-LUT", "HNSW32-SQ8 ef256": "HNSW-SQ8", "HNSW32 ef256": "HNSW", "RR + PQ": "rot.+PQ", "PQ 4-bit float-LUT": "PQ-4bit float-LUT",
         "IVF-PQ 4-bit float-LUT np16": "IVF-PQ-4bit float-LUT", "LVQ-like 4": "LVQ-like-4", "LVQ-like 8": "LVQ-like-8",
         "SQ4": "SQ4", "perm + PQ": "perm.+PQ", "PQ 4-bit FastScan cp4096": "PQ-4bit (65k)",
         "PQ 4-bit float-LUT cp4096": "PQ-4bit float-LUT (65k)"}


def short(key: str) -> str:
    sp, m, b = key.split("|")
    if "RaBitQ" in m:  # key holds the bit-code bytes; tab_newer prints code plus correction factors
        b = {"250": "258", "10": "18"}[b]
    return f"{sp} {SHORT[m]} {b}"


# key contrasts for the forest plot in fig_paper.R: (group, label, a, b); per-split values use per_split as the tables do
FOREST = [("Compression loss", "Gene PQ 10 B vs. exact", "gene|PQ naive split|10", "gene|exact|8000"),
          ("Compression loss", "Gene PQ 20 B vs. exact", "gene|PQ naive split|20", "gene|exact|8000"),
          ("Compression loss", "PCA80 PQ 10 B vs. exact", "PCA80|PQ|10", "PCA80|exact|320"),
          ("Residual coding", "Gene IVF-PQ 10 B vs. PQ 10 B", "gene|IVF-PQ np16|10", "gene|PQ naive split|10"),
          ("Residual coding", "Gene IVF-PQ 20 B vs. PQ 20 B", "gene|IVF-PQ np16|20", "gene|PQ naive split|20"),
          ("Residual coding", "Gene IVF-PQ 20 B vs. exact", "gene|IVF-PQ np16|20", "gene|exact|8000"),
          ("Other quantizers", "PCA80 RQ (float norm) 10 B vs. PQ", "PCA80|RQ Nfloat|10", "PCA80|PQ|10"),
          ("Other quantizers", "Gene 4-bit FastScan 10 B vs. PQ", "gene|PQ 4-bit FastScan|10", "gene|PQ naive split|10"),
          ("Other quantizers", "PCA80 ScaNN 8-bit, float LUT vs. PQ", "PCA80|ScaNN AH 8-bit float-LUT|10",
           "PCA80|PQ|10"),
          ("Feature space", "scGPT exact vs. PCA80 exact", "scGPT|exact|2048", "PCA80|exact|320")]


def fig_forest_data(c3: dict[str, dict]) -> None:
    rows = [dict(group=g, label=lab, atlas=atlas, split=s, delta=v, tau=TAU[atlas])
            for g, lab, a, b in FOREST for atlas in ATLASES
            for s, v in per_split(c3[atlas], a, b, RARE).items()]
    pd.DataFrame(rows).to_csv("figures/fig_forest_data.csv", index=False, float_format="%.5f")
    print("wrote figures/fig_forest_data.csv")


def scmap_fix(rs: dict) -> dict:
    """scmap's k = floor(sqrt(N)) differs by split; give its columns one name."""
    return {k: t.rename(columns=lambda c: re.sub(r"scmap-cell-like k\d+", "scmap-cell-like", c)) for k, t in rs.items()}


def tab_paired(c3: dict[str, dict]) -> None:
    """Rare-type paired differences in two side-by-side blocks; R@10 differences equal those of the Table 3/6 means."""
    rows = [f"{short(a)} $-$ {short(b)} & " + " & ".join(cell(per_split(c3[atlas], a, b, RARE), TAU[atlas])
                                                         for atlas in ATLASES) for a, b in PAIRS]
    half = (len(rows) + 1) // 2
    right = rows[half:] + [" & & "] * (2 * half - len(rows))
    body = [f"{l} & {r} \\\\" for l, r in zip(rows[:half], right)]
    head = r"Contrast (a $-$ b) & Tabula S. & HLCA"
    write("tab_paired", [r"\begin{tabular}{lcc@{\hspace{1.2em}}lcc}", r"\toprule", f"{head} & {head} \\\\",
                         r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])


QERR = [("gene", "PQ naive split", 10, "PQ 10 B"), ("gene", "PQ naive split", 20, "PQ 20 B"),
        ("gene", "IVF centroid only", 10, "IVF list id only"), ("gene", "IVF-PQ", 10, "IVF-PQ 10 B"),
        ("gene", "IVF-PQ", 20, "IVF-PQ 20 B"),
        ("PCA80", "PQ", 10, "PQ 10 B"), ("PCA80", "PQ", 20, "PQ 20 B"),
        ("PCA80", "IVF centroid only", 10, "IVF list id only"), ("PCA80", "IVF-PQ", 10, "IVF-PQ 10 B"),
        ("PCA80", "IVF-PQ", 20, "IVF-PQ 20 B")]


def tab_qerr() -> None:
    ratio = {}
    for atlas, cfg in ATLASES.items():
        per = []
        for s, h5 in enumerate(cfg["h5"]):
            q = pd.read_csv(f"{cfg['qerr']}_s{s}_r0_qerr.csv", index_col="cell_type")
            q = q.assign(bin=ref_bins(h5).reindex(q.index).to_numpy(), ratio=q.qerr / q.d10_query)
            per.append(q.groupby(["space", "method", "bytes", "bin"]).ratio.mean())
        ratio[atlas] = pd.concat(per, axis=1)  # one column per split (seed 0)
    rows, last = [], None
    for space, method, nb, label in QERR:
        if last and space != last:
            rows.append(r"\midrule")
        head = "" if space == last else ("Gene" if space == "gene" else "PCA80")
        cells = [num(ratio[a].loc[(space, method, nb, b)].mean(), sign=False) for a in ATLASES for b in (RARE, COMMON)]
        rows.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
        last = space
    write("tab_qerr", [r"\begin{tabular}{llcccc}", r"\toprule",
                       r" & & \multicolumn{2}{c}{Tabula Sapiens} & \multicolumn{2}{c}{HLCA} \\",
                       r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
                       r"Space & Reconstruction & rare & common & rare & common \\", r"\midrule", *rows,
                       r"\bottomrule", r"\end{tabular}"])


NEG = [("Zero code", "rep", "gene|PQ naive+zero|{b}", "gene|PQ naive split|{b}", (10, 20, 40)),
       ("Adaptive zero code", "rep", "gene|PQ adaptive-zero|{b}", "gene|PQ naive split|{b}", (10, 20, 40)),
       ("Co-expression modules", "rep", "gene|PQ modules|{b}", "gene|PQ naive split|{b}", (10, 20, 40)),
       ("Density-flattened codebook, gene PQ", "c2", "gene|PQ naive split balanced|{b}", "gene|PQ naive split|{b}",
        (10, 20)),
       ("Density-flattened codebook, PCA80 OPQ", "c2", "PCA80|OPQ balanced|{b}", "PCA80|OPQ|{b}", (10, 20)),
       ("Exact-distance re-ranking of top 500$^\\ddagger$, gene PQ", "c2", "gene|PQ naive split +rerank500 (oracle)|{b}",
        "gene|PQ naive split|{b}", (10, 20))]


def tab_neg() -> None:
    src = {(a, k): runs(cfg[k], "pilot" if k == "rep" else "c2") for a, cfg in ATLASES.items() for k in ("rep", "c2")}
    rows = []
    for label, k, a_t, b_t, budgets in NEG:
        for i, b in enumerate(budgets):
            cells = [cell(per_split(src[(atlas, k)], a_t.format(b=b), b_t.format(b=b), bn),
                          TAU[atlas] if bn == RARE else None)
                     for atlas in ATLASES for bn in (RARE, COMMON)]
            if i == 0:  # variant name as its own row keeps the table one column wide
                rows.append(r"\multicolumn{5}{l}{\emph{" + label + r"}} \\")
            rows.append(f"{b} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    write("tab_neg", [r"\begin{tabular}{rcccc}", r"\toprule",
                      r" & \multicolumn{2}{c}{Tabula Sapiens} & \multicolumn{2}{c}{HLCA} \\",
                      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                      r"B & rare & common & rare & common \\", r"\midrule",
                      *rows[:-1], r"\bottomrule", r"\end{tabular}"])


def tab_scale() -> None:
    """Census scale experiment (census/scale.py): one row per base size and index."""
    df = pd.read_csv("census/scale_results.csv")
    label = lambda m: re.sub(r"IVF(\d+)-PQ(\d+) np(\d+)", "IVF-PQ",  # noqa: E731 (lists, nprobe in the caption)
                             re.sub(r"^PQ(\d+)$", "PQ", m.replace("HNSW32 ef", "HNSW (ef ").replace("exact", "Exact")))
    rows, last = [], None
    for r in df.itertuples():
        if last is not None and r.N != last:
            rows.append(r"\midrule")
        m = label(r.method) + (")" if r.method.startswith("HNSW") else "")
        n = f"{r.N / 1e6:.1f}M" if r.N != last else ""
        build = "--" if r.method == "exact" else f"{r.build_s:,.0f}"
        rows.append(f"{n} & {m} & {r.code_B:g} & {r.ser_B:.1f} & {r.ser_B * r.N / 1e9:.2f} & {build} & "
                    f"{ms_fmt(r.ms_query, r.method.startswith(('IVF', 'HNSW')))} & {r.R10:.2f} \\\\")
        last = r.N
    write("tab_scale", [r"\begin{tabular}{llrrrrrr}", r"\toprule",
                        r"Cells & Index & code B & B/cell & GB & build s & ms/q & R@10 \\", r"\midrule", *rows,
                        r"\bottomrule", r"\end{tabular}"])


K_CONTRASTS = [("gene exact (level)", ("gene", "exact", 8000), None),
               ("gene PQ 10 $-$ exact", ("gene", "PQ naive split", 10), ("gene", "exact", 8000)),
               ("gene IVF-PQ 10 $-$ PQ 10", ("gene", "IVF-PQ np16", 10), ("gene", "PQ naive split", 10)),
               ("PCA80 PQ 10 $-$ exact", ("PCA80", "PQ", 10), ("PCA80", "exact", 320))]
CUTS = (0.0005, 0.001, 0.002)  # alternative upper bounds of the rare bin (main text: 0.1%)


def ivf(n: int) -> str:
    return "IVF-PQ np16" if n == 1024 else f"IVF{n}-PQ np{n // 64}"


def tab_sens(c3: dict[str, dict]) -> None:
    """(a) vote size k, (b) number of IVF lists, (c) rare-bin cut-off; rare-type bACC differences per split."""
    ks = {a: runs(cfg["c3"], "ksens") for a, cfg in ATLASES.items()}
    rows = [r"\multicolumn{4}{l}{\emph{(a) neighbors $k$ in the vote}} \\"]
    for label, (sa, ma, ba), b in K_CONTRASTS:
        for k in (5, 10, 20, 50):
            suffix = "" if k == 10 else f" k{k}"
            cells = []
            for atlas in ATLASES:
                rs = c3[atlas] if k == 10 else ks[atlas]
                d = per_split(rs, f"{sa}|{ma}{suffix}|{ba}", f"{b[0]}|{b[1]}{suffix}|{b[2]}" if b else None, RARE)
                cells.append(num(d.mean(), sign=False) if b is None else cell(d, TAU[atlas]))
            rows.append(f"{label if k == 5 else ''} & {k} & " + " & ".join(cells) + r" \\")
    rows += [r"\midrule", r"\multicolumn{4}{l}{\emph{(b) IVF lists $n_\mathrm{list}$ (nprobe $= n_\mathrm{list}/64$)}} \\"]
    for space, nb, base in (("gene", 10, "PQ naive split"), ("gene", 20, "PQ naive split"), ("PCA80", 10, "PQ")):
        for n in (256, 1024, 4096):
            cells = [cell(per_split(c3[a], f"{space}|{ivf(n)}|{nb}", f"{space}|{base}|{nb}", RARE), TAU[a]) for a in ATLASES]
            rows.append(f"{space + f' IVF-PQ {nb} $-$ PQ {nb}' if n == 256 else ''} & {n:,} & " + " & ".join(cells)
                        + r" \\")
    rows += [r"\midrule", r"\multicolumn{4}{l}{\emph{(c) upper bound of the rare bin}} \\"]
    freq = {a: [ad.read_h5ad(h5, backed="r").obs.pipe(lambda o: o.cell_type[o.split == "reference"])
                .value_counts(normalize=True) for h5 in cfg["h5"]] for a, cfg in ATLASES.items()}
    for label, a_key, b_key in (("gene PQ 10 $-$ exact", "gene|PQ naive split|10", "gene|exact|8000"),
                                ("gene IVF-PQ 10 $-$ PQ 10", "gene|IVF-PQ np16|10", "gene|PQ naive split|10")):
        for cut in CUTS:
            cells = []
            for atlas in ATLASES:
                d = pd.Series({k: (lambda r: r[f"{a_key}|acc"].mean() - r[f"{b_key}|acc"].mean())(
                    t[t.index.isin(freq[atlas][k[0]][lambda f: (f > 0) & (f <= cut)].index)])
                    for k, t in c3[atlas].items()}).groupby(level=0).mean()
                cells.append(cell(d, TAU[atlas]))
            rows.append(f"{label if cut == CUTS[0] else ''} & {100 * cut:g}\\% & " + " & ".join(cells) + r" \\")
    write("tab_sens", [r"\begin{tabular}{llcc}", r"\toprule",
                       r"Contrast (rare-type bACC) & Setting & Tabula Sapiens & HLCA \\", r"\midrule", *rows,
                       r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    c3 = {a: scmap_fix(runs(cfg["c3"], "c3", ("rq", "scgpt", "extra", "fix", "scann", "resid", "scim", "rrscann", "lut256", "floatlut", "floatlut8", "review", "rev2"))) for a, cfg in ATLASES.items()}
    t = c3["TS"][(0, 0)]  # self-check: type-balanced R@10 from per-type recall equals the run's R@10 column
    row = pd.read_csv("results/c3/c3_s0_r0.csv").query("space == 'PCA80' and method == 'PQ' and bytes == 10")
    assert abs(t["PCA80|PQ|10|recall"].mean() - row["R@10"].item()) < 1e-3, "R@10 is not the per-type mean"
    tab_data(c3)
    tab_loss(c3)
    tab_main()
    tab_main(NEWER, "tab_newer")
    tab_paired(c3)
    fig_forest_data(c3)
    tab_qerr()
    tab_neg()
    tab_sens(c3)
    tab_scale()


if __name__ == "__main__":
    main()
