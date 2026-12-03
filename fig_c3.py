"""C3 figures (plan 9.4b): rare-type bACC against index memory (RAM, information-equivalent) and search time,
one panel per atlas, mean over the 6 runs of each configuration (claims rest on the paired per-split table).
Left to the tables: bundled label-trained embeddings (scVI, scANVI), refine rows (they need a raw store on disk),
the norm-limited RQ row, nprobe other than 16, HNSW ef other than 256, and the baselines' self-space exact rows.
Writes figures/fig_c3_pareto.{pdf,png}, figures/fig_c3_speed.{pdf,png}, figures/fig_c3_data.csv (plotted values).
Usage (WSL): ~/ieee-venv/bin/python -I fig_c3.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from analyze_c3 import ACC, KEY, frontier, summarize  # noqa: E402

OUT = Path("figures")
RUNS = 6
TS, HLCA, SPEED = "Tabula Sapiens (10x)", "HLCA core", "ms/query"
ATLASES = (("results/c3", TS), ("results/c3_hlca", HLCA))
# dataviz reference palette, light mode, slots 1-3: validated all-pairs (CVD dE 9.2, normal-vision 24.0);
# aqua is < 3:1 on the surface, so every aqua point carries a direct label (relief rule)
GROUP_COLOR = {"gene": "#2a78d6", "PCA80": "#eb6834", "baseline": "#1baf7a"}
GROUP_NAME = {"gene": "Gene space (2,000 HVGs)", "PCA80": "PCA80", "baseline": "Prior-work-like and scGPT"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
# (space, method) -> (colour group, marker, legend name); the budgets of one family are joined by a line
SERIES = {
    ("gene", "exact"): ("gene", "o", "Exact"),
    ("gene", "PQ naive split"): ("gene", "s", "PQ"),
    ("gene", "IVF-PQ np16"): ("gene", "^", "IVF-PQ (nprobe 16)"),
    ("PCA80", "exact"): ("PCA80", "o", "Exact"),
    ("PCA80", "PQ"): ("PCA80", "s", "PQ"),
    ("PCA80", "OPQ"): ("PCA80", "D", "OPQ"),
    ("PCA80", "RQ Ncqint8"): ("PCA80", "v", "RQ (k-means norm)"),
    ("PCA80", "RQ Nfloat"): ("PCA80", "p", "RQ (float norm)"),
    ("PCA80", "IVF-PQ np16"): ("PCA80", "^", "IVF-PQ (nprobe 16)"),
    ("PCA80", "HNSW32 ef256"): ("PCA80", "h", "HNSW (ef 256)"),
    ("CF-PCA50", "CellFishing-like"): ("baseline", "X", "CellFishing-like"),
    ("scmap500", "scmap-cell-like"): ("baseline", "P", "scmap-cell-like"),
    ("scGPT", "exact"): ("baseline", "o", "Exact"),
    ("scGPT", "OPQ"): ("baseline", "D", "OPQ"),
}
# selective direct labels: (space, method, bytes) -> (text, offset in points, alignment); tuned on the render
LABELS = {
    ("gene", "exact", 8000): ("gene exact", (-4, 5), "right"),
    ("gene", "IVF-PQ np16", 20): ("gene IVF-PQ 20 B", (5, 4), "left"),
    ("PCA80", "exact", 320): ("PCA80 exact", (4, -7), "left"),
    ("PCA80", "HNSW32 ef256", 320): ("HNSW", (5, 5), "left"),
    ("CF-PCA50", "CellFishing-like", 64): ("CellFishing-like", (5, -3), "left"),
    ("scmap500", "scmap-cell-like", 63): ("scmap-cell-like", (5, -3), "left"),
    ("scGPT", "exact", 2048): ("scGPT exact", (5, -3), "left"),
    ("scGPT", "OPQ", 16): ("scGPT OPQ 16 B", (5, -3), "left"),
}
# per-panel moves, (atlas or None, cost or None, key) -> (offset, alignment, leader line) or None to drop the label
MOVES = {
    (TS, "ser_B", ("PCA80", "exact", 320)): ((-5, -6), "right", False),
    (TS, "info_B", ("PCA80", "exact", 320)): ((-5, -6), "right", False),
    (TS, "ser_B", ("PCA80", "HNSW32 ef256", 320)): ((5, -3), "left", False),
    (TS, "info_B", ("PCA80", "HNSW32 ef256", 320)): ((5, -3), "left", False),
    (None, SPEED, ("PCA80", "exact", 320)): None,  # inside the exhaustive-scan cluster; legend circle names it
    (HLCA, None, ("CF-PCA50", "CellFishing-like", 64)): ((4, 7), "left", False),
    (HLCA, "info_B", ("CF-PCA50", "CellFishing-like", 64)): ((4, -22), "left", True),
    (HLCA, "info_B", ("PCA80", "exact", 320)): ((6, -8), "left", False),
    (HLCA, "info_B", ("PCA80", "HNSW32 ef256", 320)): ((6, 6), "left", False),
    (TS, SPEED, ("PCA80", "HNSW32 ef256", 320)): ((14, -6), "left", True),
    (TS, SPEED, ("CF-PCA50", "CellFishing-like", 64)): ((-10, -16), "right", True),
    (HLCA, SPEED, ("CF-PCA50", "CellFishing-like", 64)): ((-10, -22), "right", True),
    (None, SPEED, ("scmap500", "scmap-cell-like", 63)): ((-6, 0), "right", False),
    (None, SPEED, ("scGPT", "OPQ", 16)): ((-6, 0), "right", False),
}


def label_for(atlas: str, cost: str, key: tuple) -> tuple | None:
    if key not in LABELS:
        return None
    text, off, ha = LABELS[key]
    for k in ((atlas, cost, key), (None, cost, key), (atlas, None, key)):
        if k in MOVES:
            return None if MOVES[k] is None else (text, *MOVES[k])
    return text, off, ha, False
COSTS = {"ser_B": "Index RAM (bytes/cell, serialized index)",
         "info_B": "Information-equivalent bytes/cell",
         "ms/query": "Search time (ms/query, 12-thread batch)"}


def means(d: str) -> pd.DataFrame:
    _, df = summarize(Path(d))
    df = df[[(s, m) in SERIES for s, m in zip(df.space, df.method)]]
    g = df.groupby(KEY)
    t = pd.DataFrame({ACC: g[ACC].mean(), "ser_B": g.ser_B.median(), "info_B": g.info_B.median(),
                      "ms/query": g["ms/query"].median(), "runs": g.size()}).reset_index()
    assert (t.runs == RUNS).all() and len(t.groupby(["space", "method"])) == len(SERIES), "missing configurations"
    return t


def style(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6, length=2.5)
    ax.tick_params(which="minor", length=0)


def panel(ax: plt.Axes, t: pd.DataFrame, cost: str, atlas: str, title: str, ylabel: bool) -> None:
    style(ax)
    front = t.loc[frontier(t[cost].to_numpy(), t[ACC].to_numpy())].sort_values(cost)
    xmax = t[cost].max() * 1.6
    ax.step(list(front[cost]) + [xmax], list(front[ACC]) + [front[ACC].iloc[-1]], where="post", color=MUTED,
            lw=0.9, zorder=1)
    for (s, m), grp in t.groupby(["space", "method"], sort=False):
        group, marker, _ = SERIES[(s, m)]
        grp = grp.sort_values("bytes")
        # budgets are joined only on byte axes; on the time axis they are not ordered, so markers only
        ax.plot(grp[cost], grp[ACC], color=GROUP_COLOR[group], lw=0 if cost == SPEED else 1.1, marker=marker,
                ms=6, mec=SURFACE, mew=0.7, zorder=3, solid_capstyle="round", solid_joinstyle="round")
    for _, r in t.iterrows():
        lab = label_for(atlas, cost, (r.space, r.method, r.bytes))
        if lab:
            text, off, ha, leader = lab
            ax.annotate(text, (r[cost], r[ACC]), xytext=off, textcoords="offset points", fontsize=8, color=INK2,
                        ha=ha, va="center", zorder=4,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3) if leader else None)
    ax.set_xlim(t[cost].min() / 1.5, xmax)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(COSTS[cost], fontsize=8.5, color=INK2)
    if ylabel:
        ax.set_ylabel("Rare-type bACC (types ≤0.1% of reference)", fontsize=8.5, color=INK2)


def legend(fig: plt.Figure, height: float) -> None:
    colours = [Line2D([], [], color=c, lw=1.1, marker="o", ms=5, mec=SURFACE, label=GROUP_NAME[k])
               for k, c in GROUP_COLOR.items()]
    colours.append(Line2D([], [], color=MUTED, lw=0.9, label="Pareto frontier of the means"))
    shapes, seen = [], set()
    for _, marker, name in SERIES.values():
        if name not in seen:
            seen.add(name)
            shapes.append(Line2D([], [], color=INK2, lw=0, marker=marker, ms=5, mec=SURFACE, label=name))
    kw = dict(frameon=False, fontsize=8, labelcolor=INK2, handletextpad=0.4, columnspacing=1.2)
    fig.legend(handles=colours, loc="lower center", bbox_to_anchor=(0.5, 0.3 / height), ncol=4, **kw)
    fig.legend(handles=shapes, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, **kw)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titlepad": 4})
    data = {name: means(d) for d, name in ATLASES}
    OUT.mkdir(exist_ok=True)
    pd.concat([t.assign(atlas=n) for n, t in data.items()]).to_csv(OUT / "fig_c3_data.csv", index=False,
                                                                     float_format="%.4f")
    layouts = {"fig_c3_pareto": (("ser_B", "info_B"), 7.4), "fig_c3_speed": ((SPEED,), 4.1)}
    for fname, (costs, height) in layouts.items():
        fig, axes = plt.subplots(len(costs), len(data), figsize=(7.16, height), squeeze=False)
        letters = iter("abcdef")
        for i, cost in enumerate(costs):
            for j, (name, t) in enumerate(data.items()):
                panel(axes[i, j], t, cost, name, f"({next(letters)}) {name}", ylabel=j == 0)
        fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.3 / height, bottom=1.05 / height, hspace=0.42,
                            wspace=0.14)
        legend(fig, height)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{fname}.{ext}", dpi=300)
        plt.close(fig)
        print("wrote", OUT / f"{fname}.pdf")
    fig_example()


H5_FIRST_SPLIT = {TS: "data/processed/ts10x_hvg2000.h5ad", HLCA: "data/processed/hlca_hvg2000_s0.h5ad"}
BIN_EDGES = {"rare": (0, 0.001), "mid": (0.001, 0.01), "common": (0.01, 1)}


def fig_example() -> None:
    """Section III motivating example: per-type accuracy change, gene PQ 10 B minus exact, first split and seed."""
    import anndata as ad  # only this figure needs the reference composition
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.8), sharex=True)
    rows = []
    for ax, ((d, name), letter) in zip(axes, zip(ATLASES, "ab")):
        t = pd.read_csv(f"{d}/c3_s0_r0_pertype.csv", index_col="cell_type")
        obs = ad.read_h5ad(H5_FIRST_SPLIT[name], backed="r").obs
        f = obs.cell_type[obs.split == "reference"].value_counts(normalize=True).reindex(t.index)
        delta = t["gene|PQ naive split|10|acc"] - t["gene|exact|8000|acc"]
        rows.append(pd.DataFrame({"atlas": name, "share": f, "delta": delta}))
        style(ax)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        for x in (0.001, 0.01):
            ax.axvline(x, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.scatter(f, delta, s=20, color=GROUP_COLOR["gene"], edgecolor=SURFACE, linewidth=0.6, zorder=3)
        ax.set_title(f"({letter}) {name}", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("Change in type accuracy", fontsize=8.5, color=INK2)
        for b, (lo, hi) in BIN_EDGES.items():
            sel = delta[(f > lo) & (f <= hi)]
            print(f"{name} {b}: {len(sel)} types, {int((sel < 0).sum())} lose, {int((sel > 0).sum())} gain, "
                  f"median {sel.median():+.3f}, mean {sel.mean():+.3f}")
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    axes[-1].set_xlabel("Share of reference cells (log scale)", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.95, bottom=0.11, hspace=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_example.{ext}", dpi=300)
    plt.close(fig)
    pd.concat(rows).rename_axis("cell_type").to_csv(OUT / "fig_example_data.csv", float_format="%.6g")  # for fig_paper.R
    print("wrote", OUT / "fig_example.pdf")


if __name__ == "__main__":
    main()
