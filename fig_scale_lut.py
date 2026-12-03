"""Generate Fig. 4 (two-panel vector PDF/PNG):
  (a) PCA80 8-bit integer LUT collapse vs. floating-point table recovery (10 B codes; Table tab:newer & tab:main).
  (b) Census scVI scaling from 1M to 96.6M cells (census/scale_results.csv; Table tab:scale).

Matches the exact visual language, palette, and typography of fig_paper.R (Figs. 1-3).
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

# Exact palette from fig_paper.R
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e9e8e2"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"    # Tabula Sapiens / IVF-PQ
ORANGE = "#eb6834"  # HLCA / PQ
GREEN = "#1baf7a"   # HNSW

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": INK2,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="both", length=2.5, width=0.55, color=AXIS)
    ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def main():
    # --- Panel (a): PCA80 10-byte LUT collapse vs float-table recovery ---
    # Exact 6-run means from Table 4 (tab_main.tex) and Table 6 (tab_newer.tex)
    # Rows ordered top-to-bottom on y-axis
    lut_rows = [
        # (label, ts_int8, ts_float, hlca_int8, hlca_float)
        ("FAISS 8-bit PQ\n(baseline)", None, 0.37, None, 0.64),
        ("FAISS 4-bit IVF-PQ\n(rot. FS vs. float)", 0.39, 0.39, 0.65, 0.66),
        ("FAISS 4-bit PQ\n(FastScan vs. float)", 0.20, 0.34, 0.38, 0.62),
        ("ScaNN 4-bit AH\n(int8 vs. float)", 0.17, 0.34, 0.20, 0.61),
        ("ScaNN 8-bit AH\n(int8 vs. float)", 0.18, 0.37, 0.19, 0.64),
    ]
    exact_ts = 0.42
    exact_hlca = 0.65

    # --- Panel (b): Census scVI scale results ---
    df = pd.read_csv(ROOT / "census" / "scale_results.csv")
    df["N_M"] = df["N"] / 1e6

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(7.16, 2.50),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.26},
    )

    # ===== Panel (a) =====
    style_ax(ax1)
    ax1.grid(axis="y", visible=False)

    # Exact PCA80 reference lines
    ax1.axvline(exact_ts, color=BLUE, linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax1.axvline(exact_hlca, color=ORANGE, linestyle=":", linewidth=0.9, alpha=0.85, zorder=1)
    ax1.text(exact_ts + 0.008, 4.72, "Exact TS (0.42)", color=BLUE, fontsize=6.5,
             ha="left", va="top")
    ax1.text(exact_hlca + 0.008, 4.72, "Exact HLCA\n(0.65)", color=ORANGE, fontsize=6.5,
             ha="left", va="top", linespacing=1.05)

    y_pos = np.arange(len(lut_rows))[::-1]  # top to bottom
    dy = 0.15

    for idx, (label, ts_i, ts_f, hl_i, hl_f) in enumerate(lut_rows):
        y = y_pos[idx]
        # Tabula Sapiens (upper track)
        y_ts = y + dy
        if ts_i is not None:
            if abs(ts_f - ts_i) > 0.015:
                ax1.annotate(
                    "", xy=(ts_f - 0.012, y_ts), xytext=(ts_i + 0.010, y_ts),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16",
                                    color=BLUE, lw=0.85, shrinkA=0, shrinkB=0),
                    zorder=2,
                )
            ax1.scatter(ts_i, y_ts, s=26, facecolors="white", edgecolors=BLUE,
                        linewidths=1.0, zorder=3)
        ax1.scatter(ts_f, y_ts, s=28, facecolors=BLUE, edgecolors=INK,
                    linewidths=0.5, zorder=4)

        # HLCA (lower track)
        y_hl = y - dy
        if hl_i is not None:
            if abs(hl_f - hl_i) > 0.015:
                ax1.annotate(
                    "", xy=(hl_f - 0.012, y_hl), xytext=(hl_i + 0.010, y_hl),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16",
                                    color=ORANGE, lw=0.85, shrinkA=0, shrinkB=0),
                    zorder=2,
                )
            ax1.scatter(hl_i, y_hl, s=26, facecolors="white", edgecolors=ORANGE,
                        linewidths=1.0, zorder=3)
        ax1.scatter(hl_f, y_hl, s=28, facecolors=ORANGE, edgecolors=INK,
                    linewidths=0.5, zorder=4)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in lut_rows], fontsize=6.9, linespacing=1.05)
    ax1.set_xlim(0.12, 0.78)
    ax1.set_ylim(-0.55, 4.82)
    ax1.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax1.set_xticklabels([f"{v:.1f}" for v in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    ax1.set_xlabel("Rare-type bACC (PCA80, 10 B codes)")
    ax1.set_title("(a) PCA80 8-bit LUT collapse and float recovery", loc="left", color=INK, pad=6)

    # Compact legend for Panel (a)
    h_ts = plt.Line2D([], [], marker="o", linestyle="None", markersize=4.5,
                      markerfacecolor=BLUE, markeredgecolor=INK, markeredgewidth=0.4, label="Tabula Sapiens")
    h_hl = plt.Line2D([], [], marker="o", linestyle="None", markersize=4.5,
                      markerfacecolor=ORANGE, markeredgecolor=INK, markeredgewidth=0.4, label="HLCA core")
    h_i8 = plt.Line2D([], [], marker="o", linestyle="None", markersize=4.5,
                      markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.9, label="int8 LUT")
    h_fl = plt.Line2D([], [], marker="o", linestyle="None", markersize=4.5,
                      markerfacecolor=INK2, markeredgecolor=INK, markeredgewidth=0.4, label="float LUT")
    ax1.legend(
        handles=[h_ts, h_hl, h_i8, h_fl],
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        ncol=2, frameon=False, fontsize=6.6,
        handletextpad=0.3, columnspacing=0.9, labelspacing=0.2,
    )

    # ===== Panel (b) =====
    style_ax(ax2)

    def series(prefix):
        if prefix == "HNSW":
            sub = df[df["method"] == "HNSW32 ef256"].sort_values("N")
        elif prefix == "IVF-PQ 25":
            sub = df[df["method"].str.contains("IVF") & (df["code_B"] == 25)].sort_values("N")
        elif prefix == "IVF-PQ 10":
            sub = df[df["method"].str.contains("IVF") & (df["code_B"] == 10)].sort_values("N")
        elif prefix == "PQ 25":
            sub = df[df["method"] == "PQ25"].sort_values("N")
        elif prefix == "PQ 10":
            sub = df[df["method"] == "PQ10"].sort_values("N")
        return sub["N_M"].to_numpy(), sub["R10"].to_numpy()

    specs = [
        ("IVF-PQ 25", BLUE, "-", "o", "IVF-PQ 25 B"),
        ("IVF-PQ 10", BLUE, "--", "s", "IVF-PQ 10 B"),
        ("PQ 25", ORANGE, "-", "o", "PQ 25 B"),
        ("PQ 10", ORANGE, "--", "s", "PQ 10 B"),
        ("HNSW", GREEN, "-", "^", "HNSW (ef 256)"),
    ]

    for key, col, ls, mk, lbl in specs:
        x, y = series(key)
        ax2.plot(x, y, color=col, linestyle=ls, linewidth=1.35, marker=mk,
                 markersize=4.5, markeredgecolor=INK, markeredgewidth=0.45, zorder=3, label=lbl)

    # HNSW out-of-memory dashed projection marker at 96.6M
    ax2.plot([10.0, 96.6], [1.0, 1.0], color=GREEN, linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax2.scatter([96.6], [1.0], marker="x", s=26, color=GREEN, linewidths=1.1, zorder=4)

    # Direct right-hand end annotations (carefully positioned with zero overlap)
    ax2.annotate(
        "HNSW (OOM,\n~46 GB)", xy=(96.6, 1.00), xytext=(130, 0.99),
        fontsize=6.4, color=GREEN, va="center", ha="left", linespacing=1.02,
    )
    ax2.annotate(
        "IVF-PQ 25 B\n(3.2 GB, 2.9 ms/q)", xy=(96.6, 0.8627), xytext=(130, 0.86),
        fontsize=6.4, color=BLUE, va="center", ha="left", linespacing=1.02,
    )
    ax2.annotate(
        "PQ 25 B\n(2.4 GB, 66.5 ms/q)", xy=(96.6, 0.6651), xytext=(130, 0.73),
        fontsize=6.4, color=ORANGE, va="center", ha="left", linespacing=1.02,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.45, shrinkA=1, shrinkB=2),
    )
    ax2.annotate(
        "IVF-PQ 10 B\n(1.7 GB, 1.7 ms/q)", xy=(96.6, 0.6522), xytext=(130, 0.55),
        fontsize=6.4, color=BLUE, va="center", ha="left", linespacing=1.02,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.45, shrinkA=1, shrinkB=2),
    )
    ax2.annotate(
        "PQ 10 B\n(1.0 GB, 61.4 ms/q)", xy=(96.6, 0.2867), xytext=(130, 0.29),
        fontsize=6.4, color=ORANGE, va="center", ha="left", linespacing=1.02,
    )

    ax2.set_xscale("log")
    ax2.set_xticks([1, 10, 96.6])
    ax2.set_xticklabels(["1M", "10M", "96.6M"])
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xlim(0.75, 1650)
    ax2.set_ylim(0.20, 1.07)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticklabels([f"{v:.1f}" for v in [0.2, 0.4, 0.6, 0.8, 1.0]])
    ax2.set_xlabel("Reference size (Census scVI cells, log scale)")
    ax2.set_ylabel("R@10 (vs. exact search)")
    ax2.set_title("(b) Scaling to 96.6M Census cells", loc="left", color=INK, pad=6)

    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        ncol=3, frameon=False, fontsize=6.3,
        handletextpad=0.35, columnspacing=0.65, labelspacing=0.2,
    )

    fig.subplots_adjust(left=0.145, right=0.985, top=0.89, bottom=0.29)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figR_scale_lut.pdf")
    fig.savefig(OUT / "figR_scale_lut.png", dpi=300)
    print("wrote", OUT / "figR_scale_lut.pdf")


if __name__ == "__main__":
    main()
