# Paper figures in ggplot2. Inputs are written by the Python pipeline (plotted values only, no re-analysis):
#   figures/fig_c3_data.csv       <- fig_c3.py      (means/medians over 6 runs per configuration)
#   figures/fig_example_data.csv  <- fig_c3.py      (per-type accuracy change, first split and seed)
#   figures/fig_forest_data.csv   <- paper_tables.py (per-split paired differences, as in Table paired)
# Writes figures/figR_{example,pareto,forest}.{pdf,png}.
# Usage (from D:\IEEE): "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" fig_paper.R
suppressPackageStartupMessages({
  library(ggplot2)
  library(ggrepel)
})

OUT <- "figures"
TS <- "Tabula Sapiens (10x)"
HLCA <- "HLCA core"
INK <- "#0b0b0b"; INK2 <- "#52514e"; MUTED <- "#898781"; GRID <- "#e9e8e2"; AXIS <- "#c3c2b7"
ACC <- "bACC rare<0.1%"

theme_paper <- function(base = 8) {
  theme_classic(base_size = base, base_family = "sans") +
    theme(
      text = element_text(colour = INK2),
      axis.text = element_text(colour = INK2, size = base - 0.5),
      axis.line = element_line(colour = AXIS, linewidth = 0.35),
      axis.ticks = element_line(colour = AXIS, linewidth = 0.35),
      axis.ticks.length = unit(2, "pt"),
      panel.grid.major = element_line(colour = GRID, linewidth = 0.3),
      plot.title = element_text(colour = INK, size = base + 1, face = "bold", hjust = 0),
      plot.title.position = "plot",
      strip.background = element_blank(),
      strip.text = element_text(colour = INK, size = base + 0.5, face = "bold", hjust = 0),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_text(size = base - 0.5),
      legend.key.size = unit(9, "pt"),
      legend.margin = margin(0, 0, 0, 0),
      plot.margin = margin(4, 6, 2, 2)
    )
}

save_both <- function(p, name, w, h) {
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h, device = cairo_pdf)
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h, dpi = 300)
  message("wrote ", file.path(OUT, paste0(name, ".pdf")))
}

label_acc <- scales::label_number(accuracy = 0.01, style_negative = "minus")  # two decimals, true minus sign

# ---------- Fig. 3: memory-accuracy frontier (format of Fig. 3 in the Faiss library paper) ----------
# Every configuration is a small point; the Pareto-optimal ones (serialized size) are enlarged and named.
SERIES <- read.csv(text = "
space,method,group,name
gene,exact,gene,Exact
gene,PQ naive split,gene,PQ
gene,IVF-PQ np16,gene,IVF-PQ
PCA80,exact,PCA80,Exact
PCA80,PQ,PCA80,PQ
PCA80,OPQ,PCA80,OPQ
PCA80,RQ Ncqint8,PCA80,RQ k-means
PCA80,RQ Nfloat,PCA80,RQ float
PCA80,IVF-PQ np16,PCA80,IVF-PQ
PCA80,HNSW32 ef256,PCA80,HNSW
CF-PCA50,CellFishing-like,baseline,CellFishing-like
scmap500,scmap-cell-like,baseline,scmap-cell-like
scGPT,exact,baseline,scGPT exact
scGPT,OPQ,baseline,scGPT OPQ", strip.white = TRUE)
# dataviz reference palette, categorical slots 1-3 (validated for CVD separation in fig_c3.py)
GROUP_COLOR <- c(gene = "#2a78d6", PCA80 = "#eb6834", baseline = "#1baf7a")
GROUP_NAME <- c(gene = "Gene space (2,000 HVGs)", PCA80 = "PCA80", baseline = "Prior-work-like and scGPT")
# ticks on round two-decimal values (0.02 apart for the narrow Tabula Sapiens panel, else 0.05)
acc_breaks <- function(l) { w <- if (diff(l) < 0.2) 0.02 else 0.05; seq(ceiling(l[1] / w) * w, l[2], by = w) }

d <- merge(read.csv(file.path(OUT, "fig_c3_data.csv"), check.names = FALSE), SERIES, by = c("space", "method"))
stopifnot(nrow(d) == 48, all(d$runs == 6))
d$acc <- d[[ACC]]
d$atlas <- factor(d$atlas, levels = c(TS, HLCA))
d$group <- factor(d$group, levels = names(GROUP_COLOR))
unsized <- c("Exact", "HNSW", "scGPT exact", "CellFishing-like", "scmap-cell-like")
d$label <- ifelse(d$name == "Exact", paste0("Exact (", d$group, ")"),
                  ifelse(d$name %in% unsized, d$name, paste0(d$name, " ", d$bytes, " B")))

# Pareto flags per atlas: lowest cost first, keep points that raise the best accuracy so far
pareto <- function(t, cost) {
  o <- order(t[[cost]], -t$acc)
  keep <- logical(nrow(t))
  keep[o] <- t$acc[o] > cummax(c(-Inf, head(t$acc[o], -1)))
  keep
}
steps <- function(cost) do.call(rbind, lapply(split(d, d$atlas), function(t) {
  f <- t[pareto(t, cost), ]; f <- f[order(f[[cost]]), ]
  data.frame(atlas = t$atlas[1], x = c(f[[cost]], 16000), y = c(f$acc, tail(f$acc, 1)))
}))
d$front <- unsplit(lapply(split(d, d$atlas), pareto, cost = "ser_B"), d$atlas)

p_pareto <- ggplot(d, aes(ser_B, acc)) +
  geom_step(data = steps("info_B"), aes(x, y, linetype = "Frontier, information-equivalent bytes"), colour = MUTED,
            linewidth = 0.35, direction = "hv") +
  geom_step(data = steps("ser_B"), aes(x, y, linetype = "Frontier, serialized FAISS index"), colour = MUTED,
            linewidth = 0.5, direction = "hv") +
  geom_point(data = d[!d$front, ], aes(fill = group), shape = 21, colour = "white", stroke = 0.2, size = 1.5, alpha = 0.75) +
  geom_point(data = d[d$front, ], aes(fill = group), shape = 21, colour = INK, size = 2.5, stroke = 0.5) +
  # names to the right of their point (moved only vertically); every point takes part so no name covers a marker
  geom_label_repel(data = transform(d[!(d$front & d$name == "Exact"), ], label = ifelse(front, label, "")),
                   aes(label = label), size = 2.2, colour = INK2, family = "sans", fill = "white", linewidth = 0,
                   label.padding = unit(0.05, "lines"), min.segment.length = 0, segment.colour = MUTED, segment.size = 0.25,
                   box.padding = 0.12, point.padding = 0.2, nudge_x = 0.07, direction = "y", hjust = 0, force = 2,
                   max.overlaps = Inf, seed = 3) +
  geom_text(data = d[d$front & d$name == "Exact", ], aes(ser_B / 1.25, acc, label = label), hjust = 1, vjust = -0.9,
            size = 2.2, colour = INK2, family = "sans") +
  facet_wrap(~atlas, scales = "free_y") +
  scale_x_log10(labels = scales::label_comma(), breaks = 10^(1:4), expand = expansion(mult = c(0.03, 0.03))) +
  coord_cartesian(xlim = c(9.5, 10000)) +
  scale_y_continuous(labels = label_acc, breaks = acc_breaks, expand = expansion(mult = c(0.06, 0.1))) +
  scale_fill_manual(values = GROUP_COLOR, labels = GROUP_NAME) +
  scale_linetype_manual(values = c("Frontier, serialized FAISS index" = "solid",
                                   "Frontier, information-equivalent bytes" = "dashed")) +
  labs(x = "Bytes per cell (serialized FAISS index, log scale)", y = "Rare-type bACC") +
  guides(fill = guide_legend(order = 1, override.aes = list(size = 2.4, alpha = 1, colour = INK)),
         linetype = guide_legend(order = 2, override.aes = list(colour = MUTED))) +
  theme_paper() + theme(legend.box = "vertical", legend.spacing.y = unit(1, "pt"), legend.key.width = unit(16, "pt"))
save_both(p_pareto, "figR_pareto", 7.16, 4.4)

# ---------- Fig. 1: per-type change against reference share ----------
e <- read.csv(file.path(OUT, "fig_example_data.csv"))
e$atlas <- factor(e$atlas, levels = c(TS, HLCA))
e$bin <- cut(e$share, c(0, 0.001, 0.01, 1), labels = c("Rare (\u22640.1%)", "Mid", "Common (>1%)"))
BIN_COLOR <- c("Rare (\u22640.1%)" = "#174a87", "Mid" = "#2a78d6", "Common (>1%)" = "#9cc3ee")  # one hue, dark = rare
bins <- aggregate(delta ~ atlas + bin, e, mean)
bins$lo <- c(0, 0.001, 0.01)[as.integer(bins$bin)] ; bins$hi <- c(0.001, 0.01, 0.2)[as.integer(bins$bin)]
bins$lo[bins$lo == 0] <- min(e$share) / 1.5
p_example <- ggplot(e, aes(share, delta)) +
  # xmin = 0 becomes -Inf on the log axis, so the shading reaches the panel edge (harmless log warning)
  annotate("rect", xmin = 0, xmax = 0.001, ymin = -Inf, ymax = Inf, fill = "#f3f2ee") +
  geom_hline(yintercept = 0, colour = AXIS, linewidth = 0.4) +
  geom_vline(xintercept = c(0.001, 0.01), colour = MUTED, linewidth = 0.3, linetype = "dotted") +
  geom_point(aes(colour = bin), size = 1.5, alpha = 0.9) +
  geom_segment(data = bins, aes(x = lo, xend = hi, y = delta, yend = delta), colour = INK, linewidth = 0.6) +
  facet_wrap(~atlas, ncol = 1, scales = "free_y",
             labeller = as_labeller(setNames(c("(a) Tabula Sapiens (10x)", "(b) HLCA core"), c(TS, HLCA)))) +
  scale_x_log10(labels = function(v) paste0(format(v * 100, drop0trailing = TRUE, scientific = FALSE, trim = TRUE), "%"),
                breaks = 10^(-6:-1), expand = expansion(mult = 0.03)) +
  scale_y_continuous(labels = scales::label_number(accuracy = 0.1, style_negative = "minus")) +
  scale_colour_manual(values = BIN_COLOR) +
  labs(x = "Share of reference cells (log scale)", y = "Change in type accuracy") +
  theme_paper() + theme(legend.position = "bottom")
save_both(p_example, "figR_example", 3.5, 3.05)

# ---------- Fig. 2: forest plot of key paired contrasts ----------
f <- read.csv(file.path(OUT, "fig_forest_data.csv"))
f$atlas <- factor(ifelse(f$atlas == "TS", TS, HLCA), levels = c(TS, HLCA))
f$group <- factor(f$group, levels = unique(f$group))
f$label <- factor(f$label, levels = rev(unique(f$label)))
m <- aggregate(delta ~ group + label + atlas + tau, f, mean)
agree <- aggregate(delta ~ group + label + atlas, f, function(v) all(sign(v) == sign(mean(v))))
m$consistent <- agree$delta[match(paste(m$label, m$atlas), paste(agree$label, agree$atlas))] & abs(m$delta) > m$tau
m$status <- factor(ifelse(m$consistent, "Consistent (3/3 splits, |mean| > \u03c4)", "Not consistent"),
                   levels = c("Consistent (3/3 splits, |mean| > \u03c4)", "Not consistent"))
taus <- unique(f[, c("atlas", "tau")])
p_forest <- ggplot(f, aes(delta, label)) +
  geom_rect(data = taus, aes(xmin = -tau, xmax = tau, ymin = -Inf, ymax = Inf), inherit.aes = FALSE,
            fill = "#f3f2ee") +
  geom_vline(xintercept = 0, colour = AXIS, linewidth = 0.4) +
  geom_point(shape = 21, size = 1.3, colour = MUTED, fill = "white", stroke = 0.4) +
  geom_point(data = m, aes(shape = status), size = 2.2, colour = INK, fill = INK) +
  facet_grid(group ~ atlas, scales = "free_y", space = "free_y", switch = "y") +
  scale_shape_manual(values = c(18, 5)) +
  scale_x_continuous(breaks = seq(-0.3, 0.2, 0.1), labels = function(v) sub("-", "\u2212", sprintf("%.1f", v))) +
  labs(x = "Difference in rare-type bACC (small circles: donor splits; shaded: noise threshold \u03c4)", y = NULL) +
  theme_paper() +
  theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 0, size = 7, face = "plain",
                                                                         colour = MUTED, hjust = 1),
        panel.grid.major.y = element_blank(), panel.spacing.y = unit(3, "pt"))
save_both(p_forest, "figR_forest", 7.16, 2.75)
