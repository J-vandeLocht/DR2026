"""Trade-off plots for the two grid searches: runtime per frame (x) vs
performance (y). One plot for seg (micro IoU), one for cls (PR-AUC).

Simple by design: color encodes the architecture (orange = UNet++, blue = UNet
-- for cls, the arch of the seg config that produced the crops), the marker
encodes the mask variant (circle = raw, X = CC + ellipse fit for seg; for cls
circle = crops from the raw seg mask, X = crops from the CC+ellipse seg mask).
No text annotations, no Pareto line -- just the legend.

Seg x-axis: model latency_ms for the raw point, latency_ms + measured
postproc_ms for the processed point. Cls x-axis: cls latency_ms (the seg config
is fixed within one cls grid run).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ARCH_COLORS = {"unetpp": "#DD8452", "unet": "#4C72B0"}
ARCH_LABELS = {"unetpp": "UNet++", "unet": "UNet"}


def _legend_handles(archs):
    handles = []
    for arch in archs:
        color = ARCH_COLORS.get(arch, "#666666")
        label = ARCH_LABELS.get(arch, arch)
        handles.append(Line2D([], [], marker="o", linestyle="", color="w",
                              markerfacecolor=color, markeredgecolor="black",
                              markersize=9, label=f"{label} raw"))
        handles.append(Line2D([], [], marker="X", linestyle="", color="w",
                              markerfacecolor=color, markeredgecolor="black",
                              markersize=9, label=f"{label} + CC/ellipse"))
    return handles


def plot_seg_tradeoff(df, out_path):
    """df: one row per seg config with columns arch, latency_ms, postproc_ms,
    iou_raw, iou_cc_ellipse (means over the val folds)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    archs = [a for a in ("unetpp", "unet") if a in set(df["arch"])]
    for arch in archs:
        sub = df[df["arch"] == arch]
        color = ARCH_COLORS[arch]
        ax.scatter(sub["latency_ms"], sub["iou_raw"], marker="o", s=90, c=color,
                   edgecolor="black", zorder=3)
        ax.scatter(sub["latency_ms"] + sub["postproc_ms"], sub["iou_cc_ellipse"],
                   marker="X", s=110, c=color, edgecolor="black", zorder=3)
    ax.set_xlabel("runtime per frame (ms) = model latency (+ CC/ellipse postproc for X)")
    ax.set_ylabel(f"micro IoU @ 768x768 (mean over val folds)")
    ax.set_title("seg grid: performance vs runtime")
    ax.grid(alpha=0.3)
    ax.legend(handles=_legend_handles(archs), frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def plot_cls_tradeoff(df, out_path):
    """df: one row per (cls config, variant) with columns seg_arch, variant
    ("raw"/"cc_ellipse"), latency_ms, pr_auc (means over the val folds)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    archs = [a for a in ("unetpp", "unet") if a in set(df["seg_arch"])]
    for arch in archs:
        color = ARCH_COLORS[arch]
        for variant, marker in (("raw", "o"), ("cc_ellipse", "X")):
            sub = df[(df["seg_arch"] == arch) & (df["variant"] == variant)]
            if sub.empty:
                continue
            ax.scatter(sub["latency_ms"], sub["pr_auc"], marker=marker, s=90 if marker == "o" else 110,
                       c=color, edgecolor="black", zorder=3)
    ax.set_xlabel("runtime per frame (ms) = cls model latency")
    ax.set_ylabel("PR-AUC (mean over val folds)")
    ax.set_title("cls grid: performance vs runtime")
    ax.grid(alpha=0.3)
    ax.legend(handles=_legend_handles(archs), frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path
