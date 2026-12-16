"""Trade-off plots for the two grid searches: runtime per frame (x) vs
performance (y). One plot for seg (micro IoU), one for cls (PR-AUC).

Encoding: the marker is the mask variant (circle = raw, X = CC + ellipse fit
for seg; for cls circle = crops from the raw seg mask, X = crops from the
CC+ellipse seg mask), and the COLOR is the config variant -- three red-ish
shades for UNet++ and three blue-ish shades for UNet, darkest = largest
backbone/input size (B4), lightest = smallest (B0). For the cls plot the
shades are the cls variants (B4@512 / B1@256 / B0@128) within the seg-arch
family that produced the crops. No text annotations, no Pareto line -- the
legend carries everything.

Seg x-axis: model latency_ms (CPU) for the raw point, latency_ms + measured
postproc_ms for the processed point. Cls x-axis: cls latency_ms (CPU; the seg
config is fixed within one cls grid run).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# three shades per architecture, darkest = largest variant (B4@768 / B4@512)
_PALETTES = {
    "unetpp": ["#b2182b", "#ef8a62", "#fddbc7"],   # red-ish
    "unet": ["#2166ac", "#67a9cf", "#d1e5f0"],       # blue-ish
}
ARCH_LABELS = {"unetpp": "UNet++", "unet": "UNet"}
ARCHES = ("unetpp", "unet")


def _variant_label(backbone, img_size):
    tag = backbone.rsplit("-b", 1)[-1] if "-b" in str(backbone) else str(backbone)
    return f"B{tag}@{int(img_size)}"


def _variants(df, arch_col):
    """(backbone, img_size) pairs present in df, largest input size first."""
    keys = {(r["backbone"], int(r["img_size"])) for _, r in df.iterrows()}
    return sorted(keys, key=lambda v: -v[1])


def _shade(arch, backbone, img_size, variants):
    pal = _PALETTES.get(arch, ["#666666", "#999999", "#cccccc"])
    try:
        idx = variants.index((backbone, int(img_size)))
    except ValueError:
        idx = 0
    return pal[min(idx, len(pal) - 1)]


def _legend_handles(archs, variants):
    handles = []
    for arch in archs:
        for bb, s in variants:
            color = _shade(arch, bb, s, variants)
            handles.append(Line2D([], [], marker="o", linestyle="", color="w",
                                  markerfacecolor=color, markeredgecolor="black",
                                  markersize=9,
                                  label=f"{ARCH_LABELS.get(arch, arch)} {_variant_label(bb, s)}"))
    handles.append(Line2D([], [], marker="o", linestyle="", color="w",
                          markerfacecolor="#666666", markeredgecolor="black",
                          markersize=9, label="raw (circle)"))
    handles.append(Line2D([], [], marker="X", linestyle="", color="w",
                          markerfacecolor="#666666", markeredgecolor="black",
                          markersize=9, label="CC+ellipse (X)"))
    return handles


def plot_seg_tradeoff(df, out_path):
    """df: one row per seg config with columns arch, backbone, img_size,
    latency_ms, postproc_ms, iou_raw, iou_cc_ellipse (means over the val folds)."""
    arch_col = "arch"
    archs = [a for a in ARCHES if a in set(df[arch_col])]
    variants = _variants(df, arch_col)
    fig, ax = plt.subplots(figsize=(9, 6))
    for arch in archs:
        for bb, s in variants:
            sub = df[(df[arch_col] == arch) & (df["backbone"] == bb) & (df["img_size"].astype(int) == s)]
            if sub.empty:
                continue
            color = _shade(arch, bb, s, variants)
            ax.scatter(sub["latency_ms"], sub["iou_raw"], marker="o", s=90, c=color,
                       edgecolor="black", zorder=3)
            ax.scatter(sub["latency_ms"] + sub["postproc_ms"], sub["iou_cc_ellipse"],
                       marker="X", s=120, c=color, edgecolor="black", zorder=3)
    ax.set_xlabel("runtime per frame (ms, CPU) = model latency (+ CC/ellipse postproc for X)")
    ax.set_ylabel("micro IoU @ 768x768 (mean over val folds)")
    ax.set_title("seg grid: performance vs runtime")
    ax.grid(alpha=0.3)
    ax.legend(handles=_legend_handles(archs, variants), frameon=False, fontsize=9,
              loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def plot_cls_tradeoff(df, out_path):
    """df: one row per (cls config, variant) with columns seg_arch, backbone,
    img_size, variant ("raw"/"cc_ellipse"), latency_ms, pr_auc."""
    arch_col = "seg_arch"
    archs = [a for a in ARCHES if a in set(df[arch_col])]
    variants = _variants(df, arch_col)
    fig, ax = plt.subplots(figsize=(9, 6))
    for arch in archs:
        for bb, s in variants:
            for variant, marker in (("raw", "o"), ("cc_ellipse", "X")):
                sub = df[(df[arch_col] == arch) & (df["backbone"] == bb)
                         & (df["img_size"].astype(int) == s) & (df["variant"] == variant)]
                if sub.empty:
                    continue
                color = _shade(arch, bb, s, variants)
                ax.scatter(sub["latency_ms"], sub["pr_auc"], marker=marker,
                           s=90 if marker == "o" else 120, c=color, edgecolor="black", zorder=3)
    ax.set_xlabel("runtime per frame (ms, CPU) = cls model latency")
    ax.set_ylabel("PR-AUC (mean over val folds)")
    ax.set_title("cls grid: performance vs runtime")
    ax.grid(alpha=0.3)
    ax.legend(handles=_legend_handles(archs, variants), frameon=False, fontsize=9,
              loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path
