"""Explore the structure of the lens (fundus) annotations in the cropping CSV.

Motivation: we want to augment training by swapping lenses between frames --
warp the annotated ellipse of frame A onto the image of frame B. That only
looks realistic when both lenses have a similar size, so we first need to know
whether the annotations form natural size groups. This script clusters the
(radius_x, radius_y) columns and draws a 2D scatter coloured by cluster, plus the
1D distribution of the mean radius with the cluster ranges.

Outputs (written to --out_dir, default monai_preproc/results/lens_clusters):
  lens_clusters.png   -- 2D scatter (radius_x vs radius_y) + 1D radius histogram
  lens_clusters.csv   -- per-frame cluster assignment with radii and cluster stats

    python -u -m monai_preproc.lens_clusters
    python -u -m monai_preproc.lens_clusters --k 5 --out_dir monai_preproc/results/lens_clusters_k5
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_ANN_CSV = "cropping/annotations_cropping_2025.csv"

# Preset of well-distinguishable categorical colors (Okabe-Ito, colorblind-safe,
# plus two extras). Used in order; only when k exceeds the palette do we fall
# back to a continuous gradient.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2",
           "#D55E00", "#CC79A7", "#999999", "#000000", "#882255"]


def cluster_colors(k):
    """Colors for k clusters: the first k preset colors, or a viridis gradient
    as fallback when k > len(PALETTE)."""
    if k <= len(PALETTE):
        return PALETTE[:k]
    return list(plt.cm.viridis(np.linspace(0, 0.9, k)))


def kmeans_2d(points, k, seed=0, iters=100):
    """Small deterministic k-means on 2D points (numpy only, fixed seed).

    Returns (labels, centers). Initial centres are the k points farthest apart
    (k-means++-like seeding with a fixed RNG) so the result is reproducible.
    """
    rng = np.random.RandomState(seed)
    n = len(points)
    k = min(k, n)  # never more clusters than points
    first = rng.randint(n)
    centers = [points[first]]
    for _ in range(1, k):
        d = np.min(((points[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = d.sum()
        if total <= 0:  # all remaining points identical to a center
            centers.append(points[rng.randint(n)])
        else:
            centers.append(points[rng.choice(n, p=d / total)])
    centers = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dist = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new_labels = dist.argmin(axis=1)
        if (new_labels == labels).all():
            break
        labels = new_labels
        for c in range(k):
            if (labels == c).any():
                centers[c] = points[labels == c].mean(axis=0)
    return labels, centers


def cluster_annotations(df, k, seed=0):
    """Cluster rows of the annotation CSV on (radius_x, radius_y).

    Adds columns: cluster, r_mean. Returns (df, centers) with centers sorted
    by mean radius so cluster 0 is the smallest lens."""
    pts = df[["radius_x", "radius_y"]].to_numpy(dtype=float)
    k = min(k, len(df))  # never more clusters than points
    labels, centers = kmeans_2d(pts, k, seed=seed)
    order = np.argsort(centers.mean(axis=1))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    df = df.copy()
    df["cluster"] = remap[labels]
    df["r_mean"] = pts.mean(axis=1)
    centers = centers[order]
    return df, centers


def plot_clusters(df, centers, out_png):
    """Two-panel figure: 2D scatter of (radius_x, radius_y) per cluster, and the
    1D histogram of r_mean with cluster ranges shaded."""
    fig, (ax_scatter, ax_hist) = plt.subplots(
        1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [3, 2]})
    k = df["cluster"].max() + 1
    colors = cluster_colors(k)
    for c in range(k):
        sub = df[df["cluster"] == c]
        ax_scatter.scatter(sub["radius_x"], sub["radius_y"], s=26, alpha=0.8,
                           color=colors[c], label=f"cluster {c} (n={len(sub)})",
                           edgecolors="white", linewidths=0.4)
        ax_scatter.scatter(*centers[c], marker="X", s=220, color=colors[c],
                           edgecolors="black", linewidths=1.5, zorder=5)
        ax_scatter.annotate(f"c{c}: {centers[c].mean():.0f}px",
                            centers[c], textcoords="offset points", xytext=(10, -14),
                            fontsize=9, fontweight="bold", color=colors[c])
    ax_scatter.set_xlabel("radius_x (px, square 1920x1920 frame)")
    ax_scatter.set_ylabel("radius_y (px, square 1920x1920 frame)")
    ax_scatter.set_title("Lens annotations grouped by (radius_x, radius_y)")
    ax_scatter.set_aspect("equal")
    ax_scatter.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax_scatter.grid(alpha=0.3)

    bins = np.histogram_bin_edges(df["r_mean"], bins=40)
    for c in range(k):
        sub = df[df["cluster"] == c]
        ax_hist.hist(sub["r_mean"], bins=bins, color=colors[c], alpha=0.85,
                     edgecolor="black", linewidth=0.4,
                     label=f"cluster {c}")
        ax_hist.axvspan(sub["r_mean"].min(), sub["r_mean"].max(), alpha=0.18,
                        color=colors[c])
        ax_hist.axvline(centers[c].mean(), color=colors[c], lw=2.5, ls="--")
    ax_hist.set_xlabel("mean radius (radius_x + radius_y) / 2 (px)")
    ax_hist.set_ylabel("number of frames")
    ax_hist.set_title("1D size distribution per cluster")
    ax_hist.grid(alpha=0.3)

    fig.suptitle(f"Lens-size structure of the cropping annotations "
                 f"({len(df)} frames, k={k})", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ann-csv", default=DEFAULT_ANN_CSV,
                    help="cropping annotation CSV with radius_x/radius_y columns")
    ap.add_argument("--out-dir", default="monai_preproc/results/lens_clusters")
    ap.add_argument("--k", type=int, default=4, help="number of size clusters")
    ap.add_argument("--seed", type=int, default=0, help="k-means seed (reproducibility)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.ann_csv)
    df, centers = cluster_annotations(df, args.k, seed=args.seed)

    out_csv = out_dir / "lens_clusters.csv"
    df.to_csv(out_csv, index=False)

    out_png = out_dir / "lens_clusters.png"
    plot_clusters(df, centers, out_png)

    print(f"{len(df)} annotations, k={args.k} clusters")
    for c in range(args.k):
        sub = df[df["cluster"] == c]
        print(f"  cluster {c}: n={len(sub):3d}  r_mean {sub['r_mean'].min():.0f}-"
              f"{sub['r_mean'].max():.0f}px  center=({centers[c][0]:.0f}, {centers[c][1]:.0f})")
    print(f"wrote {out_png}")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
