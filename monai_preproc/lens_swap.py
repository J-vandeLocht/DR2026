"""Visualize the lens-swap augmentation: warp one frame's lens onto another frame.

Motivation (see monai_preproc.lens_clusters): lenses are nearly circular and fall
into size clusters, so we can augment training by pasting frame B's lens region
into frame A, warped to A's ellipse. This script shows, for each cluster, 5
example pairs as rows: k rows x 10 columns (5 pairs of GT | artificial), with
narrow spacer columns separating the 5 pairs.

The swap itself lives in `swap_lens()` so the training pipeline can reuse it:
an axis-aligned affine maps B's ellipse exactly onto A's ellipse
(scale rx_A/rx_B, ry_A/ry_B + translation of the centers), warps B's image and
its ellipse mask with cv2.warpAffine, and composites with a feathered mask.
The new GT annotation is A's ellipse (the pasted lens is warped to fit it).
Because annotations often have the ellipse extending beyond the frame, warped
pixels whose source lies outside the donor frame (black after the warp) are
first filled with the mean color of the donor's in-frame lens pixels.

Frames are read from --img_dir (default cropping/frames_to_annotate_larger, the
same dir the seg stage uses). Frames missing on disk fall back to a synthetic
fundus-like render of their annotation (dark background, bright disk, vessel
strokes), so the figure is reproducible without the Paxos data.

Outputs (written to --out_dir, default monai_preproc/results/lens_swap):
  lens_swap.png        -- k rows x (5 x [GT | artificial]) grid
  lens_swap_pairs.csv  -- which frame pairs were swapped, per cluster

    python -u -m monai_preproc.lens_swap
    python -u -m monai_preproc.lens_swap --k 4 --examples 5 --img-dir /path/to/frames
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .lens_clusters import DEFAULT_ANN_CSV, cluster_annotations

# Frames on disk are SQUARE 1920x1920 PNGs: the raw 1080x1920 (WxH) video frames
# are padded with pure black by cropping.sample_frames.pad_to_square, i.e.
# side=1920, x_off=(1920-1080)//2=420, y_off=0 -- the real frame occupies the
# central 1080-wide column strip, the rest is padding. The annotation CSV
# coordinates are already in this square space (annotation_app_video saves coords
# relative to the square PNG). PNG is lossless, so the padding is exactly 0.
RAW_W, RAW_H = 1080, 1920          # raw video frame, width x height
FRAME_H = FRAME_W = 1920           # square padded frame on disk
X_OFF = (FRAME_W - RAW_W) // 2     # 420, as in pad_to_square
Y_OFF = (FRAME_H - RAW_H) // 2     # 0


def synthetic_frame(row, seed=0):
    """Fundus-like render of one annotation row (fallback when the real frame is
    not on disk): dark noisy background, bright disk at (center, radii) with a
    radial falloff, a few dark vessel strokes and an optic-disc blob."""
    rng = np.random.RandomState(seed)
    img = np.zeros((FRAME_H, FRAME_W, 3))  # pure black padding, like the real PNGs
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W]
    cx, cy = row["center_x"], row["center_y"]
    rx, ry = row["radius_x"], row["radius_y"]
    e = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)  # <=1 inside ellipse
    inside = e <= 1.0
    falloff = np.clip(1 - 0.55 * e, 0, 1)
    img[inside] += (150 * falloff[inside])[:, None]
    img[inside] += rng.normal(0, 7, (inside.sum(), 3))
    for _ in range(7):  # vessel strokes
        x, y = cx + rng.uniform(-0.7, 0.7) * rx, cy + rng.uniform(-0.7, 0.7) * ry
        for _ in range(40):
            cv2.circle(img, (int(x), int(y)), rng.randint(1, 3), (40, 30, 30), -1)
            x += rng.uniform(-6, 6)
            y += rng.uniform(-6, 6)
    cv2.circle(img, (int(cx + 0.35 * rx), int(cy - 0.1 * ry)), int(0.12 * rx),
               (230, 200, 190), -1)  # optic disc
    img = np.clip(img, 0, 255)
    img[:, :X_OFF] = 0             # black padding outside the raw frame,
    img[:, X_OFF + RAW_W:] = 0     # like pad_to_square produces
    return img.astype(np.uint8)


def load_frame(img_dir, row, seed=0):
    """Real frame from img_dir if present, else the synthetic fallback."""
    path = Path(img_dir) / row["filename"]
    img = cv2.imread(str(path)) if path.exists() else None
    if img is None:
        img = cv2.cvtColor(synthetic_frame(row, seed), cv2.COLOR_RGB2BGR)
    else:
        img = cv2.resize(img, (FRAME_W, FRAME_H))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def ellipse_mask(row, shape=(FRAME_H, FRAME_W)):
    mask = np.zeros(shape, dtype=np.float32)
    cv2.ellipse(mask, (int(row["center_x"]), int(row["center_y"])),
                (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, 1.0, -1)
    return mask


def swap_lens(img_a, row_a, img_b, row_b):
    """Paste B's lens region into A, warped to A's ellipse. Returns the composite
    image (uint8 RGB). The matching new GT mask is ellipse_mask(row_a).

    Annotations often have the ellipse extending beyond the square frame, so
    parts of the source lens do not exist and the warp would fill them black.
    Since the frames are lossless PNGs, background is exactly 0, so we detect
    those black outlier pixels (threshold 0) inside the warped lens -- including
    the feathered rim, i.e. exactly the places where the warp needs information
    from outside the image -- and replace them with the mean color of B's
    actual non-black lens pixels. Afterwards the padding outside the raw
    1080x1920 frame strip is set back to black."""
    sx = row_a["radius_x"] / row_b["radius_x"]
    sy = row_a["radius_y"] / row_b["radius_y"]
    m = np.array([[sx, 0, row_a["center_x"] - sx * row_b["center_x"]],
                  [0, sy, row_a["center_y"] - sy * row_b["center_y"]]], dtype=np.float64)
    warped_b = cv2.warpAffine(img_b, m, (FRAME_W, FRAME_H))
    warped_mask = cv2.warpAffine(ellipse_mask(row_b), m, (FRAME_W, FRAME_H))
    warped_mask = cv2.GaussianBlur(warped_mask, (0, 0), 3)  # feathered edge
    lens_px = img_b[ellipse_mask(row_b) > 0]
    lens_px = lens_px[lens_px.max(axis=1) > 0]  # non-black lens pixels only
    mean_color = lens_px.mean(axis=0) if len(lens_px) else img_b.reshape(-1, 3).mean(axis=0)
    outlier = (warped_mask > 0) & (warped_b.max(axis=2) == 0)  # black, threshold 0
    warped_b[outlier] = mean_color
    out = img_a.astype(np.float32) * (1 - warped_mask[..., None]) \
        + warped_b.astype(np.float32) * warped_mask[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[:, :X_OFF] = 0             # padding outside the raw 1080x1920 strip
    out[:, X_OFF + RAW_W:] = 0     # is black again in the square frame
    return out


def pick_pairs(cluster_df, n_examples, seed=0):
    """(A, B) pairs within one cluster. Small groups (n <= 2*n_examples): cycle
    through the frames (i paired with i+1) so every frame is shown, even a lone
    frame (paired with itself). Larger groups: pair extremes (smallest with
    largest, ...) so the warp is as visible as possible."""
    sub = cluster_df.sort_values("r_mean").reset_index(drop=True)
    n = len(sub)
    if n == 0:
        return []
    if n <= 2 * n_examples:
        return [(sub.iloc[i], sub.iloc[(i + 1) % n]) for i in range(min(n_examples, n))]
    count = min(n_examples, n // 2)
    return [(sub.iloc[i], sub.iloc[n - 1 - i]) for i in range(count)]


def draw_ellipse(img, row, color, thickness=4):
    out = img.copy()
    cv2.ellipse(out, (int(row["center_x"]), int(row["center_y"])),
                (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, color, thickness)
    return out


def scaled_row(row, scale):
    """Annotation row scaled to a downscaled image."""
    r = row.copy()
    for col in ("center_x", "center_y", "radius_x", "radius_y"):
        r[col] = r[col] * scale
    return r


def plot_swaps(rows, out_png, disp_h=400, dpi=200):
    """rows: list of (cluster_label, [(img_a, row_a, img_b, row_b), ...]).
    Grid: one row per cluster, up to 5 pairs x 2 images (GT | swap) with narrow
    spacer columns between pairs. Rows with fewer pairs simply show fewer
    panels; every frame of a small cluster is shown."""
    k = len(rows)
    n_pairs = max(len(r[1]) for r in rows)
    ratios = []
    for p in range(n_pairs):
        ratios += [1, 1]
        if p < n_pairs - 1:
            ratios.append(0.45)  # wide gap BETWEEN pairs
    spec = plt.matplotlib.gridspec.GridSpec(k, len(ratios), width_ratios=ratios,
                                            wspace=0.005, hspace=0.18)  # GT|swap nearly touching
    # square 1920x1920 frames: give each panel box the same (square) aspect
    fig_w = 1.02 * len(ratios) + 1.6
    fig_h = k * (fig_w - 1.6) / len(ratios) + 0.9
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle("Lens-swap augmentation: per size cluster, GT frame (green) vs frame with "
                 "another cluster-mate's lens warped in (red)",
                 fontsize=12, fontweight="bold", y=0.995)
    scale = disp_h / FRAME_H
    disp_w = int(FRAME_W * scale)
    row_anchor = []
    for r, (label, pairs) in enumerate(rows):
        for p in range(n_pairs):
            for j in range(2):
                ci = 3 * p + j  # 2 image cols + 1 spacer per pair
                ax = fig.add_subplot(spec[r, ci])
                ax.axis("off")
                if p == 0 and j == 0:
                    row_anchor.append(ax)
                if p < len(pairs):
                    img_a, row_a, img_b, row_b = pairs[p]
                    edge = (0.1, 0.75, 0.1) if j == 0 else (0.9, 0.15, 0.15)
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                               fill=False, edgecolor=edge, lw=2.5,
                                               zorder=10))
                    if j == 0:
                        small = cv2.resize(img_a, (disp_w, disp_h))
                        ax.imshow(draw_ellipse(small, scaled_row(row_a, scale),
                                               (0, 255, 0), thickness=3))
                        if r == 0:
                            ax.set_title("GT", fontsize=10, fontweight="bold")
                    else:
                        art = swap_lens(img_a, row_a, img_b, row_b)
                        small = cv2.resize(art, (disp_w, disp_h))
                        ax.imshow(draw_ellipse(small, scaled_row(row_a, scale),
                                               (255, 40, 40), thickness=3))
                        if r == 0:
                            ax.set_title("swap", fontsize=10, fontweight="bold")
    # anchor each row label to its first panel's axes so labels always align
    # with the frames, independent of suptitle/tight-bbox shifts
    fig.canvas.draw()
    for r, (label, pairs) in enumerate(rows):
        pos = row_anchor[r].get_position()
        fig.text(0.004, pos.y0 + pos.height / 2, label, ha="left", va="center",
                 fontsize=10, fontweight="bold")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ann-csv", default=DEFAULT_ANN_CSV)
    ap.add_argument("--img-dir", default="cropping/frames_to_annotate_larger",
                    help="dir with the real frames; missing files fall back to "
                         "synthetic renders of their annotation")
    ap.add_argument("--out-dir", default="monai_preproc/results/lens_swap")
    ap.add_argument("--k", type=int, default=4, help="number of size clusters")
    ap.add_argument("--examples", type=int, default=5, help="pairs per cluster")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.ann_csv)
    df, centers = cluster_annotations(df, args.k, seed=args.seed)

    rows, pair_records = [], []
    n_synthetic = 0
    for c in range(args.k):
        sub = df[df["cluster"] == c]
        pairs = pick_pairs(sub, args.examples, seed=args.seed)
        label = (f"cluster {c} (n={len(sub)})\n{sub['r_mean'].min():.0f}-"
                 f"{sub['r_mean'].max():.0f}px")
        imgs = []
        for row_a, row_b in pairs:
            seed = abs(hash((row_a["filename"], row_b["filename"]))) % (2**31)
            img_a = load_frame(args.img_dir, row_a, seed)
            img_b = load_frame(args.img_dir, row_b, seed + 1)
            if not (Path(args.img_dir) / row_a["filename"]).exists():
                n_synthetic += 1
            if not (Path(args.img_dir) / row_b["filename"]).exists():
                n_synthetic += 1
            imgs.append((img_a, row_a, img_b, row_b))
            pair_records.append({"cluster": c, "file_a": row_a["filename"],
                                 "file_b": row_b["filename"],
                                 "r_mean_a": row_a["r_mean"], "r_mean_b": row_b["r_mean"]})
        rows.append((label, imgs))

    out_png = out_dir / "lens_swap.png"
    plot_swaps(rows, out_png)
    pd.DataFrame(pair_records).to_csv(out_dir / "lens_swap_pairs.csv", index=False)

    print(f"{args.k} clusters x up to {args.examples} pairs; "
          f"{n_synthetic} frames rendered synthetically (not in {args.img_dir})")
    print(f"wrote {out_png}")
    print(f"wrote {out_dir / 'lens_swap_pairs.csv'}")


if __name__ == "__main__":
    main()
