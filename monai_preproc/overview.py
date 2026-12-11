"""Overview plot for a finished sweep: performance vs *total* runtime, with the
post-processing (largest-CC + ellipse fit) cost included.

Reads <sweep_dir>/sweep_results.csv (model latency_ms/params/perf from training)
and <sweep_dir>/sweep_results_postproc.csv (iou_normal / iou_cc / iou_ellipse from
monai_preproc.eval_cc), measures the actual CC+ellipse post-processing time per
frame at each config's input size (CPU, like extraction), and writes:
  <sweep_dir>/overview_cc.csv   -- merged table incl. postproc_ms, latency_total_ms
  <sweep_dir>/overview_cc.png   -- perf vs total runtime; three series (normal,
                                   largest-CC, ellipse), Pareto front on the CC
                                   series (what extraction actually uses)

    python -u -m monai_preproc.overview --sweep_dir monai_preproc/results/monai_sweep_full5
    # or: SWEEP_DIR=monai_preproc/results/monai_sweep_full5 sbatch scripts/monai_overview.sh
"""

import argparse
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .configs import GRIDS, load_grid
from .eval_cc import fit_ellipse_on_cc, largest_cc_mask
from .sweep import pareto_front


def measure_postproc_ms(img_size, iters=30, seed=0):
    """FALLBACK estimate: wall-clock ms/frame for largest-CC + ellipse-fit on a
    synthetic blob mask at img_size (CPU, as in extraction). Preferred source is
    the `postproc_ms` column that eval_cc measures on the REAL predicted masks."""
    rng = np.random.RandomState(seed)
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    r = int(0.4 * img_size)
    cv2.ellipse(mask, (img_size // 2, img_size // 2), (r, r), 0, 0, 360, 1, -1)
    # add a small satellite blob so CC has something to do
    cv2.circle(mask, (int(0.15 * img_size), int(0.15 * img_size)), max(2, r // 8), 1, -1)
    mask = (mask + (rng.rand(img_size, img_size) > 0.999).astype(np.uint8)) > 0
    mask = mask.astype(np.uint8)
    for _ in range(3):  # warmup
        largest_cc_mask(mask)
        fit_ellipse_on_cc(mask)
    t0 = time.perf_counter()
    for _ in range(iters):
        cc = largest_cc_mask(mask)
        fit_ellipse_on_cc(cc)
    return (time.perf_counter() - t0) / iters * 1000.0


def build_overview(sweep_csv, postproc_csv=None, preset="arch", include_unknown=False):
    sweep_df = pd.read_csv(sweep_csv)
    df = sweep_df[sweep_df["stage"] == "seg"].copy()
    grid = load_grid(None, preset=preset)
    df["in_grid"] = df["config"].isin(grid)
    if not include_unknown:
        df = df[df["in_grid"]].copy()  # drop rows not in the selected grid (e.g. reference configs)
    measured = None
    if postproc_csv is not None and Path(postproc_csv).exists():
        pp = pd.read_csv(postproc_csv)
        df = df.merge(pp[["config", "iou_normal", "iou_cc", "iou_ellipse"]], on="config", how="left")
        if "postproc_ms" in pp.columns:  # measured on real predictions by eval_cc
            measured = pp[["config", "postproc_ms"]].rename(columns={"postproc_ms": "postproc_ms_measured"})
            df = df.merge(measured, on="config", how="left")
    else:
        df["iou_normal"] = df["perf"]
        df["iou_cc"] = df["perf"]
        df["iou_ellipse"] = df["perf"]
    postproc_cache = {}
    post_ms, total_ms = [], []
    for _, r in df.iterrows():
        if measured is not None and pd.notna(r.get("postproc_ms_measured")):
            ms = float(r["postproc_ms_measured"])  # measured on real predicted masks
        else:
            s = int(r["img_size"])
            if s not in postproc_cache:
                postproc_cache[s] = measure_postproc_ms(s)  # synthetic fallback only
            ms = postproc_cache[s]
        post_ms.append(ms)
        total_ms.append(float(r["latency_ms"]) + ms)
    df["postproc_ms"] = post_ms
    df["latency_total_ms"] = total_ms
    return df


def plot_overview(df, out_path):
    """Overview: one distinct color per config; marker shape carries the variant
    (filled circle = largest-CC at total runtime, ring = ellipse fit on CC at the
    same runtime, faint grey dot = normal eval at model-only latency). Dashed
    black Pareto front on the CC series; every config labeled in its own color."""
    from matplotlib.lines import Line2D

    df = df.sort_values("latency_total_ms").reset_index(drop=True)
    grid_df = df[df["in_grid"]]
    unk_df = df[~df["in_grid"]]
    configs = list(grid_df["config"])
    n = len(configs)
    cmap = plt.get_cmap("tab20") if n <= 20 else plt.get_cmap("hsv")
    colors = {c: (cmap(i % 20) if n <= 20 else cmap(i / max(1, n - 1))) for i, c in enumerate(configs)}

    fig, ax = plt.subplots(figsize=(11, 6.8))
    for _, r in grid_df.iterrows():
        c = colors[r["config"]]
        ax.scatter(r["latency_ms"], r["iou_normal"], s=22, c=[c], alpha=0.9, zorder=3)
        ax.scatter(r["latency_total_ms"], r["iou_cc"], s=60 + 6 * r["params"] / 1e6,
                   c=[c], edgecolor="black", linewidth=0.6, zorder=4)
        ax.scatter(r["latency_total_ms"], r["iou_ellipse"], facecolor="none", edgecolor=c,
                   s=125, lw=1.8, zorder=5)
    if len(unk_df):
        ax.scatter(unk_df["latency_total_ms"], unk_df["iou_cc"], marker="*", s=220, c="black", zorder=6)
    cc = df[["iou_cc", "latency_total_ms"]].rename(columns={"iou_cc": "perf", "latency_total_ms": "cost"})
    idx = pareto_front(cc.to_dict("records"), "perf", "cost", maximize=True)
    front = cc.loc[idx].sort_values("cost")
    ax.plot(front["cost"], front["perf"], "--", color="black", lw=1.4, zorder=3)
    ax.scatter(front["cost"], front["perf"], facecolor="none", edgecolor="black",
               s=190, lw=1.8, zorder=6)
    # legend 1 (inside): what the markers mean
    handles = [Line2D([], [], marker="o", linestyle="", color="w", markerfacecolor="#666666",
                      markersize=5, label="normal eval (model latency only)"),
               Line2D([], [], marker="o", linestyle="", color="w", markerfacecolor="#666666",
                      markeredgecolor="black", markersize=9, label="largest-CC (total runtime)"),
               Line2D([], [], marker="o", linestyle="", color="w", markerfacecolor="none",
                      markeredgecolor="#666666", markersize=10, label="+ ellipse fit on CC"),
               Line2D([], [], color="black", linestyle="--", label="Pareto front (CC, total runtime)")]
    if len(unk_df):
        handles.append(Line2D([], [], marker="*", linestyle="", color="black", markersize=13,
                              label="reference (not in grid)"))
    leg1 = ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.add_artist(leg1)  # keep legend 1 when adding legend 2
    # legend 2 (outside right): which color is which config
    cfg_handles = [Line2D([], [], marker="o", linestyle="", color="w", markerfacecolor=colors[c],
                          markeredgecolor="black", markersize=8, label=c) for c in configs]
    if len(unk_df):
        cfg_handles += [Line2D([], [], marker="*", linestyle="", color="black", markersize=12,
                               label=c) for c in unk_df["config"]]
    ax.legend(handles=cfg_handles, frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), title="config", title_fontsize=9,
              ncol=1 if len(cfg_handles) <= 15 else 2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("runtime per frame (ms) = model latency + measured CC/ellipse postproc")
    ax.set_ylabel("micro IoU (mean over 5 val folds)")
    ax.set_title("MONAI seg sweep (full 5-fold): quality with post-processing vs total runtime",
                 fontsize=12)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep_dir", type=str, default="monai_preproc/results/monai_sweep_full5")
    parser.add_argument("--sweep_csv", type=str, default=None, help="default: <sweep_dir>/sweep_results.csv")
    parser.add_argument("--postproc_csv", type=str, default=None,
                        help="default: <sweep_dir>/sweep_results_postproc.csv (falls back to perf if missing)")
    parser.add_argument("--out_csv", type=str, default=None, help="default: <sweep_dir>/overview_cc.csv")
    parser.add_argument("--out_png", type=str, default=None, help="default: <sweep_dir>/overview_cc.png")
    parser.add_argument("--preset", choices=sorted(GRIDS), default="arch",
                        help="only configs of this grid are plotted by default")
    parser.add_argument("--include_unknown", action="store_true",
                        help="also plot sweep_results rows whose config is not in the grid "
                             "(e.g. manually added reference models) as black stars")
    args = parser.parse_args(argv)

    sweep_dir = Path(args.sweep_dir)
    sweep_csv = Path(args.sweep_csv) if args.sweep_csv else sweep_dir / "sweep_results.csv"
    postproc_csv = Path(args.postproc_csv) if args.postproc_csv else sweep_dir / "sweep_results_postproc.csv"
    out_csv = Path(args.out_csv) if args.out_csv else sweep_dir / "overview_cc.csv"
    out_png = Path(args.out_png) if args.out_png else sweep_dir / "overview_cc.png"

    df = build_overview(sweep_csv, postproc_csv, preset=args.preset, include_unknown=args.include_unknown)
    df.to_csv(out_csv, index=False)
    plot_overview(df, out_png)
    print(df[["config", "latency_ms", "postproc_ms", "latency_total_ms", "iou_normal", "iou_cc", "iou_ellipse"]]
          .sort_values("latency_total_ms").to_string(index=False))
    print(f"wrote {out_csv} and {out_png}")
    return df


if __name__ == "__main__":
    main()
