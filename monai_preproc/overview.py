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

    python -u -m monai_preproc.overview --sweep_dir results/monai_sweep_full5
    # or: SWEEP_DIR=results/monai_sweep_full5 sbatch scripts/monai_overview.sh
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

from .eval_cc import fit_ellipse_on_cc, largest_cc_mask
from .sweep import pareto_front


def measure_postproc_ms(img_size, iters=30, seed=0):
    """Wall-clock ms/frame for largest-CC + ellipse-fit post-processing on a
    representative blob mask at img_size (CPU, as in extraction)."""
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


def build_overview(sweep_csv, postproc_csv=None):
    sweep_df = pd.read_csv(sweep_csv)
    df = sweep_df[sweep_df["stage"] == "seg"].copy()
    if postproc_csv is not None and Path(postproc_csv).exists():
        pp = pd.read_csv(postproc_csv)
        df = df.merge(pp[["config", "iou_normal", "iou_cc", "iou_ellipse"]], on="config", how="left")
    else:
        df["iou_normal"] = df["perf"]
        df["iou_cc"] = df["perf"]
        df["iou_ellipse"] = df["perf"]
    postproc_cache = {}
    post_ms, total_ms = [], []
    for _, r in df.iterrows():
        s = int(r["img_size"])
        if s not in postproc_cache:
            postproc_cache[s] = measure_postproc_ms(s)
        post_ms.append(postproc_cache[s])
        total_ms.append(float(r["latency_ms"]) + postproc_cache[s])
    df["postproc_ms"] = post_ms
    df["latency_total_ms"] = total_ms
    return df


def plot_overview(df, out_path):
    """Clean overview: normal eval as faint background, largest-CC as the main
    arch-colored points, ellipse-fit as green rings on the same points, dashed
    Pareto front on the CC series, and text labels only on Pareto configs."""
    df = df.sort_values("latency_total_ms").reset_index(drop=True)
    is_pp = df["config"].str.startswith("unetpp_")
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.scatter(df["latency_ms"], df["iou_normal"], c="#C8C8C8", s=36, alpha=0.55,
               label="normal eval (model latency only)", zorder=2)
    for color, mask, label in (("#4C72B0", ~is_pp, "UNet + largest-CC"),
                               ("#DD8452", is_pp, "UNet++ + largest-CC")):
        sub = df[mask]
        ax.scatter(sub["latency_total_ms"], sub["iou_cc"], s=60 + 6 * sub["params"] / 1e6,
                   c=color, alpha=0.9, edgecolor="black", linewidth=0.6,
                   label=label + " (total runtime)", zorder=4)
    ax.scatter(df["latency_total_ms"], df["iou_ellipse"], facecolor="none", edgecolor="#2E8B57",
               s=110, lw=1.7, label="+ ellipse fit on CC", zorder=5)
    cc = df[["config", "iou_cc", "latency_total_ms"]].rename(
        columns={"iou_cc": "perf", "latency_total_ms": "cost"})
    idx = pareto_front(cc.to_dict("records"), "perf", "cost", maximize=True)
    front = cc.loc[idx].sort_values("cost")
    ax.plot(front["cost"], front["perf"], "--", color="black", lw=1.4, zorder=3)
    ax.scatter(front["cost"], front["perf"], facecolor="none", edgecolor="black",
               s=170, lw=1.7, zorder=6, label="Pareto front (CC, total runtime)")
    for _, r in front.iterrows():
        ax.annotate(r["config"], (r["cost"], r["perf"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("runtime per frame (ms) = model latency + measured CC/ellipse postproc")
    ax.set_ylabel("micro IoU (mean over 5 val folds)")
    ax.set_title("MONAI seg sweep (full 5-fold): quality with CC post-processing vs total runtime",
                 fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep_dir", type=str, default="results/monai_sweep_full5")
    parser.add_argument("--sweep_csv", type=str, default=None, help="default: <sweep_dir>/sweep_results.csv")
    parser.add_argument("--postproc_csv", type=str, default=None,
                        help="default: <sweep_dir>/sweep_results_postproc.csv (falls back to perf if missing)")
    parser.add_argument("--out_csv", type=str, default=None, help="default: <sweep_dir>/overview_cc.csv")
    parser.add_argument("--out_png", type=str, default=None, help="default: <sweep_dir>/overview_cc.png")
    args = parser.parse_args(argv)

    sweep_dir = Path(args.sweep_dir)
    sweep_csv = Path(args.sweep_csv) if args.sweep_csv else sweep_dir / "sweep_results.csv"
    postproc_csv = Path(args.postproc_csv) if args.postproc_csv else sweep_dir / "sweep_results_postproc.csv"
    out_csv = Path(args.out_csv) if args.out_csv else sweep_dir / "overview_cc.csv"
    out_png = Path(args.out_png) if args.out_png else sweep_dir / "overview_cc.png"

    df = build_overview(sweep_csv, postproc_csv)
    df.to_csv(out_csv, index=False)
    plot_overview(df, out_png)
    print(df[["config", "latency_ms", "postproc_ms", "latency_total_ms", "iou_normal", "iou_cc", "iou_ellipse"]]
          .sort_values("latency_total_ms").to_string(index=False))
    print(f"wrote {out_csv} and {out_png}")
    return df


if __name__ == "__main__":
    main()
