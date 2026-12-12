"""Aggregate lens_swap_train results: bar chart over the 5 folds + summary CSV.

Reads results/metrics_best_checkpoints.csv (one row per model x mode x fold,
e.g. 20 rows = 4 configs x 5 folds) and writes into the same results folder:
  metrics_barplot.png   grouped bars: x = fold (split), one bar group per
                        config (model x mode), y = --metric; right panel: mean +/- std
                        over the folds per config
  metrics_summary.csv   one row per config: mean/std/min/max of the metric over folds

    python -u -m lens_swap_train.aggregate
    python -u -m lens_swap_train.aggregate --metric val_dice --csv lens_swap_train/results/metrics_best_checkpoints.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from monai_preproc.lens_clusters import cluster_colors

RESULTS_DIR = Path(__file__).resolve().parent / "results"
METRICS = ["val_iou", "val_dice", "val_acc", "val_pr_auc", "val_roc_auc"]


def plot_bars(df, metric, out_png):
    df = df.copy()
    df = df.dropna(subset=[metric])
    label = df["model"] + " / " + df["mode"]
    if "stage" in df.columns:
        label = df["stage"] + " " + label
    df["config"] = label
    configs = sorted(df["config"].unique())
    folds = sorted(df["fold"].unique())
    colors = cluster_colors(len(configs))

    fig, (ax_bars, ax_sum) = plt.subplots(1, 2, figsize=(14, 5.5),
                                          gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(folds))
    w = 0.8 / len(configs)
    for i, cfg in enumerate(configs):
        sub = df[df["config"] == cfg].set_index("fold").reindex(folds)
        ax_bars.bar(x + i * w, sub[metric], width=w, label=cfg, color=colors[i],
                    edgecolor="black", linewidth=0.5)
    ax_bars.set_xticks(x + 0.4 - w / 2)
    ax_bars.set_xticklabels([f"fold {f}" for f in folds])
    ax_bars.set_ylabel(metric)
    ax_bars.set_title(f"{metric} per fold (val split)")
    ax_bars.legend(fontsize=9)
    ax_bars.grid(axis="y", alpha=0.3)

    means = [df[df["config"] == c][metric].mean() for c in configs]
    stds = [df[df["config"] == c][metric].std(ddof=0) for c in configs]
    ax_sum.barh(np.arange(len(configs)), means, xerr=stds, color=colors,
                edgecolor="black", linewidth=0.5)
    ax_sum.set_yticks(np.arange(len(configs)))
    ax_sum.set_yticklabels(configs, fontsize=9)
    ax_sum.invert_yaxis()
    ax_sum.set_xlabel(f"{metric} (mean +/- std over {len(folds)} folds)")
    ax_sum.set_title("overall")
    ax_sum.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Lens-swap experiment: {metric} over the folds", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=str, default=str(RESULTS_DIR / "metrics_best_checkpoints.csv"))
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    ap.add_argument("--metric", type=str, default="val_iou", choices=METRICS)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv)
    if not csv_path.exists():
        for sub in ("seg", "cls"):
            if (RESULTS_DIR / sub / csv_path.name).exists():
                csv_path = RESULTS_DIR / sub / csv_path.name
                break
    df = pd.read_csv(csv_path)
    if "stage" in df.columns and "model" not in df.columns:
        raise SystemExit(f"no model column in {csv_path}")
    label = df["model"] + " / " + df["mode"]
    if "stage" in df.columns:
        label = df["stage"] + " " + label
    df["config"] = label
    df = df.dropna(subset=[args.metric])

    summary = (df.groupby("config")[args.metric]
               .agg(["mean", "std", "min", "max", "count"])
               .reset_index()
               .rename(columns={"count": "n_folds"}))
    summary_csv = out_dir / "metrics_summary.csv"
    summary.to_csv(summary_csv, index=False)

    out_png = out_dir / f"metrics_barplot_{args.metric}.png"
    plot_bars(df, args.metric, out_png)

    print(f"{len(df)} rows, {df['config'].nunique()} configs, "
          f"{df['fold'].nunique()} folds, metric={args.metric}")
    print(summary.to_string(index=False))
    print(f"wrote {out_png}")
    print(f"wrote {summary_csv}")


if __name__ == "__main__":
    main()
