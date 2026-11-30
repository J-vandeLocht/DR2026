"""Architecture search sweep over the informative-frame selection configs.

For every config in the selected grid (--preset arch, optionally extended by --grid
JSON; default ARCH_GRID in configs.py -- a few configs covering the landscape, with
both unet and unetpp): train the folds (unless --no-train and checkpoints already
exist) into <out_dir>/models/<config>/, evaluate each fold's checkpoint on its own
val rows (never trained on them), measure cost (params / FLOPs / latency), and write:

  sweep_results.csv   one row per config: arch, encoder, img_size, cost, mean/std PR-AUC
                      (the selection metric) and mean ROC-AUC/F1/acc over the folds
  fold_metrics.csv    one row per (config, fold) with all per-fold metrics
  overview.png        one bar per config (mean PR-AUC, points = the fold values),
                      colored by arch (unet blue, unetpp orange, efficientnet grey)

    python -u -m informative_frames.sweep --out_dir results/classify_sweep [--preset arch] \
        [--grid my_grid.json] [--only unetpp_b4_512,unet_b4_512] [--folds 0 1 2 3 4] [--epochs 10]
    python -u -m informative_frames.sweep --plot_only results/classify_sweep/sweep_results.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .classify_frames import train_fold
from .configs import GRIDS, load_grid
from .evaluate_classification import evaluate_fold
from .models import find_fold_checkpoint, load_selector, measure_cost

ARCH_COLORS = {"unet": "#4C72B0", "unetpp": "#DD8452", "efficientnet": "#999999"}


def plot_overview(results, fold_metrics, out_path):
    """One bar per config: mean PR-AUC over the folds (error bar = std), black points
    = the individual fold values, bar color = arch."""
    results = results.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(results)), 6.5))
    x = range(len(results))
    colors = [ARCH_COLORS.get(a, "#555555") for a in results["arch"]]
    ax.bar(x, results["pr_auc_mean"], yerr=results["pr_auc_std"].fillna(0), capsize=5,
           color=colors, alpha=0.85, edgecolor="black")
    if fold_metrics is not None and not fold_metrics.empty:
        fm = fold_metrics.merge(results[["config"]], on="config")
        for xi, (_, r) in zip(x, results.iterrows()):
            vals = fm[fm["config"] == r["config"]]["pr_auc"].to_numpy(dtype=float)
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) else []
            ax.scatter(xi + jitter, vals, color="black", zorder=5, s=30)
            for xj, v in zip(xi + jitter, vals):
                ax.annotate(f"{v:.3f}", (xj, v), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=9)
    for xi, (_, r) in zip(x, results.iterrows()):
        ax.annotate(f"{r['pr_auc_mean']:.3f}", (xi, r["pr_auc_mean"]), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(results["config"], rotation=20, ha="right", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("PR-AUC (mean over val folds)")
    ax.set_title("Informative-frame selection architecture search -- fold-i model on fold-i val "
                 "(never trained on it)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ARCH_COLORS.values()]
    ax.legend(handles, ARCH_COLORS.keys(), title="arch", loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def run_sweep(grid, out_dir, folds, epochs=None, train=True, img_base="data/informative_frames",
              split_dir="informative_frames", num_workers=4, device=None, pretrained=True, log=print):
    """Run every grid config over the folds; returns the per-config results DataFrame."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "sweep_results.csv"
    folds_path = out_dir / "fold_metrics.csv"
    rows, fold_rows = [], []
    for name, cfg in grid.items():
        log(f"=== config {name} (arch={cfg.arch}, encoder={cfg.encoder_name}, img_size={cfg.img_size}) ===")
        models_dir = out_dir / "models" / name
        if train:
            for fold in folds:
                train_fold(cfg, fold, img_base, split_dir, models_dir, epochs=epochs,
                           num_workers=num_workers, device=device, pretrained=pretrained, log=log)
        fold_summaries = []
        for fold in folds:
            try:
                m, _ = evaluate_fold(cfg, fold, models_dir, img_base, split_dir,
                                     batch_size=cfg.batch_size, num_workers=num_workers,
                                     device=device, log=log)
            except (RuntimeError, FileNotFoundError) as e:
                log(f"WARNING: evaluation failed for {name} fold {fold}: {e}")
                continue
            fold_summaries.append(m)
            fold_rows.append({"config": name, **m})
        if not fold_summaries:
            log(f"WARNING: no fold evaluated for {name} -- config skipped")
            continue
        summary = pd.DataFrame(fold_summaries)
        model = load_selector(find_fold_checkpoint(models_dir, folds[0]), device, cfg=cfg)
        cost = measure_cost(model, cfg.img_size, device, batch_size=1)
        rows.append({
            "config": name, "arch": cfg.arch, "encoder_name": cfg.encoder_name,
            "img_size": cfg.img_size, "n_folds": len(fold_summaries),
            "params": cost["params"], "flops": cost["flops"], "latency_ms": cost["latency_ms"],
            "pr_auc_mean": float(summary["pr_auc"].mean()), "pr_auc_std": float(summary["pr_auc"].std()),
            "roc_auc_mean": float(summary["roc_auc"].mean()), "f1_mean": float(summary["f1"].mean()),
            "acc_mean": float(summary["acc"].mean()),
        })
        pd.DataFrame(rows).to_csv(results_path, index=False)
        pd.DataFrame(fold_rows).to_csv(folds_path, index=False)
        log(f"wrote {results_path} ({len(rows)} rows so far)")
    df = pd.DataFrame(rows)
    if not df.empty:
        fold_df = pd.DataFrame(fold_rows)
        plot_path = plot_overview(df, fold_df, out_dir / "overview.png")
        log(f"wrote {plot_path}")
        best = df.sort_values("pr_auc_mean", ascending=False).iloc[0]
        log(f"best config: {best['config']} (arch={best['arch']}, PR-AUC {best['pr_auc_mean']:.4f})")
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=str, default="results/classify_sweep")
    parser.add_argument("--preset", choices=sorted(GRIDS), default="arch",
                        help="Named config grid; 'arch' (default) is the small architecture search grid.")
    parser.add_argument("--grid", type=str, default=None, help="JSON file overriding/extending the preset grid.")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated config names to run.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-train", action="store_true", help="Only evaluate existing checkpoints.")
    parser.add_argument("--no-pretrained", action="store_true", help="Random-init encoders (no ImageNet weights).")
    parser.add_argument("--plot_only", type=str, default=None,
                        help="Skip training/eval: re-render overview.png from an existing sweep_results.csv.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_base", type=str, default="data/informative_frames")
    parser.add_argument("--split_dir", type=str, default="informative_frames")
    args = parser.parse_args(argv)

    if args.plot_only:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(args.plot_only)
        folds_path = Path(args.plot_only).parent / "fold_metrics.csv"
        fold_df = pd.read_csv(folds_path) if folds_path.exists() else None
        plot_overview(df, fold_df, out_dir / "overview.png")
        print(df.to_string(index=False))
        return df

    grid = load_grid(args.grid, preset=args.preset)
    if args.only:
        names = [n.strip() for n in args.only.split(",")]
        grid = {n: grid[n] for n in names if n in grid}
        missing = [n for n in names if n not in grid]
        if missing:
            raise SystemExit(f"unknown config(s) {missing}; available: {sorted(grid)}")
    return run_sweep(grid, args.out_dir, args.folds, epochs=args.epochs,
                     train=not args.no_train, img_base=args.img_base, split_dir=args.split_dir,
                     num_workers=args.num_workers, pretrained=not args.no_pretrained)


if __name__ == "__main__":
    main()
