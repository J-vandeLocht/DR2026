"""Cost/performance sweep over the MONAI pre-processing configs (seg and/or cls stage).

Seg stage: for every config in the selected seg grid (--preset arch|default,
optionally extended by --grid JSON): train the folds (unless --no-train and
checkpoints already exist), evaluate on the leakage-free val folds, measure cost
(params / FLOPs / latency per frame), and write one row per config (stage="seg")
to <out_dir>/sweep_results.csv.

Cls stage (--cls): a grid search over the informative-frame classifier configs
(--cls_preset cls, optionally --cls_grid JSON / --cls_only ...), run on the frames
cropped by ONE seg config chosen with --seg_config (default unet_b1_768; any ARCH_GRID
entry works, including unetpp_* -- the per-fold sidecars pick the architecture).
The seg checkpoints are trained first if missing (unless --no-train), then
monai_preproc.crop_inf crops the raw informative frames with them (largest-CC +
ellipse-fit mask, square crop, each frame by its own val-fold model), each cls config
is trained over the folds and evaluated on its val folds, and one row per config
(stage="cls", perf = mean PR-AUC) is appended to the same sweep_results.csv.

At the end the Pareto-optimal configs per stage are written to
<out_dir>/pareto.csv and the overview plot (performance vs cost, one panel per
stage, Pareto front highlighted) to <out_dir>/overview.png.

    python -u -m monai_preproc.sweep --out_dir results/monai_sweep [--preset arch] [--folds 0 1]
    python -u -m monai_preproc.sweep --out_dir results/monai_sweep --cls \
        --seg_config unet_b1_768 [--cls_only cls_b4_512,cls_b1_384] [--folds 0 1]
    python -u -m monai_preproc.sweep --plot_only results/monai_sweep/sweep_results.csv

The default seg preset "arch" is a grid search over UNet ("flexunet") vs UNet++
("unetpp"), both with ImageNet-pretrained EfficientNet encoders, across
backbone x input-size combinations (configs.py ARCH_GRID). The default cls preset
"cls" is the analogous grid over the classifier (configs.py CLS_ARCH_GRID).
Use --folds 0 1 for a quick first pass and --folds 0 1 2 3 4 for the final full run.

Performance metric: mean micro IoU (seg) / mean PR-AUC (cls) over the val folds.
Cost metric: latency_ms per frame at the config's input size (falls back to
params if latency is unavailable), plus params and FLOPs.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .configs import CLS_GRIDS, GRIDS, load_cls_grid, load_grid
from .crop_inf import crop_inf_frames
from .train import train_cls, train_seg
from .evaluate import evaluate_cls, evaluate_seg


def pareto_front(rows, perf_key, cost_key, maximize=True):
    """Indices of rows not dominated in (cost, perf): a row is dominated if another
    row is at least as good in perf and strictly better in cost (or equal perf and
    lower cost)."""
    idx = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            better_perf = (b[perf_key] > a[perf_key]) if maximize else (b[perf_key] < a[perf_key])
            same_perf = b[perf_key] == a[perf_key]
            lower_cost = b[cost_key] < a[cost_key]
            if (better_perf and lower_cost) or (same_perf and lower_cost) or (better_perf and b[cost_key] == a[cost_key]):
                dominated = True
                break
        if not dominated:
            idx.append(i)
    return idx


def pareto_per_stage(df):
    """Pareto-optimal rows per stage (cost = latency_ms, falling back to params).

    Selection happens on each stage's subset, but the returned rows must keep
    their original df index: sub.index[...] maps Pareto positions back to the
    full frame, so df.loc[...] picks the right rows (reset_index here would
    misalign subset positions with full-frame rows).
    """
    idx = []
    for stage in df["stage"].unique():
        sub = df[df["stage"] == stage]
        records = [{"perf": r["perf"], "cost": c}
                   for r, c in zip(sub.to_dict("records"), sub["latency_ms"].fillna(sub["params"]))]
        idx.extend(sub.index[pareto_front(records, "perf", "cost")].tolist())
    return df.loc[idx].sort_values(["stage", "latency_ms"])


ARCH_COLORS = {"unetpp": "#DD8452", "flexunet": "#4C72B0", "unet": "#4C72B0",
               "efficientnet": "#55A868"}
STAGE_PERF_LABEL = {"seg": "micro IoU (mean over val folds)",
                    "cls": "PR-AUC (mean over val folds)"}


def _arch_color(arch):
    for key, color in ARCH_COLORS.items():
        if str(arch).startswith(key):
            return color
    return "#555555"


def plot_sweep_overview(df, pareto, out_path):
    """Overview plot: performance vs per-frame cost (time), one panel per stage
    present in df (seg, cls); Pareto-front configs highlighted and connected,
    marker size ~ params, color ~ architecture."""
    stages = [s for s in ("seg", "cls") if s in set(df["stage"])]
    fig, axes = plt.subplots(1, len(stages), figsize=(8 * len(stages), 6), squeeze=False)
    for ax, stage in zip(axes[0], stages):
        sub = df[df["stage"] == stage]
        cost = sub["latency_ms"].fillna(sub["params"])
        colors = [_arch_color(a) for a in sub["arch"]]
        ax.scatter(cost, sub["perf"], s=60 + 10 * sub["params"] / 1e6, c=colors, alpha=0.75,
                   edgecolor="black", zorder=3)
        for idx, r in sub.iterrows():
            ax.annotate(r["config"], (cost[idx], r["perf"]), textcoords="offset points",
                        xytext=(7, 5), fontsize=8)
        front = pareto[pareto["stage"] == stage].sort_values("latency_ms")
        if not front.empty:
            ax.plot(front["latency_ms"].fillna(front["params"]), front["perf"], "o-",
                    color="#DD8452", lw=2, ms=9, label="Pareto front", zorder=4)
        ax.set_xlabel("cost: latency_ms per frame (params if latency missing)")
        ax.set_ylabel(STAGE_PERF_LABEL.get(stage, "perf"))
        ax.set_title(f"{stage} stage: performance vs time")
        ax.grid(alpha=0.3)
        handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=l)
                   for l, c in [("UNet++ (unetpp)", "#DD8452"), ("UNet (flexunet/unet)", "#4C72B0"),
                                ("cls classifier (efficientnet)", "#55A868")]]
        ax.legend(handles=handles + [plt.Line2D([0], [0], color="#DD8452", lw=2, label="Pareto front")],
                  fontsize=8)
    fig.suptitle("MONAI pre-processing sweep overview (seg + cls): performance vs time")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def run_sweep(grid, out_dir, folds, epochs=None, train=True,
              ann_csv="cropping/annotations_cropping_2025.csv",
              splits_csv="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv",
              img_dir="cropping/frames_to_annotate_larger",
              num_workers=4, device=None, patience=None, log=print,
              cls_grid=None, seg_config="unet_b1_768", seg_preset="arch", seg_lookup_grid=None,
              info_split_csv="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv",
              info_img_dir="data/informative_frames/frames_raw_extract",
              cls_epochs=None, cls_patience=None):
    """Run the seg grid (if grid is not None) and/or the cls grid (if cls_grid is
    not None) over the given folds, evaluate on the val folds, and write
    sweep_results.csv / pareto.csv / overview.png to out_dir.

    The cls stage crops the raw informative frames with the seg checkpoints of
    seg_config (trained first if missing and train=True) via monai_preproc.crop_inf
    (largest-CC + ellipse-fit mask), then trains/evaluates every cls config on the
    crops. One row per config with stage="seg"/"cls"; perf = mean micro IoU (seg) /
    mean PR-AUC (cls)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "sweep_results.csv"
    rows = []

    def write_rows():
        pd.DataFrame(rows).to_csv(results_path, index=False)
        log(f"wrote {results_path} ({len(rows)} rows so far)")

    if grid:
        for name, cfg in grid.items():
            log(f"=== config {name} (seg: {cfg.seg_arch} / {cfg.seg_backbone} @ {cfg.seg_img_size}, pretrained={cfg.pretrained}) ===")
            seg_models_dir = out_dir / "models" / name / "seg"
            if train:
                for fold in folds:
                    train_seg(cfg, fold, ann_csv, splits_csv, img_dir, seg_models_dir,
                              epochs=epochs, patience=patience, num_workers=num_workers,
                              device=device, log=log)
            try:
                seg_summary = evaluate_seg(cfg, seg_models_dir, ann_csv, splits_csv, img_dir,
                                           out_dir / "eval" / name / "seg", n_splits=len(folds),
                                           num_workers=num_workers, device=device, log=log)
                rows.append({"config": name, "stage": "seg",
                             "perf": float(seg_summary["micro_iou"].mean()),
                             "params": int(seg_summary["params"].iloc[0]),
                             "flops": seg_summary["flops"].iloc[0],
                             "latency_ms": float(seg_summary["latency_ms"].iloc[0]),
                             "img_size": int(seg_summary["seg_img_size"].iloc[0]),
                             "arch": cfg.seg_arch})
            except (RuntimeError, FileNotFoundError) as e:
                log(f"WARNING: seg evaluation failed for {name}: {e}")
            write_rows()

    if cls_grid:
        seg_cfg = (seg_lookup_grid or load_grid(None, preset=seg_preset))[seg_config]
        log(f"=== cls stage: seg config for cropping = {seg_config} "
            f"({seg_cfg.seg_arch}/{seg_cfg.seg_backbone} @ {seg_cfg.seg_img_size}) ===")
        seg_models_dir = out_dir / "models" / seg_config / "seg"
        if train:
            missing = [f for f in folds
                       if not list(Path(seg_models_dir).glob(f"seg_fold_{f}*.pth"))]
            if missing:
                log(f"seg checkpoints for folds {missing} missing -- training seg config {seg_config} first")
                for fold in missing:
                    train_seg(seg_cfg, fold, ann_csv, splits_csv, img_dir, seg_models_dir,
                              epochs=epochs, patience=patience, num_workers=num_workers,
                              device=device, log=log)
        crops_dir = out_dir / "crops" / seg_config
        crop_inf_frames(seg_cfg, seg_models_dir, info_split_csv, info_img_dir, crops_dir,
                        folds=folds, device=device, log=log)
        for name, cfg in cls_grid.items():
            log(f"=== config {name} (cls: {cfg.cls_arch} / {cfg.cls_backbone} @ {cfg.cls_img_size}, "
                f"pretrained={cfg.pretrained}, seg={seg_config}) ===")
            cls_models_dir = out_dir / "models" / name / "cls"
            if train:
                for fold in folds:
                    train_cls(cfg, fold, info_split_csv, crops_dir, cls_models_dir,
                              epochs=cls_epochs, patience=cls_patience, num_workers=num_workers,
                              device=device, log=log)
            try:
                cls_summary = evaluate_cls(cfg, cls_models_dir, info_split_csv, crops_dir,
                                           out_dir / "eval" / name / "cls", folds=folds,
                                           num_workers=num_workers, device=device, log=log)
                rows.append({"config": name, "stage": "cls",
                             "perf": float(cls_summary["pr_auc"].mean()),
                             "params": int(cls_summary["params"].iloc[0]),
                             "flops": cls_summary["flops"].iloc[0],
                             "latency_ms": float(cls_summary["latency_ms"].iloc[0]),
                             "img_size": int(cls_summary["cls_img_size"].iloc[0]),
                             "arch": f"{cfg.cls_arch}/{cfg.cls_backbone}",
                             "seg_config": seg_config})
            except (RuntimeError, FileNotFoundError) as e:
                log(f"WARNING: cls evaluation failed for {name}: {e}")
            write_rows()

    df = pd.DataFrame(rows)
    if not df.empty:
        pareto = pareto_per_stage(df)
        pareto.to_csv(out_dir / "pareto.csv", index=False)
        plot_path = plot_sweep_overview(df, pareto, out_dir / "overview.png")
        log(f"wrote {plot_path}")
        log("Pareto-optimal configs:")
        log(pareto.to_string(index=False))
    return df


def _filter_grid(grid, only, kind):
    names = [n.strip() for n in only.split(",")]
    out = {n: grid[n] for n in names if n in grid}
    missing = [n for n in names if n not in grid]
    if missing:
        raise SystemExit(f"unknown {kind} config(s) {missing}; available: {sorted(grid)}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=str, default="results/monai_sweep")
    parser.add_argument("--preset", choices=sorted(GRIDS), default="arch",
                        help="Named seg grid; 'arch' (default) is the UNet-vs-UNet++ pretrained grid. "
                             "Also the grid --seg_config is looked up in.")
    parser.add_argument("--grid", type=str, default=None, help="JSON file overriding/extending the preset seg grid.")
    parser.add_argument("--cls", action="store_true",
                        help="Run the cls (informative-frame classifier) grid search instead of/in addition to seg.")
    parser.add_argument("--seg", action="store_true",
                        help="With --cls: also run the seg grid sweep.")
    parser.add_argument("--cls_preset", choices=sorted(CLS_GRIDS), default="cls",
                        help="Named cls grid; 'cls' (default) is the classifier backbone x size grid.")
    parser.add_argument("--cls_grid", type=str, default=None, help="JSON file overriding/extending the cls grid.")
    parser.add_argument("--cls_only", type=str, default=None, help="Comma-separated cls config names to run.")
    parser.add_argument("--seg_config", type=str, default="unet_b1_768",
                        help="Seg config (from the seg grid) whose fold models crop the raw informative "
                             "frames for the cls stage; any 'unet_*' (FlexibleUNet) or 'unetpp_*' works.")
    parser.add_argument("--info_split_csv", type=str,
                        default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--info_img_dir", type=str, default="data/informative_frames/frames_raw_extract")
    parser.add_argument("--plot_only", type=str, default=None,
                        help="Skip training/eval: re-render pareto.csv + overview.png from an existing sweep_results.csv.")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated seg config names to run.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cls_epochs", type=int, default=None, help="Epochs for cls training (default: seg --epochs).")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience passed to training; 0 disables (default: config value, 3).")
    parser.add_argument("--cls_patience", type=int, default=None, help="Early stopping patience for cls training.")
    parser.add_argument("--no-train", action="store_true", help="Only evaluate existing checkpoints.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    parser.add_argument("--splits_csv", type=str, default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    args = parser.parse_args(argv)

    if args.plot_only:
        df = pd.read_csv(args.plot_only)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pareto = pareto_per_stage(df)
        pareto.to_csv(out_dir / "pareto.csv", index=False)
        plot_sweep_overview(df, pareto, out_dir / "overview.png")
        print(pareto.to_string(index=False))
        return df

    seg_grid = None
    if not args.cls or args.seg:
        seg_grid = load_grid(args.grid, preset=args.preset)
        if args.only:
            seg_grid = _filter_grid(seg_grid, args.only, "seg")
    cls_grid = None
    seg_lookup_grid = load_grid(args.grid, preset=args.preset)
    if args.cls:
        cls_grid = load_cls_grid(args.cls_grid, preset=args.cls_preset)
        if args.cls_only:
            cls_grid = _filter_grid(cls_grid, args.cls_only, "cls")
        if args.seg_config not in seg_lookup_grid:
            raise SystemExit(f"unknown --seg_config {args.seg_config!r}; available: {sorted(seg_lookup_grid)}")
    return run_sweep(seg_grid, args.out_dir, args.folds, epochs=args.epochs,
                     train=not args.no_train, ann_csv=args.ann_csv, splits_csv=args.splits_csv,
                     img_dir=args.img_dir, num_workers=args.num_workers,
                     patience=args.patience,
                     cls_grid=cls_grid, seg_config=args.seg_config, seg_preset=args.preset,
                     seg_lookup_grid=seg_lookup_grid,
                     info_split_csv=args.info_split_csv, info_img_dir=args.info_img_dir,
                     cls_epochs=args.cls_epochs, cls_patience=args.cls_patience)


if __name__ == "__main__":
    main()
