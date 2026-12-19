"""CALLABLE entry point 1: grid search over the seg configs.

Trains and evaluates every config of SEG_GRID (UNet++ vs UNet, each with
EfficientNet B4 @ 768, B1 @ 256 and B0 @ 128 -- the latter is the small
checkpoint used on Android; B4 @ 768 is the old cropping/ default) on the
anti-leakage val folds, one run per fold (seed 42), and writes:

  <out_dir>/models/<config>/seg_fold_<fold>.pth (+ .json sidecar, runs/, vis/)
  <out_dir>/eval/<config>/{per_image_metrics.csv, summary.csv}
  <out_dir>/results.csv          one row per config: arch/backbone/img_size,
                                 params/flops/latency_ms, postproc_ms,
                                 micro IoU @768 raw and cc_ellipse (mean over folds)
  <out_dir>/seg_tradeoff.png    runtime-vs-performance plot (circle = raw,
                                 X = CC+ellipse, color = UNet++ vs UNet)

    python -u -m preproc_experiments.run_seg_grid                       # all 6 configs, 5 folds
    python -u -m preproc_experiments.run_seg_grid --folds 0 1         # quick first pass
    python -u -m preproc_experiments.run_seg_grid --only unetpp_b0_128,unet_b0_128
    python -u -m preproc_experiments.run_seg_grid --mode normal         # disable lens swap
    python -u -m preproc_experiments.run_seg_grid --no-train           # re-evaluate existing ckpts

Shell wrapper: scripts/preproc_seg_grid.sh (sbatch).
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from .configs import SEG_GRID
from .evaluate import evaluate_seg
from .plot import plot_seg_tradeoff
from .train import train_seg

DEFAULT_OUT_DIR = "preproc_experiments/results/seg"


def run_seg_grid(out_dir, folds=(0, 1, 2, 3, 4), mode="special", only=None, epochs=None,
                 patience=None, train=True, ann_csv="cropping/annotations_cropping_2025.csv",
                 splits_csv="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv",
                 img_dir="cropping/frames_to_annotate_larger",
                 k=10, num_workers=4, amp=False, device=None, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = {n: SEG_GRID[n] for n in only} if only else SEG_GRID
    results_path = out_dir / "results.csv"
    rows = []
    for name, cfg in grid.items():
        log(f"=== seg config {name} ({cfg.seg_arch} / {cfg.seg_backbone} @ {cfg.seg_img_size}, "
            f"pretrained={cfg.pretrained}, mode={mode}) ===")
        models_dir = out_dir / "models" / name
        if train:
            for fold in folds:
                train_seg(cfg, fold, ann_csv, splits_csv, img_dir, models_dir, mode=mode,
                          epochs=epochs, patience=patience, k=k, amp=amp,
                          num_workers=num_workers, device=device, log=log)
        try:
            summary = evaluate_seg(cfg, models_dir, ann_csv, splits_csv, img_dir,
                                   out_dir / "eval" / name, folds=folds,
                                   num_workers=num_workers, device=device, log=log)
            rows.append({"config": name, "arch": cfg.seg_arch, "backbone": cfg.seg_backbone,
                         "img_size": cfg.seg_img_size, "mode": mode,
                         "params": int(summary["params"].iloc[0]),
                         "flops": summary["flops"].iloc[0],
                         "latency_ms": float(summary["latency_ms"].iloc[0]),
                         "postproc_ms": float(summary["postproc_ms"].mean()),
                         "iou_raw": float(summary["micro_iou_raw"].mean()),
                         "iou_cc_ellipse": float(summary["micro_iou_cc_ellipse"].mean())})
        except (RuntimeError, FileNotFoundError) as e:
            log(f"WARNING: seg evaluation failed for {name}: {e}")
        pd.DataFrame(rows).to_csv(results_path, index=False)
        log(f"wrote {results_path} ({len(rows)} rows so far)")
    df = pd.DataFrame(rows)
    if not df.empty:
        plot_path = plot_seg_tradeoff(df, out_dir / "seg_tradeoff.png")
        log(f"wrote {plot_path}")
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--mode", choices=["special", "normal"], default="special",
                        help="special (default) = lens-swap augmentation during training; "
                             "val is never swapped")
    parser.add_argument("--only", type=str, default=None,
                        help="comma-separated config names, e.g. unetpp_b0_128,unet_b0_128")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None,
                        help="early stopping patience; 0 disables (default: 0 = no early stopping)")
    parser.add_argument("--no-train", action="store_true",
                        help="only evaluate existing checkpoints")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--k", type=int, default=10, help="lens-size clusters for the swap groups")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    parser.add_argument("--splits_csv", type=str,
                        default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    args = parser.parse_args(argv)
    only = [n.strip() for n in args.only.split(",")] if args.only else None
    if only:
        missing = [n for n in only if n not in SEG_GRID]
        if missing:
            raise SystemExit(f"unknown config(s) {missing}; available: {sorted(SEG_GRID)}")
    return run_seg_grid(args.out_dir, folds=args.folds, mode=args.mode, only=only,
                        epochs=args.epochs, patience=args.patience, train=not args.no_train,
                        ann_csv=args.ann_csv, splits_csv=args.splits_csv, img_dir=args.img_dir,
                        k=args.k, num_workers=args.num_workers, amp=args.amp)


if __name__ == "__main__":
    main()
