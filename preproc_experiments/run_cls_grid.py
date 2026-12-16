"""CALLABLE entry point 2: grid search over the cls configs for one seg config.

Takes the NAME of a seg config from the seg grid search (--seg_config, e.g.
unetpp_b0_128 or unet_b0_128 -- the unetpp_/unet_ prefix selects the seg
architecture used for cropping), crops the raw informative frames with that
config's checkpoints (crops.py: raw-mask crops and CC+ellipse-mask crops, plus
lens-swapped training crops in the default special mode), then trains and
evaluates every config of CLS_GRID (EfficientNet B4 @ 512 = the old
informative_frames/ default, B1 @ 256, B0 @ 128 = the small Android checkpoint)
on both crop variants, one run per fold (seed 42), and writes:

  <out_dir>/crops/<seg_config>/{raw,cc_ellipse}/<label>/...   (+ *_swap/ in special mode)
  <out_dir>/models/<seg_config>/<cls_config>/<variant>/cls_fold_<fold>.pth (+ sidecar, runs/)
  <out_dir>/eval/<seg_config>/<cls_config>/<variant>/{per_image_metrics.csv, summary.csv}
  <out_dir>/results.csv          one row per (cls config, variant): pr_auc, cost, seg_config
  <out_dir>/cls_tradeoff.png     runtime-vs-performance plot (circle = raw crops,
                                 X = CC+ellipse crops, color = seg arch UNet++ vs UNet)

    python -u -m preproc_experiments.run_cls_grid --seg_config unetpp_b0_128
    python -u -m preproc_experiments.run_cls_grid --seg_config unet_b0_128 --mode normal
    python -u -m preproc_experiments.run_cls_grid --seg_config unetpp_b0_128 --folds 0 1

Shell wrapper: scripts/preproc_cls_grid.sh (sbatch).
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from .configs import CLS_GRID, SEG_GRID
from .crops import VARIANTS, crop_informative_frames
from .evaluate import evaluate_cls
from .plot import plot_cls_tradeoff
from .train import train_cls

DEFAULT_OUT_DIR = "preproc_experiments/results/cls"
DEFAULT_SEG_MODELS_ROOT = "preproc_experiments/results/seg/models"


def run_cls_grid(seg_config, out_dir, seg_models_root=DEFAULT_SEG_MODELS_ROOT,
                 folds=(0, 1, 2, 3, 4), mode="special", only=None, epochs=None, patience=None,
                 train=True, info_split_csv="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv",
                 info_img_dir="data/informative_frames/frames_raw_extract",
                 k=10, num_workers=4, amp=False, device=None, log=print, seg_cfg=None):
    if seg_cfg is None:
        if seg_config not in SEG_GRID:
            raise SystemExit(f"unknown seg config {seg_config!r}; available: {sorted(SEG_GRID)}")
        seg_cfg = SEG_GRID[seg_config]
    seg_arch = seg_cfg.seg_arch
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_models_dir = Path(seg_models_root) / seg_config
    crops_root = out_dir / "crops" / seg_config

    log(f"=== crop step: seg config {seg_config} ({seg_arch}/{seg_cfg.seg_backbone} @ "
        f"{seg_cfg.seg_img_size}), mode={mode} ===")
    crop_informative_frames(seg_cfg, seg_models_dir, info_split_csv, info_img_dir, crops_root,
                            swap=(mode == "special"), k=k, folds=folds, device=device, log=log)

    cls_grid = {n: CLS_GRID[n] for n in only} if only else CLS_GRID
    results_path = out_dir / "results.csv"
    rows = []
    for variant in VARIANTS:
        train_dir = crops_root / f"{variant}_swap" if mode == "special" else crops_root / variant
        val_dir = crops_root / variant
        if not (train_dir.exists() and any(train_dir.rglob("*.png"))):
            raise RuntimeError(f"no crops in {train_dir} -- the crop step above should have "
                               f"written them (seg checkpoints in {seg_models_dir})")
        for name, cfg in cls_grid.items():
            log(f"=== cls config {name} ({cfg.cls_backbone} @ {cfg.cls_img_size}) on "
                f"{seg_config}/{variant} crops (train: {train_dir.name}, mode={mode}) ===")
            models_dir = out_dir / "models" / seg_config / name / variant
            if train:
                for fold in folds:
                    train_cls(cfg, fold, info_split_csv, str(train_dir), str(val_dir), models_dir,
                              epochs=epochs, patience=patience, amp=amp,
                              num_workers=num_workers, device=device, log=log)
            try:
                summary = evaluate_cls(cfg, models_dir, info_split_csv, str(val_dir),
                                       out_dir / "eval" / seg_config / name / variant, folds=folds,
                                       num_workers=num_workers, device=device, log=log)
                rows.append({"seg_config": seg_config, "seg_arch": seg_arch, "config": name,
                             "variant": variant, "mode": mode,
                             "backbone": cfg.cls_backbone, "img_size": cfg.cls_img_size,
                             "params": int(summary["params"].iloc[0]),
                             "flops": summary["flops"].iloc[0],
                             "latency_ms": float(summary["latency_ms"].iloc[0]),
                             "pr_auc": float(summary["pr_auc"].mean())})
            except (RuntimeError, FileNotFoundError) as e:
                log(f"WARNING: cls evaluation failed for {name}/{variant}: {e}")
            pd.DataFrame(rows).to_csv(results_path, index=False)
            log(f"wrote {results_path} ({len(rows)} rows so far)")
    df = pd.DataFrame(rows)
    if not df.empty:
        plot_path = plot_cls_tradeoff(df, out_dir / "cls_tradeoff.png")
        log(f"wrote {plot_path}")
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seg_config", type=str, required=True,
                        help=f"seg config whose checkpoints crop the frames; one of {sorted(SEG_GRID)}")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seg_models_root", type=str, default=DEFAULT_SEG_MODELS_ROOT,
                        help="root with the seg checkpoints written by run_seg_grid")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--mode", choices=["special", "normal"], default="special",
                        help="special (default) = train cls on lens-swapped crops; val is never swapped")
    parser.add_argument("--only", type=str, default=None,
                        help="comma-separated cls config names, e.g. cls_b0_128,cls_b1_256")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None,
                        help="early stopping patience; 0 disables (default: 0 = no early stopping)")
    parser.add_argument("--no-train", action="store_true",
                        help="only evaluate existing checkpoints")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--k", type=int, default=10, help="lens-size clusters for the swap groups")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--info_split_csv", type=str,
                        default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--info_img_dir", type=str,
                        default="data/informative_frames/frames_raw_extract")
    args = parser.parse_args(argv)
    only = [n.strip() for n in args.only.split(",")] if args.only else None
    if only:
        missing = [n for n in only if n not in CLS_GRID]
        if missing:
            raise SystemExit(f"unknown cls config(s) {missing}; available: {sorted(CLS_GRID)}")
    return run_cls_grid(args.seg_config, args.out_dir, seg_models_root=args.seg_models_root,
                        folds=args.folds, mode=args.mode, only=only, epochs=args.epochs,
                        patience=args.patience, train=not args.no_train,
                        info_split_csv=args.info_split_csv, info_img_dir=args.info_img_dir,
                        k=args.k, num_workers=args.num_workers, amp=args.amp)


if __name__ == "__main__":
    main()
