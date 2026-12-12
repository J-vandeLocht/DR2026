"""Cost/performance grid search over the informative-frame CLASSIFIER (cls) configs.

Separate file, separate output folder from the seg sweep (monai_preproc/sweep.py):
this never touches the seg sweep_results.csv / overview.png and never (re-)trains the
seg model. The seg model used for the cls stage is fixed by --seg_config (default
unet_b1_768, the best config of the first grid search saved under
monai_preproc/results/monai_sweep_full5/models/<seg_config>/seg/ -- hard-code your choice in
DEFAULT_SEG_CONFIG); its checkpoints were already used by monai_preproc/crop_inf to
crop the raw informative frames (largest-CC + ellipse-fit mask, each frame by its own
val-fold model) into the crops folder, which this sweep reads (default
<out_dir>/crops/<seg_config>/).

For every cls config in the selected grid (--cls_preset cls, optionally extended by
--cls_grid JSON; default CLS_ARCH_GRID: EfficientNet-b0/b1/b2/b4 x 256/384/512): train
the folds (unless --no-train and checkpoints exist) into <out_dir>/models/<config>/cls/,
evaluate on the leakage-free val folds, measure cost (params / FLOPs / latency per
frame), and write one row per config (stage="cls", perf = mean PR-AUC over the val
folds) to <out_dir>/sweep_results.csv. At the end: <out_dir>/pareto.csv and
<out_dir>/overview.png (PR-AUC vs latency_ms per frame, Pareto front highlighted).

    python -u -m monai_preproc.crop_inf --seg_config unet_b1_768        # one-time crop step
    python -u -m monai_preproc.sweep_cls --seg_config unet_b1_768 [--folds 0 1]
    python -u -m monai_preproc.sweep_cls --cls_only cls_b4_512,cls_b1_384 --epochs 15
    python -u -m monai_preproc.sweep_cls --plot_only monai_preproc/results/monai_sweep_cls/sweep_results.csv

Performance metric: mean PR-AUC over the val folds.
Cost metric: latency_ms per frame at the config's cls_img_size (falls back to params
if latency is unavailable), plus params and FLOPs.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from .configs import CLS_GRIDS, load_cls_grid
from .evaluate import evaluate_cls
from .sweep import pareto_per_stage, plot_sweep_overview
from .train import train_cls

DEFAULT_SEG_CONFIG = "unet_b1_768"
DEFAULT_OUT_DIR = "monai_preproc/results/monai_sweep_cls"


def run_cls_sweep(cls_grid, out_dir, folds, seg_config=DEFAULT_SEG_CONFIG, crops_dir=None,
                  info_split_csv="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv",
                  epochs=None, patience=None, train=True, num_workers=4, device=None, log=print):
    """Train + evaluate every cls config over the folds on the crops of seg_config;
    writes sweep_results.csv / pareto.csv / overview.png (cls only) to out_dir."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = Path(crops_dir) if crops_dir else out_dir / "crops" / seg_config
    if not crops_dir.exists() or not any(crops_dir.rglob("*.png")):
        raise RuntimeError(f"no crops in {crops_dir} -- run first: "
                           f"python -u -m monai_preproc.crop_inf --seg_config {seg_config} "
                           f"(uses the seg checkpoints of monai_preproc/results/monai_sweep_full5, never retrains them)")
    results_path = out_dir / "sweep_results.csv"
    rows = []
    for name, cfg in cls_grid.items():
        log(f"=== cls config {name} ({cfg.cls_arch} / {cfg.cls_backbone} @ {cfg.cls_img_size}, "
            f"pretrained={cfg.pretrained}, seg={seg_config}) ===")
        cls_models_dir = out_dir / "models" / name / "cls"
        if train:
            for fold in folds:
                train_cls(cfg, fold, info_split_csv, str(crops_dir), cls_models_dir,
                          epochs=epochs, patience=patience, num_workers=num_workers,
                          device=device, log=log)
        try:
            cls_summary = evaluate_cls(cfg, cls_models_dir, info_split_csv, str(crops_dir),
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
        pd.DataFrame(rows).to_csv(results_path, index=False)
        log(f"wrote {results_path} ({len(rows)} rows so far)")
    df = pd.DataFrame(rows)
    if not df.empty:
        pareto = pareto_per_stage(df)
        pareto.to_csv(out_dir / "pareto.csv", index=False)
        plot_path = plot_sweep_overview(df, pareto, out_dir / "overview.png")
        log(f"wrote {plot_path}")
        log("Pareto-optimal cls configs:")
        log(pareto.to_string(index=False))
    return df


def _filter_grid(grid, only):
    names = [n.strip() for n in only.split(",")]
    out = {n: grid[n] for n in names if n in grid}
    missing = [n for n in names if n not in grid]
    if missing:
        raise SystemExit(f"unknown cls config(s) {missing}; available: {sorted(grid)}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR,
                        help="Separate output folder for the cls sweep (never the seg sweep's).")
    parser.add_argument("--seg_config", type=str, default=DEFAULT_SEG_CONFIG,
                        help="Seg model whose crops this cls sweep reads (default unet_b1_768, "
                             "the best of the first grid search in monai_preproc/results/monai_sweep_full5).")
    parser.add_argument("--crops_dir", type=str, default=None,
                        help="Crops folder written by monai_preproc.crop_inf "
                             "(default: <out_dir>/crops/<seg_config>).")
    parser.add_argument("--cls_preset", choices=sorted(CLS_GRIDS), default="cls",
                        help="Named cls grid; 'cls' (default) is the classifier backbone x size grid.")
    parser.add_argument("--cls_grid", type=str, default=None, help="JSON file overriding/extending the cls grid.")
    parser.add_argument("--cls_only", type=str, default=None, help="Comma-separated cls config names to run.")
    parser.add_argument("--plot_only", type=str, default=None,
                        help="Skip training/eval: re-render pareto.csv + overview.png from an existing CSV.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience; 0 disables (default: config value, 3).")
    parser.add_argument("--no-train", action="store_true", help="Only evaluate existing cls checkpoints.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--info_split_csv", type=str,
                        default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    args = parser.parse_args(argv)

    if args.plot_only:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(args.plot_only)
        pareto = pareto_per_stage(df)
        pareto.to_csv(out_dir / "pareto.csv", index=False)
        plot_sweep_overview(df, pareto, out_dir / "overview.png")
        print(pareto.to_string(index=False))
        return df

    cls_grid = load_cls_grid(args.cls_grid, preset=args.cls_preset)
    if args.cls_only:
        cls_grid = _filter_grid(cls_grid, args.cls_only)
    return run_cls_sweep(cls_grid, args.out_dir, args.folds, seg_config=args.seg_config,
                         crops_dir=args.crops_dir, info_split_csv=args.info_split_csv,
                         epochs=args.epochs, patience=args.patience,
                         train=not args.no_train, num_workers=args.num_workers)


if __name__ == "__main__":
    main()
