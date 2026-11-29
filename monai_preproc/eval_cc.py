"""Normal vs largest-connected-component (CC) evaluation of swept seg configs.

Reads a sweep_results.csv, takes the config names, loads each config's fold
checkpoints from <sweep_dir>/models/<config>/seg, and evaluates every fold's
val split twice: (a) normal eval (threshold the probability mask at 0.5) and
(b) CC eval (keep only the largest connected component of the predicted mask --
exactly what informative_frames.crop_frames.get_largest_component_mask does
during extraction). Writes <sweep_dir>/sweep_results_cc.csv (one row per config:
mean over folds of micro IoU for both variants, delta, plus the cost columns
from the sweep CSV) and a bar plot <sweep_dir>/overview_cc.png with two
overlaid bars per config (normal vs CC).

    python -u -m monai_preproc.eval_cc --sweep_csv results/monai_sweep_full5/sweep_results.csv
    # or via SLURM:  SWEEP_CSV=results/monai_sweep_full5/sweep_results.csv sbatch scripts/monai_eval_cc.sh
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from informative_frames.crop_frames import get_largest_component_mask

from .configs import GRIDS, load_grid
from .data import MonaiFundusDataset, load_seg_fold
from .models import find_fold_checkpoint, load_config_for, load_seg_model
from .train import binary_counts
from .transforms import seg_val_transforms


def largest_cc_mask(pred_bool_np):
    """Largest connected component of a binary predicted mask (H, W), mirroring
    extraction post-processing. Empty prediction -> empty mask."""
    clean, _ = get_largest_component_mask(pred_bool_np.astype(np.uint8))
    if clean is None:
        return np.zeros_like(pred_bool_np, dtype=np.uint8)
    return clean


def evaluate_fold_both(cfg, ckpt, ann_csv, splits_csv, img_dir, fold, device,
                       batch_size=8, num_workers=4):
    """Micro IoU on fold-<fold> val for (normal, largest-CC) predictions."""
    _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
    ds = MonaiFundusDataset(val_df, img_dir, seg_val_transforms(cfg.seg_img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model = load_seg_model(ckpt, device, cfg=cfg)
    model.eval()
    counts = {k: 0 for k in ("tp_n", "fp_n", "fn_n", "tp_c", "fp_c", "fn_c")}
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            pred = (torch.sigmoid(model(imgs)) > 0.5).long()
            t, f, n, _ = binary_counts(pred, masks.long())
            counts["tp_n"] += int(t.sum()); counts["fp_n"] += int(f.sum()); counts["fn_n"] += int(n.sum())
            pred_cc = torch.stack([torch.from_numpy(largest_cc_mask(pred[i, 0].cpu().numpy()))
                                   for i in range(imgs.size(0))]).view(-1, 1, *pred.shape[2:]).long().to(device)
            t, f, n, _ = binary_counts(pred_cc, masks.long())
            counts["tp_c"] += int(t.sum()); counts["fp_c"] += int(f.sum()); counts["fn_c"] += int(n.sum())
    eps = 1e-7
    iou_n = counts["tp_n"] / (counts["tp_n"] + counts["fp_n"] + counts["fn_n"] + eps)
    iou_c = counts["tp_c"] / (counts["tp_c"] + counts["fp_c"] + counts["fn_c"] + eps)
    return float(iou_n), float(iou_c)


def plot_cc_bars(df, out_path):
    """Bar plot: per config two overlaid bars (normal eval, largest-CC eval)."""
    df = df.sort_values("iou_cc", ascending=False).reset_index(drop=True)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(df)), 6))
    ax.bar(x, df["iou_normal"], width=0.8, color="#4C72B0", alpha=0.8, label="normal eval (thr 0.5)")
    ax.bar(x, df["iou_cc"], width=0.45, color="#DD8452", alpha=0.85, label="largest-CC eval (as in extraction)")
    for xi, (a, b) in enumerate(zip(df["iou_normal"], df["iou_cc"])):
        ax.text(xi, a + 0.004, f"{a:.3f}", ha="center", fontsize=7, color="#4C72B0")
        ax.text(xi, b + 0.004, f"{b:.3f}", ha="center", fontsize=7, color="#B05A2A")
    ax.set_xticks(x)
    ax.set_xticklabels(df["config"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("micro IoU (mean over val folds)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Normal vs largest-connected-component post-processing")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep_csv", type=str, default="results/monai_sweep_full5/sweep_results.csv")
    parser.add_argument("--models_root", type=str, default=None,
                        help="default: <sweep_csv dir>/models")
    parser.add_argument("--out_csv", type=str, default=None, help="default: <sweep_csv dir>/sweep_results_cc.csv")
    parser.add_argument("--out_png", type=str, default=None, help="default: <sweep_csv dir>/overview_cc.png")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--preset", choices=sorted(GRIDS), default="arch",
                        help="fallback grid for configs whose checkpoint sidecar is missing")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    parser.add_argument("--splits_csv", type=str, default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sweep_csv = Path(args.sweep_csv)
    sweep_dir = sweep_csv.parent
    models_root = Path(args.models_root) if args.models_root else sweep_dir / "models"
    out_csv = Path(args.out_csv) if args.out_csv else sweep_dir / "sweep_results_cc.csv"
    out_png = Path(args.out_png) if args.out_png else sweep_dir / "overview_cc.png"
    grid = load_grid(None, preset=args.preset)
    sweep_df = pd.read_csv(sweep_csv)
    configs = [c for c in sweep_df.loc[sweep_df["stage"] == "seg", "config"].unique()]

    rows = []
    for name in configs:
        models_dir = models_root / name / "seg"
        fold_ious = []
        for fold in args.folds:
            try:
                ckpt = find_fold_checkpoint(models_dir, "seg_", fold)
            except FileNotFoundError:
                print(f"WARNING: no checkpoint for {name} fold {fold} in {models_dir} -- skipped")
                continue
            cfg = load_config_for(ckpt, grid.get(name))
            iou_n, iou_c = evaluate_fold_both(cfg, ckpt, args.ann_csv, args.splits_csv,
                                              args.img_dir, fold, device,
                                              batch_size=args.batch_size, num_workers=args.num_workers)
            fold_ious.append((fold, iou_n, iou_c))
            print(f"{name} fold {fold}: normal {iou_n:.4f} | largest-CC {iou_c:.4f}")
        if not fold_ious:
            continue
        sweep_row = sweep_df[sweep_df["config"] == name].iloc[0]
        rows.append({"config": name, "arch": sweep_row.get("arch", ""),
                     "img_size": int(sweep_row.get("img_size", 0)),
                     "params": int(sweep_row.get("params", 0)),
                     "latency_ms": sweep_row.get("latency_ms", np.nan),
                     "iou_normal": float(np.mean([v[1] for v in fold_ious])),
                     "iou_cc": float(np.mean([v[2] for v in fold_ious])),
                     "delta_cc": float(np.mean([v[2] - v[1] for v in fold_ious])),
                     **{f"iou_normal_f{f}": n for f, n, _ in fold_ious},
                     **{f"iou_cc_f{f}": c for f, _, c in fold_ious}})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    plot_cc_bars(df, out_png)
    print(f"wrote {out_csv} and {out_png} ({len(df)} configs)")
    return df


if __name__ == "__main__":
    main()
