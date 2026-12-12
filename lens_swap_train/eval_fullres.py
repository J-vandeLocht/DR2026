"""Full-resolution evaluation of the lens-swap experiment + CC/ellipse post-processing.

For every run listed in results/metrics_best_checkpoints.csv (model x mode x fold,
e.g. 4 configs x 5 folds): load the best checkpoint, predict the val split at the
trained img_size, UPSCALE the predicted mask to the native 1920x1920 and score it
against the full-resolution GT ellipse mask. Then apply the extraction
post-processing -- largest connected component + cv2.fitEllipse on its contour
(monai_preproc.eval_cc.fit_ellipse_on_cc) -- and score that mask too.

Outputs in the results folder:
  eval_fullres.csv            one row per config x fold x variant (raw / cc_ellipse)
  eval_fullres_summary.csv    mean/std over folds per config x variant
  eval_fullres_barplot_<metric>.png   8 bars per metric (4 configs x 2 variants),
                              mean over the 5 folds +/- std

    python -u -m lens_swap_train.eval_fullres
    python -u -m lens_swap_train.eval_fullres --metric val_dice
"""

import argparse
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, Dataset

from cropping.segmentation_pipeline import get_transforms
from cropping.train_segmentation import load_fold
from monai_preproc.eval_cc import fit_ellipse_on_cc
from monai_preproc.lens_swap import FRAME_H, FRAME_W
from monai_preproc.lens_clusters import cluster_colors

from .train import RESULTS_DIR, build_model

METRICS = ["val_iou", "val_dice", "val_acc"]
VARIANTS = ["raw", "cc_ellipse"]


class FullResValDataset(Dataset):
    """Val frames at native resolution: returns (img_tensor_at_img_size, gt_mask_1920,
    filename). Model input uses the same val transform as training (resize to
    img_size + normalize); the GT mask stays at the full 1920x1920."""

    def __init__(self, df, img_dir, img_size):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.tf = get_transforms(False, img_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(str(self.img_dir / row["filename"]))
        if image is None:
            raise FileNotFoundError(row["filename"])
        if image.shape[:2] != (FRAME_H, FRAME_W):
            raise ValueError(f"{row['filename']} shape {image.shape[:2]} != "
                             f"({FRAME_H}, {FRAME_W})")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
        cv2.ellipse(gt, (int(row["center_x"]), int(row["center_y"])),
                    (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, 1, -1)
        img_t = self.tf(image=image, mask=gt)["image"]
        return img_t, torch.from_numpy(gt), row["filename"]


def metrics_from_counts(tp, fp, fn, tn, eps=1e-7):
    return {"iou": tp / (tp + fp + fn + eps),
            "dice": 2 * tp / (2 * tp + fp + fn + eps),
            "acc": (tp + tn) / (tp + fp + fn + tn + eps)}


def evaluate_run(arch, img_size, fold, ann_csv, splits_csv, img_dir, model_path,
                 batch_size=4, num_workers=4, device=None):
    """Per-image (tp, fp, fn, tn) at native resolution for both variants."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_df = load_fold(ann_csv, splits_csv, fold)[1]
    ds = FullResValDataset(val_df, img_dir, img_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model = build_model(arch, encoder_weights=None).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    per_image = {v: [] for v in VARIANTS}
    with torch.no_grad():
        for imgs, gts, _ in loader:
            pred = (torch.sigmoid(model(imgs.to(device))) > 0.5).cpu().numpy()[:, 0]
            for i in range(len(imgs)):
                gt = gts[i].numpy().astype(bool)
                up = cv2.resize(pred[i].astype(np.uint8), (FRAME_W, FRAME_H),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                ell = fit_ellipse_on_cc(up.astype(np.uint8)).astype(bool)
                for variant, mask in (("raw", up), ("cc_ellipse", ell)):
                    tp = (mask & gt).sum(); fp = (mask & ~gt).sum()
                    fn = (~mask & gt).sum(); tn = (~mask & ~gt).sum()
                    per_image[variant].append((tp, fp, fn, tn))
    return per_image


def summarize(per_image):
    def agg(variant):
        tp = sum(p[0] for p in per_image[variant]); fp = sum(p[1] for p in per_image[variant])
        fn = sum(p[2] for p in per_image[variant]); tn = sum(p[3] for p in per_image[variant])
        micro = metrics_from_counts(tp, fp, fn, tn)
        macro = {k: float(np.mean([metrics_from_counts(*p)[k] for p in per_image[variant]]))
                 for k in micro}
        return micro, macro
    return {v: agg(v) for v in VARIANTS}


def plot_bars(summary_df, metric, out_png):
    summary_df = summary_df.copy()
    summary_df["config"] = summary_df["model"] + " / " + summary_df["mode"]
    configs = sorted(summary_df["config"].unique())
    variant_colors = cluster_colors(len(VARIANTS))  # stable color per variant
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(configs))
    w = 0.8 / len(VARIANTS)
    for vi, variant in enumerate(VARIANTS):
        sub = summary_df[summary_df["variant"] == variant].set_index("config").reindex(configs)
        ax.bar(x + vi * w, sub["mean"], width=w, yerr=sub["std"], capsize=3,
               label=variant, color=variant_colors[vi],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel(f"{metric} (mean +/- std over folds, native 1920x1920)")
    ax.set_title(f"Full-resolution eval: {metric} -- 4 configs x 2 variants")
    ax.legend(title="variant")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=str, default=str(RESULTS_DIR / "metrics_best_checkpoints.csv"))
    ap.add_argument("--out-dir", type=str, default=str(RESULTS_DIR))
    ap.add_argument("--metric", type=str, default="val_iou", choices=METRICS,
                    help="metric used for the bar plot (plots are written for all three)")
    ap.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    ap.add_argument("--splits_csv", type=str, default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    csv_path = Path(args.csv)
    if not csv_path.exists() and (RESULTS_DIR / "seg" / csv_path.name).exists():
        csv_path = RESULTS_DIR / "seg" / csv_path.name
    runs = pd.read_csv(csv_path)
    if "stage" in runs.columns:  # skip cls rows
        runs = runs[runs["stage"] == "seg"]
    rows = []
    for _, run in runs.iterrows():
        m = re.match(r"(unet|unetpp)_b0_(\d+)$", str(run["model"]))
        if not m:
            continue
        arch, img_size = m.group(1), int(m.group(2))
        ckpt = Path(str(run["checkpoint"]))
        if not ckpt.exists():  # old pre-reorg layout results/<mode>/... -> results/<stage>/<mode>/...
            stage = str(run.get("stage", "seg"))
            alt = Path(str(ckpt).replace("results/", f"results/{stage}/", 1))
            if alt.exists():
                ckpt = alt
            else:
                raise SystemExit(f"checkpoint not found: {ckpt} (also tried {alt})")
        per_image = evaluate_run(arch, img_size, int(run["fold"]), args.ann_csv,
                                 args.splits_csv, args.img_dir, ckpt,
                                 batch_size=args.batch_size, num_workers=args.num_workers)
        summ = summarize(per_image)
        for variant in VARIANTS:
            micro, macro = summ[variant]
            rows.append({"model": run["model"], "mode": run["mode"], "fold": run["fold"],
                         "variant": variant, "img_size": img_size,
                         "val_iou": micro["iou"], "val_dice": micro["dice"],
                         "val_acc": micro["acc"], "val_iou_macro": macro["iou"],
                         "val_dice_macro": macro["dice"], "val_acc_macro": macro["acc"]})
        print(f"fold {run['fold']} {run['model']} / {run['mode']}: "
              f"raw IoU {summ['raw'][0]['iou']:.4f} -> cc+ellipse IoU "
              f"{summ['cc_ellipse'][0]['iou']:.4f}")

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no seg runs found in {csv_path} (stage column or model names) -- "
                         f"check --csv; seg metrics live under results/seg/")
    csv_path = out_dir / "eval_fullres.csv"
    df.to_csv(csv_path, index=False)
    summary = (df.groupby(["model", "mode", "variant"])[METRICS]
               .agg(["mean", "std"]).reset_index())
    summary.columns = ["model", "mode", "variant"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]
    summary.to_csv(out_dir / "eval_fullres_summary.csv", index=False)
    for metric in METRICS:
        s = df.groupby(["model", "mode", "variant"])[metric].agg(["mean", "std"]).reset_index()
        plot_bars(s, metric, out_dir / f"eval_fullres_barplot_{metric}.png")
    print(f"wrote {csv_path}, eval_fullres_summary.csv and eval_fullres_barplot_<metric>.png "
          f"({len(df)} rows = configs x folds x variants)")


if __name__ == "__main__":
    main()
