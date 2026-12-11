"""Train UNet-B0 vs UNet++-B0 at 256x256, normally vs with lens-swap augmentation.

Everything happens inside this folder: checkpoints, TensorBoard runs, val
visualizations and the final metrics CSV all go under lens_swap_train/results/.

For each of the two architectures (ARCH_GRID entries "unet_b0_256" = FlexibleUNet
on ImageNet EfficientNet-B0, "unetpp_b0_256" = smp.UnetPlusPlus on B0) and each
mode ("normal" = plain frames, "special" = lens swapped into a same-cluster
frame, see data.SwapFundusDataset), one fold is trained exactly like
monai_preproc.train.train_seg: Adam(lr), Dice loss from logits, optional AMP,
early stopping (patience), best-val-micro-IoU checkpoint seg_fold_<fold>.pth
(+ .json sidecar), TensorBoard, improvement plots.

After all runs, the best checkpoint of every run is re-evaluated on the val
fold and one row per run is written to results/metrics_best_checkpoints.csv.

    python -u -m lens_swap_train.train --fold 0
    python -u -m lens_swap_train.train --fold 0 --epochs 5   # smoke run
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
from torch.utils.tensorboard import SummaryWriter
from monai.losses import DiceLoss

from monai_preproc.configs import ARCH_GRID, PreprocConfig
from monai_preproc.data import load_seg_fold
from monai_preproc.models import build_seg_model, load_seg_model, save_checkpoint
from monai_preproc.train import binary_counts, save_improvement_plot, seed_everything
from monai_preproc.transforms import (IMAGENET_MEAN, IMAGENET_STD, seg_train_transforms,
                                      seg_val_transforms)

from .data import SwapFundusDataset

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CONFIGS = {"unet_b0_256": "unet_b0_256", "unetpp_b0_256": "unetpp_b0_256"}
MODES = ("special", "normal")  # experimental lens-swap runs first


def save_augmentation_preview(train_df, img_dir, cfg, out_dir, swap, n=4, seed=42):
    """Save a preview of the actual training inputs (after the train transforms):
    top row = normal samples, bottom row = lens-swapped samples (special mode
    only), each with its GT mask overlaid in red. Saved under <out_dir>/vis/."""
    s = cfg.seg_img_size
    ds_plain = SwapFundusDataset(train_df, img_dir, seg_train_transforms(s), swap=False, seed=seed)
    idx = np.random.RandomState(seed).choice(len(ds_plain), size=min(n, len(ds_plain)),
                                            replace=False)
    rows = [("normal", ds_plain)] + ([("lens-swap", SwapFundusDataset(
        train_df, img_dir, seg_train_transforms(s), swap=True, seed=seed))] if swap else [])
    fig, axes = plt.subplots(len(rows), len(idx), figsize=(3 * len(idx), 3 * len(rows)),
                             squeeze=False)
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    for r, (tag, ds) in enumerate(rows):
        for c, i in enumerate(idx):
            item = ds[int(i)]
            img = (item["image"].numpy() * std + mean).transpose(1, 2, 0).clip(0, 1)
            mask = item["mask"].numpy()[0] > 0.5
            ax = axes[r][c]
            ax.imshow(img)
            ax.contour(mask, levels=[0.5], colors="r", linewidths=1.5)
            ax.set_title(f"{tag} #{i}", fontsize=8)
            ax.axis("off")
    out_path = Path(out_dir) / "vis" / "augmentation_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_one(cfg, fold, ann_csv, splits_csv, img_dir, out_dir, swap, epochs=None,
              batch_size=None, lr=None, patience=None, amp=False, num_workers=4,
              device=None, seed=42, log=print):
    """One training run; same protocol as monai_preproc.train.train_seg but with
    the lens-swap-aware dataset. Returns the history/best dict."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)
    epochs = cfg.epochs if epochs is None else epochs
    batch_size = cfg.batch_size if batch_size is None else batch_size
    lr = cfg.lr if lr is None else lr
    patience = cfg.patience if patience is None else patience
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_seg_fold(ann_csv, splits_csv, fold)
    train_ds = SwapFundusDataset(train_df, img_dir, seg_train_transforms(cfg.seg_img_size),
                                swap=swap, seed=seed)
    val_ds = SwapFundusDataset(val_df, img_dir, seg_val_transforms(cfg.seg_img_size),
                               swap=False, seed=seed)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"fold {fold}: empty train ({len(train_ds)}) or val ({len(val_ds)}) "
                           f"after dropping missing files -- check --img_dir {img_dir}")
    preview = save_augmentation_preview(train_df, img_dir, cfg, out_dir, swap, seed=seed)
    log(f"   -> training-input preview saved to {preview}")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    log(f"fold={fold} mode={'special' if swap else 'normal'} {cfg.name}: {len(train_ds)} train / "
        f"{len(val_ds)} val frames (img_size={cfg.seg_img_size}, arch={cfg.seg_arch}/{cfg.seg_backbone})")

    model = build_seg_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = DiceLoss(sigmoid=True, smooth_nr=1.0, smooth_dr=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(log_dir=str(out_dir / "runs" / f"fold_{fold}"))
    model_path = out_dir / f"seg_fold_{fold}.pth"
    best_iou, best_epoch, since_best, history = -1.0, -1, 0, []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in train_loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(imgs), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())

        model.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=use_amp):
            for batch in val_loader:
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                pred = (torch.sigmoid(model(imgs)) > 0.5).long()
                t, f, n, nn_ = binary_counts(pred, masks.long())
                tp += t.sum().item(); fp += f.sum().item(); fn += n.sum().item(); tn += nn_.sum().item()
        iou = tp / (tp + fp + fn + 1e-7)
        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": mean_loss, "val_iou": float(iou)})
        writer.add_scalar("train/loss", mean_loss, epoch)
        writer.add_scalar("val/iou", float(iou), epoch)
        log(f"fold {fold} epoch {epoch + 1}/{epochs} | train loss {mean_loss:.4f} | val IoU {iou:.4f}")

        if iou > best_iou:
            best_iou, best_epoch, since_best = float(iou), epoch, 0
            save_checkpoint(model, cfg, model_path)
            vis_path = out_dir / "vis" / f"fold{fold}_best_epoch{epoch:03d}.png"
            save_improvement_plot(model, val_loader, vis_path, n_images=5,
                                  device=device, writer=writer, epoch=epoch)
            writer.add_scalar("best/val_iou", best_iou, epoch)
            log(f"   -> new best val IoU {best_iou:.4f}: saved {model_path.name} and {vis_path.name}")
        else:
            since_best += 1
            if patience > 0 and since_best >= patience:
                log(f"   -> early stopping: val IoU did not improve for {patience} epochs")
                break
    writer.close()
    log(f"fold {fold} finished after {len(history)}/{epochs} epochs | best val IoU {best_iou:.4f} "
        f"(epoch {best_epoch + 1})")
    return {"fold": fold, "best_val_iou": best_iou, "best_epoch": best_epoch,
            "epochs_run": len(history), "model": str(model_path), "history": history}


def evaluate_best(cfg, fold, ann_csv, splits_csv, img_dir, model_path, batch_size=8,
                  num_workers=4, device=None, seed=42):
    """Pixel-level metrics of the best checkpoint on the val fold:
    IoU, Dice, precision, recall, accuracy."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
    val_ds = SwapFundusDataset(val_df, img_dir, seg_val_transforms(cfg.seg_img_size),
                               swap=False, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    model = load_seg_model(model_path, device, cfg)
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            pred = (torch.sigmoid(model(imgs)) > 0.5).long()
            t, f, n, nn_ = binary_counts(pred, masks.long())
            tp += t.sum().item(); fp += f.sum().item(); fn += n.sum().item(); tn += nn_.sum().item()
    iou = tp / (tp + fp + fn + 1e-7)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
    prec = tp / (tp + fp + 1e-7)
    rec = tp / (tp + fn + 1e-7)
    acc = (tp + tn) / (tp + fp + fn + tn + 1e-7)
    return {"val_iou": float(iou), "val_dice": float(dice), "val_precision": float(prec),
            "val_recall": float(rec), "val_accuracy": float(acc)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=4, help="number of lens-size clusters for the swap groups")
    ap.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    ap.add_argument("--splits_csv", type=str, default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    ap.add_argument("--out_dir", type=str, default=str(RESULTS_DIR),
                    help="all outputs (checkpoints, runs, vis, metrics CSV) go under this dir")
    args = ap.parse_args(argv)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in MODES:
        for cfg_name in CONFIGS:
            base = ARCH_GRID[CONFIGS[cfg_name]]
            cfg = PreprocConfig(**{**base.to_dict(), "name": f"{cfg_name}_{mode}",
                                   "seg_img_size": 256})
            run_dir = out_root / mode / cfg_name / f"fold_{args.fold}"
            res = train_one(cfg, args.fold, args.ann_csv, args.splits_csv, args.img_dir,
                            run_dir, swap=(mode == "special"), epochs=args.epochs,
                            batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                            amp=args.amp, num_workers=args.num_workers, device=None,
                            seed=args.seed)
            metrics = evaluate_best(cfg, args.fold, args.ann_csv, args.splits_csv, args.img_dir,
                                    res["model"], batch_size=8, num_workers=args.num_workers,
                                    seed=args.seed)
            rows.append({"model": cfg_name, "mode": mode, "fold": args.fold,
                         "best_epoch": res["best_epoch"] + 1, "epochs_run": res["epochs_run"],
                         "checkpoint": res["model"], **metrics})
            print(f"{cfg_name} / {mode}: best epoch {res['best_epoch'] + 1} "
                  f"IoU {metrics['val_iou']:.4f} Dice {metrics['val_dice']:.4f}")

    csv_path = out_root / "metrics_best_checkpoints.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")
    return rows


if __name__ == "__main__":
    main()
