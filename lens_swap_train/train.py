"""Lens-swap experiment: seg (UNet-B0 vs UNet++-B0) and cls (EfficientNet-B0),
each at 256 and 128, normal vs lens-swap.

seg mirrors cropping/train_segmentation.py + cropping/evaluate_segmentation.py
100% (same folds, FundusDataset-style loading, the SAME albumentations
transforms, smp DiceLoss, Adam/AMP, smp.metrics micro-IoU, best-val-IoU
seg_fold_<fold>.pth + log, per-image IoU/Dice/acc micro+macro); the only
differences from cropping/ are the model (smp.Unet / smp.UnetPlusPlus, b0) and
the "special" lens-swap mode (SwapFundusDataset warps the frame's lens into a
same-cluster frame before the transform).

cls mirrors informative_frames/classify_frames.py (info split CSV, CLAHE/flip/
rot90 transforms via monai_preproc cls_*_transforms, EfficientNet-B0 1-logit
head, class-weighted sampler, BCEWithLogitsLoss, Adam + StepLR, val
PR-AUC/ROC-AUC/acc/F1, best-PR-AUC cls_fold_<fold>.pth + log). In "special" mode
SwapClsDataset swaps the background and keeps the DONOR lens frame's label, so
the informative label stays true.

Everything happens inside this folder: results/<stage>/<mode>/<config>/fold_<fold>/
and results/metrics_best_checkpoints.csv (with a stage column) holding the val
metrics of each run's best checkpoint.

    python -u -m lens_swap_train.train --stage both --folds 0 1 2 3 4
    python -u -m lens_swap_train.train --stage cls --folds 0 --img_sizes 128 --epochs 5
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import models as tv_models

from cropping.segmentation_pipeline import get_transforms
from cropping.train_segmentation import load_fold, seed_everything
from monai_preproc.transforms import cls_train_transforms, cls_val_transforms

from .data import SwapClsDataset, SwapFundusDataset

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_IMG_SIZES = (256, 128)
# seg models (the only thing that differs from cropping/, which uses UnetPlusPlus-b4@768);
# cls always uses EfficientNet-B0. Run names: f"{tag}_b0_{img_size}" / f"cls_b0_{img_size}"
SEG_ARCHS = {"unet": "unet", "unetpp": "unetpp"}
MODES = ("special", "normal")  # experimental lens-swap runs first


def build_model(arch, encoder_name="efficientnet-b0", encoder_weights="imagenet"):
    ctor = smp.Unet if arch == "unet" else smp.UnetPlusPlus
    return ctor(encoder_name=encoder_name, encoder_weights=encoder_weights,
                in_channels=3, classes=1)


def save_augmentation_preview(train_df, img_dir, img_size, out_dir, swap, n=4, seed=42):
    """Preview of the actual training inputs (after get_transforms(train=True)),
    as the model sees them, mask contour in red: top row normal samples, bottom
    row lens-swapped samples (special mode only). <out_dir>/vis/augmentation_preview.png"""
    ds_plain = SwapFundusDataset(train_df, img_dir, get_transforms(True, img_size),
                                 swap=False, seed=seed)
    idx = np.random.RandomState(seed).choice(len(ds_plain), size=min(n, len(ds_plain)),
                                            replace=False)
    rows = [("normal", ds_plain)]
    if swap:
        rows.append(("lens-swap", SwapFundusDataset(
            train_df, img_dir, get_transforms(True, img_size), swap=True, seed=seed)))
    fig, axes = plt.subplots(len(rows), len(idx), figsize=(3 * len(idx), 3 * len(rows)),
                             squeeze=False)
    for r, (tag, ds) in enumerate(rows):
        for c, i in enumerate(idx):
            img, mask = ds[int(i)]
            img = img.permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) \
                + np.array([0.485, 0.456, 0.406])
            ax = axes[r][c]
            ax.imshow(img.clip(0, 1))
            ax.contour(mask[0].numpy(), levels=[0.5], colors="red", linewidths=1.2)
            ax.set_title(f"{tag} #{i}", fontsize=8)
            ax.axis("off")
    out_path = Path(out_dir) / "vis" / "augmentation_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_one(arch, fold, ann_csv, splits_csv, img_dir, out_dir, swap, epochs=40,
              batch_size=4, lr=1e-4, patience=3, amp=False, num_workers=4,
              img_size=DEFAULT_IMG_SIZES[0], device=None, seed=42, log=print):
    """One training run, mirroring cropping.train_segmentation.main per fold:
    same folds, transforms, loss, optimizer, AMP, val micro-IoU and
    best-val-IoU checkpointing (seg_fold_<fold>.pth + seg_fold_<fold>_log.json).
    On top of cropping: early stopping (patience, 0 disables) and TensorBoard
    logging under <out_dir>/runs/fold_<fold>/."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_fold(ann_csv, splits_csv, fold)
    log(f"fold={fold} mode={'special' if swap else 'normal'}: {len(train_df)} train / "
        f"{len(val_df)} val frames (img_size={img_size}, arch={arch})")

    train_ds = SwapFundusDataset(train_df, img_dir, get_transforms(True, img_size),
                                swap=swap, seed=seed)
    val_ds = SwapFundusDataset(val_df, img_dir, get_transforms(False, img_size),
                               swap=False, seed=seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)

    preview = save_augmentation_preview(train_df, img_dir, img_size, out_dir, swap, seed=seed)
    log(f"   -> training-input preview saved to {preview}")

    model = build_model(arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model_save_path = out_dir / f"seg_fold_{fold}.pth"
    log_path = out_dir / f"seg_fold_{fold}_log.json"
    writer = SummaryWriter(log_dir=str(out_dir / "runs" / f"fold_{fold}"))

    best_iou = -1.0
    best_epoch = -1
    since_best = 0
    history = []
    for epoch in range(epochs):
        model.train()
        train_loss = []
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(imgs), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss.append(loss.item())

        model.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=use_amp):
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                pred = (torch.sigmoid(model(imgs)) > 0.5).long()
                s = smp.metrics.get_stats(pred, masks.long(), mode="binary")
                tp += s[0].sum(); fp += s[1].sum(); fn += s[2].sum(); tn += s[3].sum()
        iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro").item()
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_loss)),
                        "val_iou": iou})
        writer.add_scalar("train/loss", history[-1]["train_loss"], epoch)
        writer.add_scalar("val/iou", iou, epoch)
        log(f"Fold {fold} | Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {history[-1]['train_loss']:.4f} | Val IoU: {iou:.4f}")

        if iou > best_iou:
            best_iou, best_epoch, since_best = iou, epoch, 0
            torch.save(model.state_dict(), model_save_path)
            writer.add_scalar("best/val_iou", best_iou, epoch)
            log(f"   -> New Best IoU! Saved {model_save_path}")
        else:
            since_best += 1
            if patience > 0 and since_best >= patience:
                log(f"   -> early stopping: val IoU did not improve for {patience} epochs")
                break
    writer.close()

    with open(log_path, "w") as f:
        json.dump({"fold": fold, "epochs": epochs, "epochs_run": len(history),
                   "best_epoch": best_epoch, "best_val_iou": best_iou,
                   "history": history}, f, indent=2)
    log(f"Finished fold={fold} after {len(history)}/{epochs} epochs. "
        f"Best Val IoU: {best_iou:.4f} (epoch {best_epoch + 1})")
    return {"fold": fold, "best_val_iou": best_iou, "best_epoch": best_epoch,
            "epochs_run": len(history), "model": str(model_save_path)}


def evaluate_best(arch, fold, ann_csv, splits_csv, img_dir, model_path, batch_size=4,
                  num_workers=4, img_size=DEFAULT_IMG_SIZES[0], device=None, log=print):
    """Mirror of cropping.evaluate_segmentation on one fold's val split:
    per-image tp/fp/fn/tn via smp.metrics.get_stats, IoU/Dice/acc (micro + macro)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_df = load_fold(ann_csv, splits_csv, fold)[1]
    val_ds = SwapFundusDataset(val_df, img_dir, get_transforms(False, img_size),
                               swap=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    model = build_model(arch, encoder_weights=None).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    per_image = []
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            pred = (torch.sigmoid(model(imgs)) > 0.5).long()
            s = smp.metrics.get_stats(pred, masks.long(), mode="binary")
            for i in range(imgs.size(0)):
                per_image.append((s[0][i].item(), s[1][i].item(), s[2][i].item(),
                                  s[3][i].item()))

    def m(tp, fp, fn, tn, eps=1e-7):
        return {"iou": tp / (tp + fp + fn + eps),
                "dice": 2 * tp / (2 * tp + fp + fn + eps),
                "acc": (tp + tn) / (tp + fp + fn + tn + eps)}

    micro = m(sum(p[0] for p in per_image), sum(p[1] for p in per_image),
              sum(p[2] for p in per_image), sum(p[3] for p in per_image))
    macro = {k: float(np.mean([m(*p)[k] for p in per_image])) for k in ("iou", "dice", "acc")}
    return {"val_iou": float(micro["iou"]), "val_dice": float(micro["dice"]),
            "val_acc": float(micro["acc"]), "val_iou_macro": macro["iou"],
            "val_dice_macro": macro["dice"], "val_acc_macro": macro["acc"]}


def build_cls_model(pretrained=True):
    """EfficientNet-B0 with a 1-logit head, as in monai_preproc.models.build_cls_model
    (informative_frames.classify_frames.py uses B4; B0 is enough here)."""
    model = tv_models.efficientnet_b0(
        weights=tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)
    return model


def load_info_fold(info_split_csv, fold, split):
    df = pd.read_csv(info_split_csv)
    return df[(df["fold"] == fold) & (df["split"] == split)].reset_index(drop=True)


def train_cls_one(fold, info_split_csv, cls_img_dir, ellipses_csv, out_dir, swap,
                  img_size, epochs=10, batch_size=16, lr=1e-4, patience=3, k=10,
                  num_workers=4, device=None, seed=42, log=print):
    """One cls run, mirroring informative_frames/classify_frames.py: same split CSV,
    same CLAHE/flip/rot90 transforms (monai_preproc cls_*_transforms mirror them),
    EfficientNet-B0 1-logit head, class-weighted sampler, BCEWithLogitsLoss, Adam +
    StepLR(3, 0.1), val PR-AUC/ROC-AUC/acc/F1, best-PR-AUC checkpoint
    cls_fold_<fold>.pth + log json. On top: early stopping (patience) + TensorBoard.
    swap=True swaps the lens into a same-cluster frame; the LABEL stays the donor
    lens frame's label (SwapClsDataset)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_info_fold(info_split_csv, fold, "train")
    val_df = load_info_fold(info_split_csv, fold, "val")
    train_ds = SwapClsDataset(train_df, cls_img_dir, ellipses_csv,
                              cls_train_transforms(img_size), swap=swap, k=k, seed=seed)
    val_ds = SwapClsDataset(val_df, cls_img_dir, ellipses_csv,
                            cls_val_transforms(img_size), swap=False, k=k, seed=seed)
    log(f"fold={fold} cls mode={'special' if swap else 'normal'}: {len(train_ds)} train / "
        f"{len(val_ds)} val crops (img_size={img_size}, efficientnet-b0)")

    # weights from the dataset AFTER dropping rows without a predicted ellipse
    train_labels = train_ds.df["label"].to_numpy()
    counts = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
    weights = torch.from_numpy(np.array([1.0 / counts[t] for t in train_labels]))
    sampler = WeightedRandomSampler(weights.type("torch.DoubleTensor"), len(weights))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)

    model = build_cls_model().to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    writer = SummaryWriter(log_dir=str(out_dir / "runs" / f"fold_{fold}"))
    model_save_path = out_dir / f"cls_fold_{fold}.pth"
    log_path = out_dir / f"cls_fold_{fold}_log.json"

    best_pr_auc, best_epoch, since_best, history = -1.0, -1, 0, []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device).float().view(-1, 1)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            running += loss.item()
        t_loss = running / len(train_loader)

        model.eval()
        y_true, y_probs, v_loss = [], [], 0.0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device).float().view(-1, 1)
                out = model(imgs)
                v_loss += criterion(out, lbls).item()
                y_probs.extend(torch.sigmoid(out).cpu().numpy())
                y_true.extend(lbls.cpu().numpy())
        v_loss /= len(val_loader)
        y_true, y_probs = np.array(y_true), np.array(y_probs)
        y_pred = (y_probs > 0.5).astype(float)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else 0.5
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = auc(r_curve, p_curve)
        history.append({"epoch": epoch, "train_loss": float(t_loss), "val_loss": float(v_loss),
                        "acc": float(acc), "f1": float(f1), "roc_auc": float(roc),
                        "pr_auc": float(pr_auc)})
        writer.add_scalar("Loss/train", t_loss, epoch)
        writer.add_scalar("Metrics/PR_AUC", pr_auc, epoch)
        writer.add_scalar("Metrics/ROC_AUC", roc, epoch)
        scheduler.step()
        log(f"Fold {fold} Ep {epoch + 1}/{epochs} | PR-AUC {pr_auc:.4f} | ROC-AUC {roc:.4f} | "
            f"F1 {f1:.4f} | Loss {v_loss:.4f}")

        if pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, since_best = pr_auc, epoch, 0
            torch.save(model.state_dict(), model_save_path)
            writer.add_scalar("best/PR_AUC", best_pr_auc, epoch)
            log(f"   -> New Best PR-AUC! Saved {model_save_path}")
        else:
            since_best += 1
            if patience > 0 and since_best >= patience:
                log(f"   -> early stopping: PR-AUC did not improve for {patience} epochs")
                break
    writer.close()
    with open(log_path, "w") as f:
        json.dump({"fold": fold, "epochs": epochs, "epochs_run": len(history),
                   "best_epoch": best_epoch, "best_val_pr_auc": best_pr_auc,
                   "history": history}, f, indent=2)
    return {"fold": fold, "best_val_pr_auc": best_pr_auc, "best_epoch": best_epoch,
            "epochs_run": len(history), "model": str(model_save_path)}


def evaluate_cls_best(fold, info_split_csv, cls_img_dir, ellipses_csv, model_path,
                      img_size, batch_size=16, num_workers=4, device=None, seed=42):
    """Mirror of classify_frames' val metrics for the best cls checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_df = load_info_fold(info_split_csv, fold, "val")
    val_ds = SwapClsDataset(val_df, cls_img_dir, ellipses_csv, cls_val_transforms(img_size),
                            swap=False, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    model = build_cls_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    y_true, y_probs = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            out = model(imgs.to(device))
            y_probs.extend(torch.sigmoid(out).cpu().numpy())
            y_true.extend(lbls.numpy())
    y_true, y_probs = np.array(y_true), np.array(y_probs)
    y_pred = (y_probs > 0.5).astype(float)
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
    return {"val_pr_auc": float(auc(r_curve, p_curve)),
            "val_roc_auc": float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.5,
            "val_acc": float(accuracy_score(y_true, y_pred)),
            "val_f1": float(f1_score(y_true, y_pred, zero_division=0))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["seg", "cls", "both"], default="both")
    ap.add_argument("--folds", type=int, nargs="+", default=[0],
                    help="fold indices to run, e.g. --folds 0 1 2 3 4 for all 5 folds")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3,
                    help="Early stopping patience on top of cropping's loop; 0 disables.")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=10, help="number of lens-size clusters for the swap groups (seg and cls)")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES),
                    help="which runs to execute, e.g. --modes normal (to re-run only the baselines)")
    ap.add_argument("--img_sizes", type=int, nargs="+", default=list(DEFAULT_IMG_SIZES),
                    help="input resolutions to train, e.g. --img_sizes 256 128")
    ap.add_argument("--ann_csv", type=str, default="cropping/annotations_cropping_2025.csv")
    ap.add_argument("--splits_csv", type=str, default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--img_dir", type=str, default="cropping/frames_to_annotate_larger")
    ap.add_argument("--info_split_csv", type=str,
                    default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--cls_img_dir", type=str,
                    default="data/informative_frames/frames_raw_extract")
    ap.add_argument("--ellipses_csv", type=str, default=str(RESULTS_DIR / "lens_ellipses.csv"),
                    help="lens ellipses for the cls frames, from predict_ellipses.py")
    ap.add_argument("--cls_epochs", type=int, default=10)
    ap.add_argument("--cls_batch_size", type=int, default=16)
    ap.add_argument("--out_dir", type=str, default=str(RESULTS_DIR))
    args = ap.parse_args(argv)

    stages = ["seg", "cls"] if args.stage == "both" else [args.stage]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in args.folds:
        for mode in args.modes:
            for img_size in args.img_sizes:
                if "seg" in stages:
                    for tag, arch in SEG_ARCHS.items():
                        cfg_name = f"{tag}_b0_{img_size}"
                        run_dir = out_root / "seg" / mode / cfg_name / f"fold_{fold}"
                        res = train_one(arch, fold, args.ann_csv, args.splits_csv,
                                        args.img_dir, run_dir, swap=(mode == "special"),
                                        epochs=args.epochs, batch_size=args.batch_size,
                                        lr=args.lr, patience=args.patience, amp=args.amp,
                                        num_workers=args.num_workers, img_size=img_size,
                                        seed=args.seed)
                        metrics = evaluate_best(arch, fold, args.ann_csv, args.splits_csv,
                                                args.img_dir, res["model"],
                                                batch_size=args.batch_size,
                                                num_workers=args.num_workers, img_size=img_size)
                        rows.append({"stage": "seg", "model": cfg_name, "mode": mode,
                                     "fold": fold, "best_epoch": res["best_epoch"] + 1,
                                     "epochs_run": res["epochs_run"],
                                     "checkpoint": res["model"], **metrics})
                        print(f"fold {fold} seg {cfg_name} / {mode}: best epoch "
                              f"{res['best_epoch'] + 1} IoU {metrics['val_iou']:.4f} "
                              f"Dice {metrics['val_dice']:.4f} Acc {metrics['val_acc']:.4f}")
                if "cls" in stages:
                    cfg_name = f"cls_b0_{img_size}"
                    run_dir = out_root / "cls" / mode / cfg_name / f"fold_{fold}"
                    res = train_cls_one(fold, args.info_split_csv, args.cls_img_dir,
                                        args.ellipses_csv, run_dir,
                                        swap=(mode == "special"), img_size=img_size,
                                        epochs=args.cls_epochs,
                                        batch_size=args.cls_batch_size, lr=args.lr,
                                        patience=args.patience, k=args.k,
                                        num_workers=args.num_workers, seed=args.seed)
                    metrics = evaluate_cls_best(fold, args.info_split_csv, args.cls_img_dir,
                                                args.ellipses_csv, res["model"], img_size,
                                                batch_size=args.cls_batch_size,
                                                num_workers=args.num_workers, seed=args.seed)
                    rows.append({"stage": "cls", "model": cfg_name, "mode": mode,
                                 "fold": fold, "best_epoch": res["best_epoch"] + 1,
                                 "epochs_run": res["epochs_run"],
                                 "checkpoint": res["model"], **metrics})
                    print(f"fold {fold} cls {cfg_name} / {mode}: best epoch "
                          f"{res['best_epoch'] + 1} PR-AUC {metrics['val_pr_auc']:.4f} "
                          f"ROC-AUC {metrics['val_roc_auc']:.4f}")

    csv_path = out_root / "metrics_best_checkpoints.csv"
    if csv_path.exists():  # merge: replace rows of re-run (stage, model, mode, fold) combos
        old = pd.read_csv(csv_path)
        if "stage" not in old.columns:
            old["stage"] = "seg"
        keys = [(r["stage"], r["model"], r["mode"], r["fold"]) for r in rows]
        old = old[~old.apply(lambda r: (r["stage"], r["model"], r["mode"], r["fold"]) in keys,
                             axis=1)]
        rows = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_dict("records")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"wrote {csv_path} ({len(rows)} rows total)")
    return rows


if __name__ == "__main__":
    main()
