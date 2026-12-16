"""Training loops for the preproc experiments (seg + cls), functions only --
the callable entry points are run_seg_grid.py and run_cls_grid.py.

Both stages mirror the old defaults exactly: fold i trains on the rows
fold==i & split=="train" and validates on fold==i & split=="val" (never seen in
training), one run per fold, seed 42.

seg (train_seg): smp.Unet ("unet") or smp.UnetPlusPlus ("unetpp") with an
ImageNet-pretrained EfficientNet encoder, the cropping/ albumentations
transforms, smp DiceLoss(BINARY_MODE, from_logits=True), Adam(lr), optional
AMP, best-val-micro-IoU checkpoint seg_fold_<fold>.pth (+ .json sidecar),
TensorBoard (<out_dir>/runs/fold_<fold>), early stopping (patience, 0
disables) and a 2x5 visualization saved on every new best val IoU
(<out_dir>/vis/fold<fold>_best_epoch<e>.png). mode="special" (default)
lens-swaps the training samples into same-cluster host frames; val is never
swapped.

cls (train_cls): torchvision EfficientNet with a 1-logit head on the seg crops
(train crops from the lens-swapped crop set in special mode, val crops always
from the plain set), class-weighted sampler, BCEWithLogitsLoss, Adam + StepLR,
best-val-PR-AUC checkpoint cls_fold_<fold>.pth (+ .json sidecar), TensorBoard
and early stopping. No per-model plots for cls.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import segmentation_models_pytorch as smp
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from cropping.train_segmentation import seed_everything

from .configs import PreprocConfig
from .data import ClsDataset, SegDataset, build_cls_samples, load_seg_fold
from .models import build_cls_model, build_seg_model, save_checkpoint
from .transforms import (IMAGENET_MEAN, IMAGENET_STD, cls_train_transforms, cls_val_transforms,
                         seg_train_transforms, seg_val_transforms)


def save_improvement_plot(model, val_loader, out_path, n_images=5, device=None, writer=None, epoch=None):
    """2 x n_images visualization for a new best val IoU: top row the val images,
    bottom row the same images with everything outside the predicted mask blacked
    out. Also logged to TensorBoard if a writer is given."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    imgs, _ = next(iter(val_loader))
    imgs = imgs[:n_images].to(device)
    with torch.no_grad():
        pred = torch.sigmoid(model(imgs)) > 0.5
    mean = torch.tensor(IMAGENET_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=imgs.device).view(1, 3, 1, 1)
    orig = (imgs * std + mean).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    masked = orig * pred[:, 0].cpu().numpy()[..., None]
    fig, axes = plt.subplots(2, n_images, figsize=(3 * n_images, 6.2), squeeze=False)
    for i in range(n_images):
        has = i < len(orig)
        axes[0][i].imshow(orig[i] if has else np.zeros((imgs.shape[-1], imgs.shape[-1], 3)))
        axes[0][i].axis("off")
        axes[1][i].imshow(masked[i] if has else np.zeros((imgs.shape[-1], imgs.shape[-1], 3)))
        axes[1][i].axis("off")
    fig.suptitle("top: val image | bottom: prediction mask (outside black)")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if writer is not None and epoch is not None:
        writer.add_figure("val/best_masked", fig, global_step=epoch)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def train_seg(cfg: PreprocConfig, fold, ann_csv, splits_csv, img_dir, out_dir, mode=None,
              epochs=None, batch_size=None, lr=None, patience=None, k=None, amp=False,
              num_workers=4, device=None, seed=42, log=print):
    """One seg training run on fold `fold` (see module docstring)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)
    mode = cfg.mode if mode is None else mode
    epochs = cfg.epochs if epochs is None else epochs
    batch_size = cfg.batch_size if batch_size is None else batch_size
    lr = cfg.lr if lr is None else lr
    patience = cfg.patience if patience is None else patience
    k = cfg.k if k is None else k
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_seg_fold(ann_csv, splits_csv, fold)
    train_ds = SegDataset(train_df, img_dir, seg_train_transforms(cfg.seg_img_size),
                          swap=(mode == "special"), k=k, seed=seed)
    val_ds = SegDataset(val_df, img_dir, seg_val_transforms(cfg.seg_img_size), swap=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"fold {fold}: empty train ({len(train_ds)}) or val ({len(val_ds)}) "
                           f"after dropping missing files -- check --img_dir {img_dir}")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=pin)
    log(f"fold={fold} mode={mode}: {len(train_ds)} train / {len(val_ds)} val frames "
        f"(img_size={cfg.seg_img_size}, arch={cfg.seg_arch}/{cfg.seg_backbone}, pretrained={cfg.pretrained})")

    model = build_seg_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(log_dir=str(out_dir / "runs" / f"fold_{fold}"))
    model_path = out_dir / f"seg_fold_{fold}.pth"
    best_iou, best_epoch, since_best, history = -1.0, -1, 0, []
    for epoch in range(epochs):
        model.train()
        losses = []
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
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
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                pred = (torch.sigmoid(model(imgs)) > 0.5).long()
                s = smp.metrics.get_stats(pred, masks.long(), mode="binary")
                tp += s[0].sum(); fp += s[1].sum(); fn += s[2].sum(); tn += s[3].sum()
        iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro").item()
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


def train_cls(cfg: PreprocConfig, fold, info_split_csv, train_crops_dir, val_crops_dir, out_dir,
              epochs=None, batch_size=None, lr=None, patience=None, amp=False,
              num_workers=4, device=None, seed=42, log=print):
    """One cls training run on fold `fold` over the seg crops (see module docstring)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    seed_everything(seed)
    epochs = cfg.cls_epochs if epochs is None else epochs
    batch_size = cfg.cls_batch_size if batch_size is None else batch_size
    lr = cfg.lr if lr is None else lr
    patience = cfg.patience if patience is None else patience
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = build_cls_samples(fold, "train", train_crops_dir, info_split_csv)
    val_samples = build_cls_samples(fold, "val", val_crops_dir, info_split_csv)
    if not train_samples or not val_samples:
        raise RuntimeError(f"fold {fold}: empty train ({len(train_samples)}) or val ({len(val_samples)}) "
                           f"-- check the crops dirs {train_crops_dir} / {val_crops_dir}")
    train_labels = np.array([y for _, y in train_samples])
    class_count = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
    samples_weight = torch.from_numpy(np.array([1.0 / class_count[t] for t in train_labels]))
    sampler = WeightedRandomSampler(samples_weight.type("torch.DoubleTensor"), len(samples_weight))
    pin = device.type == "cuda"
    train_loader = DataLoader(ClsDataset(train_samples, cls_train_transforms(cfg.cls_img_size)),
                              batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(ClsDataset(val_samples, cls_val_transforms(cfg.cls_img_size)),
                            batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    log(f"fold={fold}: {len(train_samples)} train / {len(val_samples)} val crops "
        f"(cls: {cfg.cls_arch}/{cfg.cls_backbone} @ {cfg.cls_img_size}, pretrained={cfg.pretrained})")

    model = build_cls_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(log_dir=str(out_dir / "runs" / f"fold_{fold}"))
    model_path = out_dir / f"cls_fold_{fold}.pth"
    best_pr_auc, best_epoch, since_best, history = -1.0, -1, 0, []
    for epoch in range(epochs):
        model.train()
        losses = []
        for imgs, lbls in train_loader:
            imgs = imgs.to(device)
            lbls = lbls.to(device).float().view(-1, 1)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(imgs), lbls)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        model.eval()
        y_true, y_probs = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=use_amp):
            for imgs, lbls in val_loader:
                imgs = imgs.to(device)
                out = model(imgs)
                y_probs.extend(torch.sigmoid(out).view(-1).cpu().numpy())
                y_true.extend(lbls.numpy())
        y_true, y_probs = np.array(y_true), np.array(y_probs)
        y_pred = (y_probs > 0.5).astype(float)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        roc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else 0.5
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = float(auc(r_curve, p_curve))
        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": mean_loss, "val_pr_auc": pr_auc,
                        "val_roc_auc": float(roc), "val_f1": float(f1), "val_acc": float(acc)})
        writer.add_scalar("train/loss", mean_loss, epoch)
        writer.add_scalar("val/pr_auc", pr_auc, epoch)
        writer.add_scalar("val/roc_auc", float(roc), epoch)
        writer.add_scalar("val/f1", float(f1), epoch)
        writer.add_scalar("val/acc", float(acc), epoch)
        log(f"fold {fold} epoch {epoch + 1}/{epochs} | train loss {mean_loss:.4f} | "
            f"val PR-AUC {pr_auc:.4f} | ROC-AUC {roc:.4f} | F1 {f1:.4f}")

        if pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, since_best = pr_auc, epoch, 0
            save_checkpoint(model, cfg, model_path)
            writer.add_scalar("best/val_pr_auc", best_pr_auc, epoch)
            log(f"   -> new best val PR-AUC {best_pr_auc:.4f}: saved {model_path.name}")
        else:
            since_best += 1
            if patience > 0 and since_best >= patience:
                log(f"   -> early stopping: val PR-AUC did not improve for {patience} epochs")
                break
    writer.close()
    log(f"fold {fold} finished after {len(history)}/{epochs} epochs | best val PR-AUC {best_pr_auc:.4f} "
        f"(epoch {best_epoch + 1})")
    return {"fold": fold, "best_val_pr_auc": best_pr_auc, "best_epoch": best_epoch,
            "epochs_run": len(history), "model": str(model_path), "history": history}
