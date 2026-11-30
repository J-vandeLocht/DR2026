"""Train the informative-frame selection model for Paxos2025 (architecture search).

One run per fold: fold i trains on the rows with fold==i & split=="train" of the split
CSV (split_info_5fold_paxos2025_from_q5v3.csv, built by cropping/make_splits_from_q5v3.py)
and validates on fold==i & split=="val", so the val frames of fold i were never seen
during training. The training images are the frames cropped by
informative_frames/crop_frames.py (<img_base>/frames_cropped/<label>/<filename>, each
cropped by the fold model of its own val fold).

The model comes from a SelectorConfig (informative_frames/configs.py): arch
"efficientnet" is the original EfficientNet-B4 classifier; arch "unet"/"unetpp" are
smp.Unet / smp.UnetPlusPlus with a 1-channel output map, trained with per-pixel BCE
against the frame label broadcast over the whole map (dense_target) -- the frame score
is the mean sigmoid of the map, so unet and unet++ can be searched like any classifier.
The best-val-PR-AUC model is saved to <models_dir>/cls_fold_<fold>.pth with a
cls_fold_<fold>.json config sidecar (consumed by evaluate_classification.py and
extract_inf_frames.py, which rebuild the exact arch from the sidecar), confusion
matrices to <models_dir>/Selection_<config>_fold<fold>_<timestamp>_cm_epoch_<e>.png, a
per-epoch log to <models_dir>/cls_fold_<fold>_log.json, TensorBoard logs to runs/.

Run one fold from the repo root:
    python -u -m informative_frames.classify_frames --fold 0                      # EfficientNet-B4 baseline
    python -u -m informative_frames.classify_frames --fold 0 --config unetpp_b4_512
All 5 folds: sbatch scripts/train_classify.sh; full arch grid: sbatch scripts/classify_sweep.sh
"""

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_curve, auc, confusion_matrix,
                             precision_score, recall_score)

from misc.utils import apply_clahe_cv2
from .configs import ARCHS, SelectorConfig, is_seg_arch, load_grid
from .models import build_selector, dense_target, save_checkpoint, scores_from_output


class FrameDataset(Dataset):
    """samples: list of (image_path, label); loads with PIL like datasets.ImageFolder."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, index):
        path, y = self.samples[index]
        x = Image.open(path).convert("RGB")
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.samples)


def split_csv(split_dir):
    return Path(split_dir) / "split_info_5fold_paxos2025_from_q5v3.csv"


def cropped_dir(img_base):
    return Path(img_base) / "frames_cropped"


def build_samples(fold, split, img_base, split_dir):
    """(path, label) pairs for one fold+split."""
    df = pd.read_csv(split_csv(split_dir))
    df = df[(df["fold"] == fold) & (df["split"] == split)]
    folder = cropped_dir(img_base)
    samples = []
    n_missing = 0
    for row in df.itertuples():
        path = folder / str(int(row.label)) / row.filename
        if path.exists():
            samples.append((path, int(row.label)))
        else:
            n_missing += 1
    print(f"  fold={fold} {split}: {len(df)} rows in {split_csv(split_dir).name}, "
          f"{len(df) - n_missing} found in {folder}"
          + (f", {n_missing} missing" if n_missing else ""))
    return samples


def get_train_transforms(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Lambda(apply_clahe_cv2),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def get_val_transforms(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Lambda(apply_clahe_cv2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def save_train_batch_plots(train_loader, out_dir, n_batches=10, max_images=8):
    """Plot the first n_batches training batches exactly as the model sees them: after
    the augmentations, CLAHE and normalization (denormalized for display), with the
    frame label as title. One PNG per batch: <out_dir>/batch_<nn>.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for b, (imgs, labels) in enumerate(train_loader):
        if b >= n_batches:
            break
        imgs = imgs[:max_images]
        labels = labels[:max_images]
        imgs = imgs * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        imgs = imgs.permute(0, 2, 3, 1).clamp(0, 1).numpy()
        fig, axes = plt.subplots(1, len(imgs), figsize=(3 * len(imgs), 3.4))
        if len(imgs) == 1:
            axes = [axes]
        for ax, img, label in zip(axes, imgs, labels):
            ax.imshow(img)
            ax.set_title(f"label {int(label)}", fontsize=10)
            ax.axis("off")
        fig.suptitle(f"Training batch {b} of fold 0 (as seen by the model)")
        fig.tight_layout()
        fig.savefig(out_dir / f"batch_{b:02d}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved += 1
    print(f"Saved {saved} training-batch plots to {out_dir}")


def save_confusion_matrix(y_true, y_pred, epoch, run_name, models_dir):
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted (1=Informative, 0=Non-Informative)')
    plt.ylabel('Actual (1=Informative, 0=Non-Informative)')
    plt.title(f'CM - {run_name} - Epoch {epoch}')
    plt.savefig(os.path.join(models_dir, f"{run_name}_cm_epoch_{epoch:03d}.png"))
    plt.close()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_fold(cfg, fold, img_base, split_dir, models_dir, epochs=None, batch_size=None, lr=None,
               num_workers=4, device=None, seed=42, vis_dir=None, tb_dir=None, pretrained=True,
               log=print):
    """Train one fold of one selector config; returns a result dict (model path,
    log path, best val PR-AUC, per-epoch history). Checkpoint: <models_dir>/cls_fold_<fold>.pth
    + .json sidecar; per-epoch log: cls_fold_<fold>_log.json."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    epochs = cfg.epochs if epochs is None else epochs
    batch_size = cfg.batch_size if batch_size is None else batch_size
    lr = cfg.lr if lr is None else lr
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"Selection_{cfg.name}_fold{fold}_{timestamp}"
    writer = SummaryWriter(log_dir=str((Path(tb_dir) if tb_dir else Path("runs")) / run_name))
    log(f"--- {run_name} on {device} (arch={cfg.arch}, encoder={cfg.encoder_name}, img_size={cfg.img_size}) ---")

    train_samples = build_samples(fold, "train", img_base, split_dir)
    val_samples = build_samples(fold, "val", img_base, split_dir)
    assert train_samples and val_samples, "empty train or val split -- check --img_base/--split_dir"

    train_labels = np.array([y for _, y in train_samples])
    class_sample_count = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
    weight = 1. / class_sample_count
    samples_weight = torch.from_numpy(np.array([weight[t] for t in train_labels]))
    sampler = WeightedRandomSampler(samples_weight.type('torch.DoubleTensor'), len(samples_weight))

    train_loader = DataLoader(FrameDataset(train_samples, get_train_transforms(cfg.img_size)),
                              batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    val_loader = DataLoader(FrameDataset(val_samples, get_val_transforms(cfg.img_size)),
                            batch_size=batch_size, shuffle=False, num_workers=num_workers)

    if fold == 0 and vis_dir is not None:
        save_train_batch_plots(train_loader, vis_dir, n_batches=10, max_images=min(batch_size, 8))

    model = build_selector(cfg, pretrained=pretrained).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    best_pr_auc = 0.0
    best_epoch = -1
    history = []
    model_save_path = models_dir / f"cls_fold_{fold}.pth"
    log_path = models_dir / f"cls_fold_{fold}_log.json"

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, lbls in tqdm(train_loader, desc=f"F{fold} Ep {epoch} Train"):
            imgs, lbls = imgs.to(device), lbls.to(device).float()
            optimizer.zero_grad()
            out = model(imgs)
            if is_seg_arch(cfg.arch):
                loss = criterion(out, dense_target(lbls, *imgs.shape[2:]))
            else:
                loss = criterion(out, lbls.view(-1, 1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        t_loss = running_loss / len(train_loader)

        model.eval()
        y_true, y_probs, v_loss = [], [], 0.0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device).float()
                outputs = model(imgs)
                if is_seg_arch(cfg.arch):
                    v_loss += criterion(outputs, dense_target(lbls, *imgs.shape[2:])).item()
                else:
                    v_loss += criterion(outputs, lbls.view(-1, 1)).item()
                y_probs.extend(scores_from_output(outputs, cfg.arch).cpu().numpy())
                y_true.extend(lbls.cpu().numpy())
        v_loss /= len(val_loader)
        y_true, y_probs = np.array(y_true), np.array(y_probs)
        y_pred = (y_probs > 0.5).astype(float)

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else 0.5
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = auc(r_curve, p_curve)

        scheduler.step()
        log(f"Fold {fold} Ep {epoch} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f} | Loss: {v_loss:.4f}")
        history.append({"epoch": epoch, "train_loss": float(t_loss), "val_loss": float(v_loss),
                        "acc": float(acc), "f1": float(f1), "precision": float(prec), "recall": float(rec),
                        "roc_auc": float(roc_auc), "pr_auc": float(pr_auc)})

        writer.add_scalar('Loss/train', t_loss, epoch)
        writer.add_scalar('Loss/val', v_loss, epoch)
        writer.add_scalar('Metrics/Accuracy', acc, epoch)
        writer.add_scalar('Metrics/F1', f1, epoch)
        writer.add_scalar('Metrics/Precision', prec, epoch)
        writer.add_scalar('Metrics/Recall', rec, epoch)
        writer.add_scalar('Metrics/ROC_AUC', roc_auc, epoch)
        writer.add_scalar('Metrics/PR_AUC', pr_auc, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_epoch = epoch
            save_checkpoint(model, cfg, model_save_path)
            save_confusion_matrix(y_true, y_pred, epoch, run_name, models_dir)

    writer.close()
    with open(log_path, "w") as f:
        json.dump({"fold": fold, "epochs": epochs, "epochs_run": len(history),
                   "best_epoch": best_epoch, "best_val_pr_auc": best_pr_auc,
                   "config": cfg.to_dict(), "history": history}, f, indent=2)
    log(f"Finished fold={fold} after {len(history)}/{epochs} epochs. "
        f"Best val PR-AUC: {best_pr_auc:.4f} (epoch {best_epoch + 1}) -> {model_save_path}")
    return {"fold": fold, "config": cfg.name, "epochs_run": len(history), "best_epoch": best_epoch,
            "best_val_pr_auc": best_pr_auc, "model": str(model_save_path), "log": str(log_path),
            "history": history}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fold", type=int, required=True, help="Fold index 0..4 (its val part is held out).")
    parser.add_argument("--config", type=str, default=None,
                        help="Config name from the grid (--preset, default 'arch', e.g. unetpp_b4_512).")
    parser.add_argument("--preset", type=str, default="arch", help="Named grid for --config/--grid.")
    parser.add_argument("--grid", type=str, default=None, help="Optional JSON overriding/extending the grid.")
    parser.add_argument("--arch", type=str, default=None, choices=sorted(ARCHS),
                        help="Model architecture (default: efficientnet = the original B4 classifier).")
    parser.add_argument("--encoder_name", type=str, default=None,
                        help="smp encoder for unet/unetpp (default: efficientnet-b4).")
    parser.add_argument("--name", type=str, default=None, help="Run/config name (default: derived).")
    parser.add_argument("--img_base", type=str, default="data/informative_frames",
                        help="Base of the cropped frame folder frames_cropped.")
    parser.add_argument("--split_dir", type=str, default="informative_frames",
                        help="Dir with split_info_5fold_paxos2025_from_q5v3.csv.")
    parser.add_argument("--models_dir", type=str, default="informative_frames/models")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.config or args.grid:
        grid = load_grid(args.grid, preset=args.preset)
        cfg = grid[args.config] if args.config else next(iter(grid.values()))
        cfg = SelectorConfig(**cfg.to_dict())
    else:
        cfg = SelectorConfig(name=args.name or "custom",
                             arch=args.arch or "efficientnet",
                             encoder_name=args.encoder_name or "efficientnet-b4")
    if args.name:
        cfg.name = args.name
    if args.img_size:
        cfg.img_size = args.img_size

    return train_fold(cfg, args.fold, args.img_base, args.split_dir, args.models_dir,
                      epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      num_workers=args.num_workers, seed=args.seed,
                      vis_dir=Path("informative_frames") / "train_vis")


if __name__ == "__main__":
    main()
