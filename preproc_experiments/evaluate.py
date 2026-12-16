"""Evaluation for the preproc experiments, functions only (called by the grid
searches). All seg metrics are computed at a FIXED 768x768 resolution so configs
with different input sizes are directly comparable: the GT ellipse is rendered
at the native frame size and resized to 768x768 (nearest), and every predicted
probability mask is resized from the model's input size to 768x768 (bilinear)
before thresholding at 0.5 -- the same GT for every config.

Each seg checkpoint is evaluated two ways per val fold:
  raw       -- the thresholded mask as-is (circle in the trade-off plot)
  cc_ellipse-- largest connected component + ellipse fit on that CC, the same
               post-processing the extraction/cropping stage applies (X in the
               plot); the post-processing time is measured on the real predicted
               masks and reported as postproc_ms.

All RUNTIMES (latency_ms and postproc_ms) are measured on CPU only -- the
CC/ellipse post-processing is CPU (cv2), so measuring model latency on CPU too
keeps the trade-off plot a fair model-time vs postproc-time comparison,
regardless of the GPU used for training/inference.

Outputs per config in --out_dir: per_image_metrics.csv (per fold+frame IoU for
both variants + postproc ms) and summary.csv (per fold micro IoU raw/cc_ellipse,
n_images, plus the cost columns params/flops/latency_ms measured once on the
fold-0 model at the config's input size on CPU). cls: per_image_metrics.csv
(fold, filename, label, prob) and summary.csv (per fold
acc/f1/precision/recall/roc_auc/pr_auc + CPU cost columns).
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from .configs import PreprocConfig
from .data import ClsDataset, build_cls_samples, load_seg_fold
from .masks import fit_ellipse_on_cc
from .models import find_fold_checkpoint, load_cls_model, load_seg_model, measure_cost
from .transforms import cls_val_transforms, seg_val_transforms

EVAL_SIZE = 768  # fixed resolution all seg masks are compared at


def gt_mask_768(row, native_shape, size=EVAL_SIZE):
    """GT fundus ellipse rendered at the native frame size, resized to (size, size)
    with nearest interpolation -- the same GT for every config."""
    mask = np.zeros(native_shape[:2], dtype=np.float32)
    cv2.ellipse(mask, (int(row["center_x"]), int(row["center_y"])),
                (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, 1.0, -1)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


class _SegEvalDataset(Dataset):
    """Val frames at the model's input size + the GT mask at EVAL_SIZE."""

    def __init__(self, val_df, img_dir, img_size, size=EVAL_SIZE):
        self.img_dir = Path(img_dir)
        df = val_df.reset_index(drop=True)
        keep = [i for i, row in df.iterrows() if (self.img_dir / row["filename"]).exists()]
        if len(keep) < len(df):
            print(f"WARNING: {len(df) - len(keep)}/{len(df)} val frames not found in "
                  f"{self.img_dir} -- skipped")
        self.df = df.loc[keep].reset_index(drop=True)
        self.val_t = seg_val_transforms(img_size)
        self.size = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(str(self.img_dir / row["filename"]))
        if image is None:
            raise FileNotFoundError(f"unreadable image {self.img_dir / row['filename']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt = gt_mask_768(row, image.shape, self.size)
        x = self.val_t(image=image, mask=np.zeros(image.shape[:2], dtype=np.float32))["image"]
        return x, torch.from_numpy(gt), row["filename"]


def _counts(pred, gt):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return tp, fp, fn


def _iou(tp, fp, fn, eps=1e-7):
    return tp / (tp + fp + fn + eps)


def evaluate_seg(cfg: PreprocConfig, models_dir, ann_csv, splits_csv, img_dir, out_dir,
                 folds=(0, 1, 2, 3, 4), batch_size=8, num_workers=4, device=None, log=print):
    """Evaluate every fold checkpoint of one seg config at EVAL_SIZE, raw and
    cc_ellipse. Returns the summary DataFrame (one row per fold + cost columns)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_image_rows, summary_rows = [], []
    for fold in folds:
        try:
            ckpt = find_fold_checkpoint(models_dir, "seg_", fold)
        except FileNotFoundError:
            log(f"WARNING: no seg checkpoint for fold {fold} in {models_dir} -- fold skipped")
            continue
        _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
        ds = _SegEvalDataset(val_df, img_dir, cfg.seg_img_size)
        if len(ds) == 0:
            log(f"WARNING: no val frames for fold {fold} -- fold skipped")
            continue
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        model = load_seg_model(ckpt, device, cfg=cfg)
        model.eval()
        agg = {"tp_raw": 0, "fp_raw": 0, "fn_raw": 0, "tp_cc": 0, "fp_cc": 0, "fn_cc": 0}
        post_time, n_img = 0.0, 0
        with torch.no_grad():
            for imgs, gts, names in loader:
                imgs = imgs.to(device)
                probs = torch.sigmoid(model(imgs))[:, 0].float().cpu().numpy()
                for i in range(imgs.size(0)):
                    prob768 = cv2.resize(probs[i], (EVAL_SIZE, EVAL_SIZE),
                                         interpolation=cv2.INTER_LINEAR)
                    raw = (prob768 > 0.5)
                    gt = gts[i].numpy() > 0.5
                    t0 = time.perf_counter()
                    ell = fit_ellipse_on_cc(raw.astype(np.uint8)) > 0
                    dt = time.perf_counter() - t0
                    post_time += dt
                    n_img += 1
                    tp_r, fp_r, fn_r = _counts(raw, gt)
                    agg["tp_raw"] += tp_r; agg["fp_raw"] += fp_r; agg["fn_raw"] += fn_r
                    tp_c, fp_c, fn_c = _counts(ell, gt)
                    agg["tp_cc"] += tp_c; agg["fp_cc"] += fp_c; agg["fn_cc"] += fn_c
                    per_image_rows.append({
                        "fold": fold, "filename": names[i],
                        "iou_raw": _iou(tp_r, fp_r, fn_r),
                        "iou_cc_ellipse": _iou(tp_c, fp_c, fn_c),
                        "postproc_ms": dt * 1000.0})
        summary_rows.append({
            "fold": fold, "n_images": n_img, "config": cfg.name,
            "micro_iou_raw": _iou(agg["tp_raw"], agg["fp_raw"], agg["fn_raw"]),
            "micro_iou_cc_ellipse": _iou(agg["tp_cc"], agg["fp_cc"], agg["fn_cc"]),
            "postproc_ms": post_time / max(1, n_img) * 1000.0,
        })
        log(f"fold={fold} (val fold): micro IoU raw={summary_rows[-1]['micro_iou_raw']:.4f} | "
            f"cc_ellipse={summary_rows[-1]['micro_iou_cc_ellipse']:.4f} | "
            f"postproc {summary_rows[-1]['postproc_ms']:.2f} ms/frame @ {EVAL_SIZE}")
    if not summary_rows:
        raise RuntimeError(f"no seg checkpoints found in {models_dir} -- train first (run_seg_grid)")
    per_image = pd.DataFrame(per_image_rows)
    summary = pd.DataFrame(summary_rows)
    # runtime is measured on CPU only: the CC/ellipse postproc is CPU, so this keeps
    # latency_ms and postproc_ms comparable (fair model-time vs postproc-time)
    cpu = torch.device("cpu")
    cost = measure_cost(load_seg_model(find_fold_checkpoint(models_dir, "seg_", folds[0]), cpu, cfg=cfg),
                        cfg.seg_img_size, cpu)
    summary["params"] = cost["params"]
    summary["flops"] = cost["flops"]
    summary["latency_ms"] = cost["latency_ms"]
    summary["seg_img_size"] = cfg.seg_img_size
    summary["seg_arch"] = cfg.seg_arch
    summary["seg_backbone"] = cfg.seg_backbone
    per_image.to_csv(out_dir / "per_image_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    return summary


def group_metrics(y_true, probs, eps=1e-7):
    """Binary classification metrics over frame probabilities, as in
    informative_frames/evaluate_classification.py."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    pred = probs > 0.5
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int(((~pred) & (y_true == 1)).sum())
    tn = int(((~pred) & (y_true == 0)).sum())
    row = {
        "n_images": len(y_true), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acc": (tp + tn) / (tp + fp + fn + tn + eps),
        "f1": 2 * tp / (2 * tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
        "roc_auc": roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan,
    }
    p_curve, r_curve, _ = precision_recall_curve(y_true, probs)
    row["pr_auc"] = auc(r_curve, p_curve) if len(np.unique(y_true)) > 1 else np.nan
    return row


def evaluate_cls(cfg: PreprocConfig, models_dir, split_csv, crops_dir, out_dir,
                 folds=(0, 1, 2, 3, 4), batch_size=None, num_workers=4, device=None, log=print):
    """Evaluate every fold checkpoint of one cls config on the val crops.
    Returns the summary DataFrame (one row per fold + cost columns)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = cfg.cls_batch_size if batch_size is None else batch_size
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_image_rows, summary_rows = [], []
    for fold in folds:
        try:
            ckpt = find_fold_checkpoint(models_dir, "cls_", fold)
        except FileNotFoundError:
            log(f"WARNING: no cls checkpoint for fold {fold} in {models_dir} -- fold skipped")
            continue
        samples = build_cls_samples(fold, "val", crops_dir, split_csv)
        if not samples:
            log(f"WARNING: no val samples for fold {fold} in {crops_dir} -- fold skipped")
            continue
        model = load_cls_model(ckpt, device, cfg=cfg)
        model.eval()
        ds = ClsDataset(samples, cls_val_transforms(cfg.cls_img_size))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        probs = []
        with torch.no_grad():
            for imgs, _ in loader:
                imgs = imgs.to(device)
                probs.extend(torch.sigmoid(model(imgs)).view(-1).cpu().numpy().tolist())
        y_true = [lbl for _, lbl in samples]
        assert len(probs) == len(y_true)
        m = group_metrics(y_true, probs)
        m.update({"fold": fold, "config": cfg.name})
        summary_rows.append(m)
        for (path, y), p in zip(samples, probs):
            per_image_rows.append({"fold": fold, "filename": Path(path).name, "label": y,
                                   "prob": p, "pred": int(p > 0.5)})
        log(f"fold={fold} (val fold): pr_auc={m['pr_auc']:.4f} roc_auc={m['roc_auc']:.4f} "
            f"f1={m['f1']:.4f} acc={m['acc']:.4f}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not summary_rows:
        raise RuntimeError(f"no cls checkpoints found in {models_dir} -- train first (run_cls_grid)")
    summary = pd.DataFrame(summary_rows)
    cpu = torch.device("cpu")  # CPU-only runtime, see evaluate_seg
    cost = measure_cost(load_cls_model(find_fold_checkpoint(models_dir, "cls_", folds[0]), cpu, cfg=cfg),
                        cfg.cls_img_size, cpu)
    summary["params"] = cost["params"]
    summary["flops"] = cost["flops"]
    summary["latency_ms"] = cost["latency_ms"]
    summary["cls_img_size"] = cfg.cls_img_size
    summary["cls_backbone"] = cfg.cls_backbone
    pd.DataFrame(per_image_rows).to_csv(out_dir / "per_image_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    return summary
