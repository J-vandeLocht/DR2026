"""Crop the raw informative frames with a chosen seg config (helper for
run_cls_grid.py -- not a standalone entry point).

Takes the seg checkpoints saved by run_seg_grid under
<seg_models_root>/<seg_config>/seg_fold_<i>.pth (+ .json sidecars) and NEVER
(re-)trains the seg model. Every labeled frame of the informative-frame split
CSV is cropped by the model of its OWN val fold (anti-leakage: the frame is
"val" in exactly one fold and "train" in all others, so each frame is cropped
exactly once, and the cls training samples of fold i are crops made by the
models that never saw those frames). In a single-fold run (only seg_fold_0
available) every frame is cropped with that one model -- the cls model itself
still never sees its val frames, which is what the cls protocol controls.

Per frame the seg model predicts at seg_img_size on the square-padded frame;
the probability mask is mapped back to the native frame and two mask variants
are produced (exactly the two plotted in the trade-off figures):
  raw        -- thresholded at 0.5
  cc_ellipse -- largest connected component + ellipse fit on that CC (masks.py),
               the post-processing the extraction stage applies
Each variant gets a square crop around the mask's bounding box, written to
<out_dir>/<variant>/<label>/<filename> (ImageFolder layout, like
informative_frames/frames_cropped).

With swap=True (mode "special", the default) an additional lens-swapped crop set
per variant is written to <out_dir>/<variant>_swap/<label>/<filename>: the
frame's lens is warped into a same-cluster host frame (lens_swap.swap_lens, host
chosen by the fitted-ellipse size clusters) and the crop is taken around the
HOST's mask of that variant; the label stays the DONOR frame's label, so the
informative label remains true. Val is never swapped -- run_cls_grid always
evaluates on the plain <variant>/ crops.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from informative_frames.crop_frames import crop_and_pad, pad_to_square_info

from .configs import PreprocConfig
from .lens_clusters import cluster_annotations
from .lens_swap import swap_lens
from .masks import cc_ellipse_params, fit_ellipse_on_cc
from .models import find_fold_checkpoint, load_seg_model
from .transforms import IMAGENET_MEAN, IMAGENET_STD

VARIANTS = ("raw", "cc_ellipse")


def seg_input_tensor(frame_bgr, img_size):
    """Square-padded frame -> normalized CHW float tensor at img_size (the same
    Resize + ImageNet Normalize as the seg val/inference chain)."""
    sq, y_off, x_off, side = pad_to_square_info(frame_bgr)
    rgb = cv2.cvtColor(cv2.resize(sq, (img_size, img_size)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)), y_off, x_off, side


def _mask_variants(prob_full):
    """(masks, boxes, ellipse_params) at native frame resolution: the raw thresholded
    mask, the CC+ellipse mask, and the fitted ellipse params of the largest CC."""
    raw = (prob_full > 0.5).astype(np.uint8)
    ell = fit_ellipse_on_cc(raw)
    params = cc_ellipse_params(raw)
    out = {}
    for variant, m in (("raw", raw), ("cc_ellipse", ell)):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            out[variant] = None
        else:
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            out[variant] = (m, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1))
    return out, params


def crop_informative_frames(seg_cfg: PreprocConfig, seg_models_dir, split_csv, input_dir, out_dir,
                            swap=False, k=10, folds=(0, 1, 2, 3, 4), batch_size=16, device=None,
                            seed=42, log=print, allow_fallback=True):
    """Crop every labeled raw frame with its own val-fold seg model into
    <out_dir>/<variant>/<label>/<filename> (and <variant>_swap/... if swap).
    If allow_fallback is false, every home fold must have its own checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    input_dir = Path(input_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(split_csv)
    val_df = df[df["split"] == "val"]  # every frame is val in exactly its home fold
    frame_label = dict(zip(val_df["filename"], val_df["label"].astype(int)))
    frame_fold = dict(zip(val_df["filename"], val_df["fold"].astype(int)))

    on_disk = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    files = [p for p in on_disk if p.name in frame_label]
    if len(files) < len(frame_label):
        log(f"WARNING: {len(frame_label) - len(files)} labeled frames not found in {input_dir} -- skipped")
    log(f"cropping {len(files)} frames from {input_dir} into {out_dir} "
        f"(seg config {seg_cfg.name}: {seg_cfg.seg_arch}/{seg_cfg.seg_backbone} @ {seg_cfg.seg_img_size}, "
        f"variants={VARIANTS}, swap={swap})")

    models = {}
    for fold in folds:
        try:
            ckpt = find_fold_checkpoint(seg_models_dir, "seg_", fold)
            models[fold] = load_seg_model(ckpt, device)  # arch from the sidecar: unet or unetpp
        except FileNotFoundError:
            if not allow_fallback:
                raise
            log(f"WARNING: no seg checkpoint for fold {fold} in {seg_models_dir} -- frames of "
                f"that home fold will be cropped with the fold-{folds[0]} model instead")
    if not models:
        raise RuntimeError(f"no seg checkpoints for folds {folds} in {seg_models_dir} -- "
                           f"run run_seg_grid first")
    fallback = models[folds[0]] if folds[0] in models else models[sorted(models)[0]]
    if allow_fallback:
        log(f"loaded seg fold models for folds {sorted(models)} from {seg_models_dir} on {device} "
            f"(missing home folds fall back to fold {sorted(models)[0]})")
    else:
        log(f"loaded seg fold models for folds {sorted(models)} from {seg_models_dir} on {device} "
            "(fallback disabled)")

    labels = sorted({frame_label[p.name] for p in files})
    for variant in VARIANTS + (tuple(f"{v}_swap" for v in VARIANTS) if swap else ()):
        for label in labels:
            (out_dir / variant / str(label)).mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed)
    ell_rows = []   # per-frame fitted ellipse (for the swap clusters)
    total_written = total_skipped = 0
    for fold in sorted({frame_fold[p.name] for p in files}):
        group = [p for p in files if frame_fold[p.name] == fold]
        if not group:
            continue
        model = models.get(fold, fallback) if allow_fallback else models[fold]
        written = skipped = 0
        for start in tqdm(range(0, len(group), batch_size), desc=f"fold_{fold}", leave=False):
            batch = []
            for p in group[start:start + batch_size]:
                if all((out_dir / v / str(frame_label[p.name]) / p.name).exists() for v in VARIANTS):
                    skipped += 1
                    continue
                frame = cv2.imread(str(p))
                if frame is None:
                    skipped += 1
                    continue
                batch.append((p, frame))
            if not batch:
                continue
            tensors = [seg_input_tensor(f, seg_cfg.seg_img_size) for _, f in batch]
            x = torch.stack([t[0] for t in tensors]).to(device)
            with torch.no_grad():
                probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
            for (p, frame), prob, (_, y_off, x_off, side) in zip(batch, probs, tensors):
                h, w = frame.shape[:2]
                prob_full = cv2.resize(prob, (side, side))[y_off:y_off + h, x_off:x_off + w]
                variants, params = _mask_variants(prob_full)
                if params is not None:
                    (cx, cy), (d1, d2), _angle = params
                    rec = {"filename": p.name, "label": frame_label[p.name],
                           "center_x": cx + x_off, "center_y": cy + y_off,
                           "radius_x": d1 / 2, "radius_y": d2 / 2}
                    for variant in VARIANTS:
                        entry = variants[variant]
                        if entry is not None:
                            _, bcx, bcy, bsize = entry
                            rec[f"{variant}_cx"], rec[f"{variant}_cy"], rec[f"{variant}_size"] = \
                                bcx, bcy, bsize
                        else:
                            rec[f"{variant}_cx"] = rec[f"{variant}_cy"] = rec[f"{variant}_size"] = np.nan
                    ell_rows.append(rec)
                for variant in VARIANTS:
                    entry = variants[variant]
                    out_path = out_dir / variant / str(frame_label[p.name]) / p.name
                    if entry is None or out_path.exists():
                        continue
                    m, cx, cy, size = entry
                    masked = cv2.bitwise_and(frame, frame, mask=m)
                    cv2.imwrite(str(out_path), crop_and_pad(masked, cx, cy, size))
                    written += 1
        log(f"  fold_{fold}: wrote {written} crops per variant, skipped {skipped} (existing/unreadable/no-mask)")
        total_written += written
        total_skipped += skipped

    if swap and ell_rows:
        ell_df, _ = cluster_annotations(pd.DataFrame(ell_rows), k, seed=seed)
        by_cluster = {c: g.index.to_numpy() for c, g in ell_df.groupby("cluster")}
        img_by_name = {p.name: p for p in files}
        n_swap = 0
        for _, row_a in tqdm(ell_df.iterrows(), total=len(ell_df), desc="lens_swap", leave=False):
            host_idx = rng.choice(by_cluster[row_a["cluster"]])
            row_b = ell_df.iloc[host_idx]
            if row_b["filename"] not in img_by_name or row_a["filename"] not in img_by_name:
                continue
            frame_a = cv2.imread(str(img_by_name[row_a["filename"]]))
            frame_b = cv2.imread(str(img_by_name[row_b["filename"]]))
            if frame_a is None or frame_b is None:
                continue
            # swap_lens works in the square padded frame space (1920x1920); the stored
            # crop boxes are in native frame coords, so shift them by the host's pad offsets
            sq_a, _, _, _ = pad_to_square_info(cv2.cvtColor(frame_a, cv2.COLOR_BGR2RGB))
            sq_b, y_off_b, x_off_b, _ = pad_to_square_info(cv2.cvtColor(frame_b, cv2.COLOR_BGR2RGB))
            composite = swap_lens(sq_b, row_b, sq_a, row_a)
            composite = cv2.cvtColor(composite, cv2.COLOR_RGB2BGR)
            for variant in VARIANTS:
                # crop the composite around the HOST's bounding box of this variant
                # (stored during the seg pass), so raw and cc_ellipse stay distinct
                if np.isnan(row_b[f"{variant}_size"]):
                    continue
                out_path = out_dir / f"{variant}_swap" / str(int(row_a["label"])) / row_a["filename"]
                if out_path.exists():
                    continue
                cv2.imwrite(str(out_path), crop_and_pad(
                    composite, row_b[f"{variant}_cx"] + x_off_b, row_b[f"{variant}_cy"] + y_off_b,
                    int(row_b[f"{variant}_size"])))
                n_swap += 1
        log(f"  lens-swap: wrote {n_swap} swapped crops ({len(VARIANTS)} variants), "
            f"label stays the donor's")
    log(f"Done: {total_written} crops per variant in {out_dir} ({total_skipped} skipped)")
    return total_written, total_skipped
