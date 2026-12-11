"""Crop the raw informative frames with the CHOSEN seg config (one file, one step).

This file takes the seg checkpoints of the first (seg) grid search as they are saved
under monai_preproc/results/monai_sweep_full5/models/<seg_config>/seg/seg_fold_<i>.pth (+ .json
sidecars) -- it NEVER (re-)trains the seg model. The seg config is chosen by name
(--seg_config, default unet_b1_768 = MONAI FlexibleUNet b1 @ 768; any unetpp_* entry
= smp.UnetPlusPlus works too, the sidecar decides the architecture).

Every labeled frame of the informative-frame split CSV
(informative_frames/split_info_5fold_paxos2025_from_q5v3.csv: filename, video_id,
label, fold, split) is cropped by the fold model of its OWN val fold -- the model that
never trained on it, exactly the anti-leakage rule of informative_frames/crop_frames.py.

Post-processing per frame (same as extraction, PLUS the ellipse fit): the frame is
padded to a square, the seg model predicts at seg_img_size, the probability mask is
mapped back through the padding offsets, thresholded at 0.5, then the LARGEST
CONNECTED COMPONENT is kept and an ELLIPSE is fitted on that CC's contour
(cv2.fitEllipse, as in eval_cc.fit_ellipse_on_cc -- the rendered ellipse is the mask,
falling back to the CC itself); a square crop around the mask's bounding box is
written to <out_dir>/<label>/<filename> (ImageFolder layout, like
informative_frames/frames_cropped). Existing crops are skipped, so re-runs are cheap.
The crops live in their own folder (default monai_preproc/results/monai_sweep_cls/crops/<seg_config>/),
separate from the seg sweep output; the cls grid search (monai_preproc/sweep_cls.py)
reads them from there.

    python -u -m monai_preproc.crop_inf --seg_config unet_b1_768
    # = python -u -m monai_preproc.crop_inf --seg_config unet_b1_768 \
    #     --seg_models_root monai_preproc/results/monai_sweep_full5/models \
    #     --out_dir monai_preproc/results/monai_sweep_cls/crops/unet_b1_768
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from informative_frames.crop_frames import crop_and_pad, pad_to_square_info

from .configs import GRIDS, load_grid
from .eval_cc import fit_ellipse_on_cc
from .models import find_fold_checkpoint, load_seg_model
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def seg_input_tensor(frame_bgr, img_size):
    """Square-padded frame -> normalized CHW float tensor at img_size (same
    Resize + ImageNet Normalize as the seg val/inference chain)."""
    sq, y_off, x_off, side = pad_to_square_info(frame_bgr)
    rgb = cv2.cvtColor(cv2.resize(sq, (img_size, img_size)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)), y_off, x_off, side


def crop_inf_frames(seg_cfg, seg_models_dir, split_csv, input_dir, out_dir,
                    folds=(0, 1, 2, 3, 4), batch_size=16, device=None, log=print):
    """Crop every val row of each requested fold with that fold's seg model into
    <out_dir>/<label>/<filename> (CC + ellipse-fit mask, square crop). Returns
    (n_written, n_skipped)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    input_dir = Path(input_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(split_csv)
    val_df = df[df["split"] == "val"]
    frame_label = dict(zip(val_df["filename"], val_df["label"].astype(int)))
    frame_fold = dict(zip(val_df["filename"], val_df["fold"].astype(int)))

    on_disk = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    files = [p for p in on_disk if p.name in frame_label]
    if len(files) < len(frame_label):
        log(f"WARNING: {len(frame_label) - len(files)} labeled frames not found in {input_dir} -- skipped")
    log(f"cropping {len(files)} frames from {input_dir} into {out_dir} "
        f"(seg config {seg_cfg.name}: {seg_cfg.seg_arch}/{seg_cfg.seg_backbone} @ {seg_cfg.seg_img_size})")

    models = {}
    for fold in folds:
        ckpt = find_fold_checkpoint(seg_models_dir, "seg_", fold)
        models[fold] = load_seg_model(ckpt, device)  # arch from the sidecar: flexunet or unetpp
    log(f"loaded seg fold models for folds {sorted(models)} from {seg_models_dir} on {device}")

    for label in sorted({frame_label[p.name] for p in files}):
        (out_dir / str(label)).mkdir(parents=True, exist_ok=True)

    total_written = total_skipped = 0
    for fold in folds:
        group = [p for p in files if frame_fold[p.name] == fold]
        if not group:
            continue
        model = models[fold]
        written = skipped = 0
        for start in tqdm(range(0, len(group), batch_size), desc=f"fold_{fold}", leave=False):
            batch = []
            for p in group[start:start + batch_size]:
                out_path = out_dir / str(frame_label[p.name]) / p.name
                if out_path.exists():
                    skipped += 1
                    continue
                frame = cv2.imread(str(p))
                if frame is None:
                    skipped += 1
                    continue
                batch.append((p, frame, out_path))
            if not batch:
                continue
            tensors = [seg_input_tensor(f, seg_cfg.seg_img_size) for _, f, _ in batch]
            x = torch.stack([t[0] for t in tensors]).to(device)
            with torch.no_grad():
                probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
            for (p, frame, out_path), prob, (_, y_off, x_off, side) in zip(batch, probs, tensors):
                h, w = frame.shape[:2]
                full = cv2.resize(prob, (side, side))[y_off:y_off + h, x_off:x_off + w]
                # CC + ellipse fit on the CC = the extraction post-processing used for cls crops
                mask = fit_ellipse_on_cc((full > 0.5).astype(np.uint8))
                ys, xs = np.nonzero(mask)
                if len(xs) == 0:
                    skipped += 1
                    continue
                x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                masked = cv2.bitwise_and(frame, frame, mask=mask.astype(np.uint8))
                cropped = crop_and_pad(masked, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1))
                cv2.imwrite(str(out_path), cropped)
                written += 1
        log(f"  fold_{fold}: wrote {written}, skipped {skipped} (existing/unreadable/no-mask)")
        total_written += written
        total_skipped += skipped
    log(f"Done: {total_written} cropped frames in {out_dir} ({total_skipped} skipped)")
    return total_written, total_skipped


DEFAULT_SEG_CONFIG = "unet_b1_768"
DEFAULT_SEG_MODELS_ROOT = "monai_preproc/results/monai_sweep_full5/models"
DEFAULT_OUT_DIR = "monai_preproc/results/monai_sweep_cls/crops"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seg_config", type=str, default=DEFAULT_SEG_CONFIG,
                        help="Seg config name (the best one of the first grid search), e.g. "
                             "unet_b1_768 or unetpp_b1_768. Hard-code your choice here if you like.")
    parser.add_argument("--seg_preset", choices=sorted(GRIDS), default="arch")
    parser.add_argument("--seg_grid", type=str, default=None, help="JSON overriding/extending the seg grid.")
    parser.add_argument("--seg_models_root", type=str, default=DEFAULT_SEG_MODELS_ROOT,
                        help="Root with the seg checkpoints of the first grid search; the seg "
                             "models of --seg_config are read from <root>/<seg_config>/seg/ "
                             "(never retrained).")
    parser.add_argument("--models_dir", type=str, default=None,
                        help="Explicit seg checkpoint dir (overrides --seg_models_root/<seg_config>/seg).")
    parser.add_argument("--split_csv", type=str,
                        default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--input_dir", type=str, default="data/informative_frames/frames_raw_extract",
                        help="Raw Paxos2025 frame folder.")
    parser.add_argument("--out_dir", type=str, default=None,
                        help=f"Output crops dir (default: {DEFAULT_OUT_DIR}/<seg_config>); frames "
                             "land in <out_dir>/<label>/<filename>.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args(argv)

    models_dir = args.models_dir or str(Path(args.seg_models_root) / args.seg_config / "seg")
    for fold in args.folds:
        if not list(Path(models_dir).glob(f"seg_fold_{fold}*.pth")):
            raise SystemExit(f"no seg checkpoint for fold {fold} in {models_dir} -- this step uses the "
                             f"checkpoints saved by the first grid search ({args.seg_models_root}); "
                             f"it never (re-)trains the seg model")
    out_dir = args.out_dir or str(Path(DEFAULT_OUT_DIR) / args.seg_config)
    seg_cfg = load_grid(args.seg_grid, preset=args.seg_preset)[args.seg_config]
    return crop_inf_frames(seg_cfg, models_dir, args.split_csv, args.input_dir, out_dir,
                           folds=args.folds, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
