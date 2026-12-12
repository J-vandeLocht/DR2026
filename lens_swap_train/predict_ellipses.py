"""Predict a lens ellipse for every raw informative frame with the seg models.

Anti-leakage protocol (same as informative_frames/crop_frames.py): each frame is
predicted by the seg model of ITS OWN fold from the info split CSV, so a seg val
frame is never processed by a seg model that was trained on it. Raw frame ->
pad_to_square -> resize to the seg model's img_size -> predict -> threshold 0.5
-> upscale mask to the square -> largest connected component -> cv2.fitEllipse.
Ellipses are written in SQUARE 1920x1920 coordinates (padding offsets NOT
subtracted), because SwapClsDataset pads the raw frames before swapping/cropping.

    # all 5 seg folds of the special unet_b0_128 run:
    python -u -m lens_swap_train.predict_ellipses \
        --model_dir lens_swap_train/results/seg/special/unet_b0_128
    # single checkpoint instead (less strict, only if you have just one fold):
    python -u -m lens_swap_train.predict_ellipses \
        --checkpoint lens_swap_train/results/seg/special/unet_b0_128/fold_0/seg_fold_0.pth

Output CSV (default results/lens_ellipses.csv): filename,center_x,center_y,radius_x,radius_y
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from cropping.segmentation_pipeline import get_transforms
from monai_preproc.eval_cc import largest_cc_mask

from .data import pad_to_square_info
from .train import RESULTS_DIR, build_model


class RawFrames(Dataset):
    def __init__(self, img_dir, split_csv, img_size):
        split = pd.read_csv(split_csv)[["filename", "fold"]].drop_duplicates("filename")
        files = sorted(p for p in Path(img_dir).iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        names = {p.name for p in files}
        self.df = split[split["filename"].isin(names)].reset_index(drop=True)
        missing = len(split) - len(self.df)
        if missing:
            print(f"WARNING: {missing} split rows without a frame in {img_dir} -- skipped")
        self.by_name = {p.name: p for p in files}
        self.tf = get_transforms(False, img_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(str(self.by_name[row["filename"]]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        sq, _, _, side = pad_to_square_info(img)
        return self.tf(image=sq)["image"], row["filename"], int(row["fold"]), side


def load_fold_models(model_dir, n_splits, arch, device):
    """One seg model per fold, from <model_dir>/fold_<f>/seg_fold_<f>.pth
    (same glob logic as crop_frames.load_fold_models)."""
    model_dir = Path(model_dir)
    models = []
    for fold in range(n_splits):
        paths = sorted(model_dir.glob(f"fold_{fold}/seg_fold_{fold}*.pth"))
        if not paths:
            raise FileNotFoundError(f"no seg checkpoint for fold {fold} in {model_dir}")
        model = build_model(arch, encoder_weights=None).to(device)
        model.load_state_dict(torch.load(paths[0], map_location=device))
        models.append(model.eval())
    return models


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=None,
                    help="run dir with fold_<f>/seg_fold_<f>.pth per fold, e.g. "
                         "lens_swap_train/results/seg/special/unet_b0_128 (preferred)")
    ap.add_argument("--checkpoint", default=None,
                    help="single seg checkpoint (used for ALL frames; only if you have one fold)")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--arch", choices=["unet", "unetpp"], default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--img_dir", default="data/informative_frames/frames_raw_extract")
    ap.add_argument("--split_csv",
                    default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--out", default=str(RESULTS_DIR / "lens_ellipses.csv"))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args(argv)

    src = args.model_dir or args.checkpoint
    if not src:
        raise SystemExit("pass --model_dir (per-fold, preferred) or --checkpoint (single fold)")
    if args.model_dir and not Path(args.model_dir).exists():
        raise SystemExit(f"model_dir not found: {args.model_dir}\nexpected layout: "
                         f"lens_swap_train/results/seg/<mode>/<config>/fold_<f>/seg_fold_<f>.pth")
    if args.checkpoint and not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}\nexpected layout: "
                         f"lens_swap_train/results/seg/<mode>/<config>/fold_<f>/seg_fold_<f>.pth")
    m = re.search(r"(unet|unetpp)_b0_(\d+)", str(src))
    arch = args.arch or m.group(1)
    img_size = args.img_size or int(m.group(2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model_dir:
        models = load_fold_models(args.model_dir, args.n_splits, arch, device)
    else:
        model = build_model(arch, encoder_weights=None).to(device).eval()
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        models = [model] * args.n_splits  # single fold: same model for every frame

    ds = RawFrames(args.img_dir, args.split_csv, img_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    rows = []
    with torch.no_grad():
        for imgs, names, folds, sides in loader:
            imgs = imgs.to(device)
            for i in range(len(imgs)):
                pred = (torch.sigmoid(models[int(folds[i])](imgs[i:i + 1])) > 0.5
                        ).cpu().numpy()[0, 0]
                s = int(sides[i])
                mask = cv2.resize(pred.astype(np.uint8), (s, s),
                                  interpolation=cv2.INTER_NEAREST)
                cc = largest_cc_mask(mask)
                if cc.sum() == 0:
                    continue
                contours, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not contours or len(max(contours, key=cv2.contourArea)) < 5:
                    continue
                (cx, cy), (d1, d2), angle = cv2.fitEllipse(max(contours, key=cv2.contourArea))
                rows.append({"filename": names[i], "center_x": cx, "center_y": cy,
                             "radius_x": d1 / 2, "radius_y": d2 / 2})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)}/{len(ds)} frames with an ellipse, "
          f"per-fold models={bool(args.model_dir)})")


if __name__ == "__main__":
    main()
