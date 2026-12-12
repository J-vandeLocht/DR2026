"""Predict a lens ellipse for every raw informative frame with a trained seg model.

Mirrors informative_frames/crop_frames.py: raw frame -> pad_to_square -> resize to
the seg model's img_size -> predict -> threshold 0.5 -> upscale mask to the square
-> largest connected component -> cv2.fitEllipse. Ellipses are written in SQUARE
1920x1920 coordinates (padding offsets NOT subtracted), because SwapClsDataset
pads the raw frames before swapping/cropping.

Output CSV (default results/lens_ellipses.csv): filename,center_x,center_y,radius_x,radius_y

    python -u -m lens_swap_train.predict_ellipses \
        --checkpoint lens_swap_train/results/special/unet_b0_128/fold_0/seg_fold_0.pth \
        --img_dir data/informative_frames/frames_raw_extract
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
from monai_preproc.eval_cc import fit_ellipse_on_cc, largest_cc_mask

from .data import pad_to_square_info
from .train import RESULTS_DIR, build_model


class RawFrames(Dataset):
    def __init__(self, img_dir, img_size):
        self.files = sorted(p for p in Path(img_dir).iterdir()
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        self.tf = get_transforms(False, img_size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.files[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        sq, y_off, x_off, side = pad_to_square_info(img)
        return self.tf(image=sq)["image"], self.files[idx].name, side


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img_dir", default="data/informative_frames/frames_raw_extract")
    ap.add_argument("--out", default=str(RESULTS_DIR / "lens_ellipses.csv"))
    ap.add_argument("--arch", choices=["unet", "unetpp"], default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args(argv)

    p = Path(args.checkpoint)
    m = re.match(r"(unet|unetpp)_b0_(\d+)$", p.parent.parent.name)
    arch = args.arch or m.group(1)
    img_size = args.img_size or int(m.group(2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch).to(device).eval()
    model.load_state_dict(torch.load(p, map_location=device))

    ds = RawFrames(args.img_dir, img_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    rows = []
    with torch.no_grad():
        for imgs, names, side in loader:
            pred = (torch.sigmoid(model(imgs.to(device))) > 0.5).cpu().numpy()[:, 0]
            for i in range(len(imgs)):
                s = int(side[i])
                mask = cv2.resize(pred[i].astype(np.uint8), (s, s),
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
    print(f"wrote {out} ({len(rows)}/{len(ds)} frames with an ellipse)")


if __name__ == "__main__":
    main()
