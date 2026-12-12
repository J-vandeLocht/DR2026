"""Dataset for the lens-swap training experiment.

100% mirrors cropping.segmentation_pipeline.FundusDataset (cv2 load, BGR->RGB,
ellipse mask from the CSV columns at original image size, albumentations
transform call, returns (image, mask[1,H,W]); missing or wrongly-shaped files
raise) -- the ONLY addition is the optional lens swap before the transform:

  swap=True ("special" mode): the lens of frame A is warped into another frame
  B of the SAME size cluster (monai_preproc.lens_clusters groups,
  monai_preproc.lens_swap.swap_lens), i.e. A's background is replaced by B's.
  B may be A itself (no-op). The GT mask becomes B's ellipse (the pasted lens is
  warped exactly onto it).
  swap=False ("normal" mode): exactly FundusDataset.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from monai_preproc.lens_clusters import cluster_annotations
from monai_preproc.lens_swap import FRAME_H, FRAME_W, ellipse_mask, swap_lens


def pad_to_square_info(image):
    """Same as cropping.sample_frames.pad_to_square / crop_frames.pad_to_square_info."""
    h, w = image.shape[:2]
    side = max(h, w)
    pad = np.zeros((side, side, 3), dtype=np.uint8)
    y_off, x_off = (side - h) // 2, (side - w) // 2
    pad[y_off:y_off + h, x_off:x_off + w] = image
    return pad, y_off, x_off, side


def crop_and_pad(frame, cx, cy, size):
    """Same as informative_frames.crop_frames.crop_and_pad: square crop of `size`
    around (cx, cy), black-padded at the borders."""
    h, w = frame.shape[:2]
    half = int(size // 2)
    x1, y1 = int(cx - half), int(cy - half)
    x2, y2 = x1 + size, y1 + size
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    sx1, sx2 = max(0, x1), min(w, x2)
    sy1, sy2 = max(0, y1), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = frame[sy1:sy2, sx1:sx2]
    return canvas


def load_rgb_checked(img_dir, filename):
    """Like FundusDataset's load, plus a hard check that the frame is the square
    1920x1920 the annotation CSV coordinates refer to (pad_to_square space)."""
    img_path = Path(img_dir) / filename
    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Could not find {img_path}")
    if image.shape[:2] != (FRAME_H, FRAME_W):
        raise ValueError(f"{img_path} has shape {image.shape[:2]}, expected "
                         f"({FRAME_H}, {FRAME_W}) -- fix the source frame")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class SwapFundusDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, swap=False, k=10, seed=0):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.swap = swap
        self.rng = np.random.RandomState(seed)
        if swap:
            self.df, self.centers = cluster_annotations(self.df, k, seed=seed)
            self.by_cluster = {c: g.index.to_numpy()
                               for c, g in self.df.groupby("cluster")}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_rgb_checked(self.img_dir, row["filename"])

        # Generate mask from CSV coordinates on the original image size (as FundusDataset)
        mask = np.zeros(image.shape[:2], dtype=np.float32)
        center = (int(row["center_x"]), int(row["center_y"]))
        axes = (int(row["radius_x"]), int(row["radius_y"]))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

        if self.swap:
            donor_idx = self.rng.choice(self.by_cluster[row["cluster"]])
            row_b = self.df.iloc[donor_idx]
            img_b = load_rgb_checked(self.img_dir, row_b["filename"])
            # A's lens into B's frame: B's background + A's lens warped to B's ellipse
            image = swap_lens(img_b, row_b, image, row)
            mask = ellipse_mask(row_b, image.shape[:2])

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].unsqueeze(0)  # [1, H, W]

        return image, mask


class SwapClsDataset(Dataset):
    """Informative-frame classifier dataset with optional lens-swap, mirroring
    informative_frames.classify_frames.FrameDataset (PIL image, int label).

    Samples come from the info split CSV (filename, label, fold, split); lens
    ellipses come from predict_ellipses.py (square 1920x1920 coordinates).
    Each sample is the square crop around the lens (crop_and_pad, as
    crop_frames.py produces).

    swap=True ("special"): frame A's lens is warped into a same-cluster frame B
    and the crop is taken around the pasted lens (B's ellipse). THE LABEL STAYS
    A'S -- the informative label belongs to the lens content, not the background,
    so swapping the background keeps the label true.
    """

    def __init__(self, df, img_dir, ellipses_csv, transform=None, swap=False, k=10, seed=0):
        ell = pd.read_csv(ellipses_csv)
        ell["r_mean"] = (ell["radius_x"] + ell["radius_y"]) / 2
        self.df = df.merge(ell, on="filename", how="inner").reset_index(drop=True)
        dropped = len(df) - len(self.df)
        if dropped:
            print(f"WARNING: {dropped}/{len(df)} cls rows without a predicted lens "
                  f"ellipse -- skipped")
        img_dir = Path(img_dir)
        keep = [i for i, fn in enumerate(self.df["filename"])
                if (img_dir / fn).exists()]
        missing = len(self.df) - len(keep)
        if missing:
            print(f"WARNING: {missing}/{len(self.df)} cls frames not found in {img_dir} "
                  f"-- skipped")
            self.df = self.df.iloc[keep].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.swap = swap
        self.rng = np.random.RandomState(seed)
        if swap:
            self.df, self.centers = cluster_annotations(self.df, k, seed=seed)
            self.by_cluster = {c: g.index.to_numpy()
                               for c, g in self.df.groupby("cluster")}

    def __len__(self):
        return len(self.df)

    def _load_square(self, filename):
        img = cv2.imread(str(self.img_dir / filename))
        if img is None:
            raise FileNotFoundError(f"Could not find {self.img_dir / filename}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, _, _, _ = pad_to_square_info(img)  # raw frames -> square 1920x1920
        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row["label"])  # donor frame's label -- stays true under the swap
        img_a = self._load_square(row["filename"])
        if self.swap:
            donor_idx = self.rng.choice(self.by_cluster[row["cluster"]])
            row_b = self.df.iloc[donor_idx]
            img_b = self._load_square(row_b["filename"])
            # A's lens into B's frame (background swap); crop around the pasted
            # lens = B's ellipse; label remains A's
            image = swap_lens(img_b, row_b, img_a, row)
            cx, cy, rx, ry = row_b["center_x"], row_b["center_y"], row_b["radius_x"], row_b["radius_y"]
        else:
            image = img_a
            cx, cy, rx, ry = row["center_x"], row["center_y"], row["radius_x"], row["radius_y"]
        size = int(max(2 * rx, 2 * ry))
        crop = crop_and_pad(image, cx, cy, size)
        x = Image.fromarray(crop)
        if self.transform:
            x = self.transform(x)
        return x, label
