"""Dataset for the lens-swap training experiment.

Same data source as monai_preproc.data.MonaiFundusDataset (cropping annotation
CSV + q5_v3-derived split CSVs, frames in --img_dir), but with a size-cluster
column (monai_preproc.lens_clusters.cluster_annotations) and an optional
lens-swap augmentation at FULL resolution before the usual resize transforms:

  swap=True ("special" mode): the lens of frame A is warped into another frame
  B of the SAME size cluster (monai_preproc.lens_swap.swap_lens), i.e. the
  background of A is replaced by B's background. B may be A itself (then the
  image is unchanged). The new GT mask is B's ellipse (the pasted lens is
  warped exactly onto it).
  swap=False ("normal" mode): the untouched frame with its own GT ellipse.

Rows whose image file is missing on disk are dropped with a warning, never an
error (same protocol as MonaiFundusDataset).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from monai_preproc.data import make_fundus_mask
from monai_preproc.lens_clusters import cluster_annotations
from monai_preproc.lens_swap import FRAME_H, FRAME_W, ellipse_mask, swap_lens


def load_rgb(img_dir, filename):
    img = cv2.imread(str(Path(img_dir) / filename))
    if img is None:
        raise FileNotFoundError(f"unreadable image {img_dir}/{filename}")
    # CSV coordinates are in the square 1920x1920 space (pad_to_square); a stored
    # frame of any other size is a data error -- fail loudly, never resize
    if img.shape[:2] != (FRAME_H, FRAME_W):
        raise ValueError(f"{img_dir}/{filename} has shape {img.shape[:2]}, expected "
                         f"({FRAME_H}, {FRAME_W}) -- re-run cropping.sample_frames.pad_to_square "
                         f"or fix the source frame")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class SwapFundusDataset(Dataset):
    """Dict dataset over cropping annotations: {"image": HWC uint8 RGB,
    "mask": HW float32, "filename": str}, optionally with the lens swapped into
    a same-cluster frame. `transform` (e.g. seg_train_transforms(256)) is applied
    after the optional swap."""

    def __init__(self, df, img_dir, transform=None, swap=False, k=4, seed=0):
        df, self.centers = cluster_annotations(df, k, seed=seed)
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.swap = swap
        self.rng = np.random.RandomState(seed)
        keep, missing = [], []
        for i, row in self.df.iterrows():
            if (self.img_dir / row["filename"]).exists():
                keep.append(i)
            else:
                missing.append(row["filename"])
        if missing:
            print(f"WARNING: {len(missing)}/{len(self.df)} annotated frames not found in "
                  f"{self.img_dir} -- skipped, e.g. {missing[:3]}")
        self.df = self.df.loc[keep].reset_index(drop=True)
        self.by_cluster = {c: g.index.to_numpy()
                           for c, g in self.df.groupby("cluster")}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row_a = self.df.iloc[idx]
        img_a = load_rgb(self.img_dir, row_a["filename"])
        if self.swap:
            donor_idx = self.rng.choice(self.by_cluster[row_a["cluster"]])
            row_b = self.df.iloc[donor_idx]
            img_b = load_rgb(self.img_dir, row_b["filename"])
            # A's lens into B's frame: B's background + A's lens warped to B's ellipse
            image = swap_lens(img_b, row_b, img_a, row_a)
            mask = ellipse_mask(row_b, image.shape[:2])
            filename = f"{row_a['filename']}<-{row_b['filename']}"
        else:
            image = img_a
            mask = make_fundus_mask(row_a, image.shape)
            filename = row_a["filename"]
        item = {"image": image, "mask": mask, "filename": filename}
        if self.transform:
            item = self.transform(item)
        return item
