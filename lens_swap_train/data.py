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
from torch.utils.data import Dataset

from monai_preproc.lens_clusters import cluster_annotations
from monai_preproc.lens_swap import FRAME_H, FRAME_W, ellipse_mask, swap_lens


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
    def __init__(self, df, img_dir, transform=None, swap=False, k=4, seed=0):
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
