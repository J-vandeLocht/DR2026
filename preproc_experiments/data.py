"""Data loading for the preproc experiments (seg + cls stages).

Seg stage: same data source as cropping/train_segmentation.py
(cropping/annotations_cropping_2025.csv + the q5_v3-derived split CSVs), so the
anti-leakage val-fold protocol is identical. Rows whose image file is missing on
disk are skipped with a warning, never an error. With mode="special" (the
default) the training samples are lens-swapped: the frame's lens is warped into a
same-cluster frame and the GT mask becomes the host ellipse (lens_swap.swap_lens);
val is never swapped.

Cls stage: the informative-frame split CSV
(informative_frames/split_info_5fold_paxos2025_from_q5v3.csv: filename, video_id,
label, fold, split) over the frames cropped by crops.py
(<crops_dir>/<label>/<filename>, ImageFolder layout like
informative_frames/frames_cropped). Missing files are skipped with a warning.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from cropping.train_segmentation import load_fold as load_seg_fold  # noqa: F401 (re-export)

from .lens_clusters import cluster_annotations
from .lens_swap import FRAME_H, FRAME_W, ellipse_mask, swap_lens


class SegDataset(Dataset):
    """Fundus cropping dataset: (image, mask[1,H,W]) tensors after the albu
    transform, like cropping.segmentation_pipeline.FundusDataset, plus two
    differences: missing files are skipped with a warning (never an error) and
    swap=True lens-swaps the training sample into a same-cluster host frame
    (GT becomes the host ellipse; the label of the lens content is unchanged)."""

    def __init__(self, df, img_dir, transform=None, swap=False, k=10, seed=0):
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.swap = swap
        df = df.reset_index(drop=True)
        keep, missing = [], []
        for i, row in df.iterrows():
            (keep if (self.img_dir / row["filename"]).exists() else missing).append(i)
        if missing:
            print(f"WARNING: {len(missing)}/{len(df)} annotated frames not found in "
                  f"{self.img_dir} -- skipped, e.g. {df.loc[missing, 'filename'].tolist()[:3]}")
        self.df = df.loc[keep].reset_index(drop=True)
        self.rng = np.random.RandomState(seed)
        if swap:
            self.df, _ = cluster_annotations(self.df, k, seed=seed)
            self.by_cluster = {c: g.index.to_numpy() for c, g in self.df.groupby("cluster")}

    def __len__(self):
        return len(self.df)

    def _load(self, filename):
        image = cv2.imread(str(self.img_dir / filename))
        if image is None:
            raise FileNotFoundError(f"unreadable image {self.img_dir / filename}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _mask(row, shape):
        mask = np.zeros(shape[:2], dtype=np.float32)
        cv2.ellipse(mask, (int(row["center_x"]), int(row["center_y"])),
                    (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, 1.0, -1)
        return mask

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load(row["filename"])
        mask = self._mask(row, image.shape)
        if self.swap:
            host = self.df.iloc[self.rng.choice(self.by_cluster[row["cluster"]])]
            host_img = self._load(host["filename"])
            # swap_lens works in the square padded frame space (annotation coords)
            image = cv2.resize(image, (FRAME_W, FRAME_H))
            host_img = cv2.resize(host_img, (FRAME_W, FRAME_H))
            image = swap_lens(host_img, host, image, row)
            mask = ellipse_mask(host, image.shape[:2])
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].unsqueeze(0)  # [1, H, W]
        return image, mask


def load_info_fold(split_csv, fold, split):
    """Rows of the informative-frame split CSV for one fold+split, like
    informative_frames.classify_frames.build_samples."""
    df = pd.read_csv(split_csv)
    return df[(df["fold"] == fold) & (df["split"] == split)].reset_index(drop=True)


def build_cls_samples(fold, split, crops_dir, split_csv):
    """(path, label) pairs for one fold+split over the cropped frames
    (<crops_dir>/<label>/<filename>); missing files are skipped with a warning."""
    df = load_info_fold(split_csv, fold, split)
    folder = Path(crops_dir)
    samples, n_missing = [], 0
    for row in df.itertuples():
        path = folder / str(int(row.label)) / row.filename
        if path.exists():
            samples.append((path, int(row.label)))
        else:
            n_missing += 1
    if n_missing:
        print(f"WARNING: {n_missing}/{len(df)} rows of fold={fold} {split} not found in "
              f"{folder} -- skipped (run the cls grid search's crop step first)")
    return samples


class ClsDataset(Dataset):
    """samples: list of (image_path, label); loads with PIL like
    informative_frames.classify_frames.FrameDataset."""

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
