"""Lazy real-frame datasets, disjoint evaluation, and full-path CPU timing."""

import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, get_worker_info

from informative_frames.crop_frames import crop_and_pad, pad_to_square_info
from misc.utils import apply_clahe_cv2
from preproc_experiments.crops import seg_input_tensor
from preproc_experiments.masks import fit_ellipse_on_cc
from preproc_experiments.transforms import cls_val_transforms

from .geometry import decode_ellipse, encode_ellipse_np, iou_counts, render_ellipse
from .metrics import classification_metrics, ellipse_metrics
from .synthetic import _image_tensor


def _dataset_rng(dataset):
    worker = get_worker_info()
    worker_id = worker.id if worker is not None else -1
    if dataset._rng_worker != worker_id:
        worker_seed = worker.seed if worker is not None else 0
        dataset._rng = np.random.RandomState((dataset.seed + worker_seed) % (2 ** 32 - 1))
        dataset._rng_worker = worker_id
    return dataset._rng


def _copy_view(dataset, training, seed, input_size, geometric):
    viewed = copy.copy(dataset)
    viewed.training = training
    viewed.seed = seed
    viewed.input_size = input_size
    viewed.geometric = dataset.geometric if geometric is None else geometric
    viewed._rng = None
    viewed._rng_worker = None
    return viewed


class EllipseFrameDataset(Dataset):
    """Cropping annotations with normalized, target-aware ellipse augmentation."""

    def __init__(self, df, img_dir, input_size=None, training=False, seed=0, geometric=True):
        self.img_dir = Path(img_dir)
        self.input_size = input_size
        self.training = training
        self.seed = seed
        self.geometric = geometric
        self._rng = None
        self._rng_worker = None
        self.records = []
        missing = 0
        for row in df.reset_index(drop=True).itertuples():
            path = self.img_dir / row.filename
            if not path.exists():
                missing += 1
                continue
            try:
                with Image.open(path) as image:
                    width, height = image.size
            except (OSError, ValueError):
                missing += 1
                continue
            side = max(width, height)
            y_off, x_off = (side - height) // 2, (side - width) // 2
            ellipse = np.array([
                (float(row.center_x) + x_off) / side,
                (float(row.center_y) + y_off) / side,
                float(row.radius_x) / side,
                float(row.radius_y) / side,
            ], dtype=np.float32)
            self.records.append({"path": path, "filename": row.filename, "ellipse": ellipse})
        if missing:
            print(f"WARNING: {missing}/{len(df)} ellipse frames missing or unreadable in {self.img_dir}")

    def __len__(self):
        return len(self.records)

    @property
    def ellipses(self):
        if not self.records:
            return np.empty((0, 4), dtype=np.float32)
        return np.stack([record["ellipse"] for record in self.records])

    @property
    def labels(self):
        return np.zeros(len(self), dtype=np.int64)

    @property
    def filenames(self):
        return [record["filename"] for record in self.records]

    @property
    def paths(self):
        return [record["path"] for record in self.records]

    def view(self, training, seed=0, input_size=None, geometric=None):
        return _copy_view(self, training, seed, input_size, geometric)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.imread(str(record["path"]))
        if image is None:
            raise FileNotFoundError(f"unreadable image {record['path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image, _, _, side = pad_to_square_info(image)
        ellipse = record["ellipse"].copy()
        mask = render_ellipse(ellipse, side)
        if self.training:
            rng = _dataset_rng(self)
            if rng.rand() > 0.5:
                image = np.flip(image, axis=1)
                mask = np.flip(mask, axis=1)
                ellipse[0] = 1 - ellipse[0]
            if rng.rand() > 0.5:
                image = np.flip(image, axis=0)
                mask = np.flip(mask, axis=0)
                ellipse[1] = 1 - ellipse[1]
            if self.geometric and rng.rand() < 0.7:
                scale_x = rng.uniform(0.85, 1.15)
                scale_y = rng.uniform(0.85, 1.15)
                shift_x = rng.uniform(-0.05, 0.05) * side
                shift_y = rng.uniform(-0.05, 0.05) * side
                matrix = np.array([[scale_x, 0, shift_x], [0, scale_y, shift_y]], dtype=np.float32)
                image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (side, side),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                mask = cv2.warpAffine(np.ascontiguousarray(mask), matrix, (side, side),
                                      flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                ellipse = np.array([
                    scale_x * ellipse[0] + shift_x / side,
                    scale_y * ellipse[1] + shift_y / side,
                    scale_x * ellipse[2], scale_y * ellipse[3],
                ], dtype=np.float32)
            gain = rng.uniform(0.85, 1.15)
            bias = rng.uniform(-8, 8)
            image = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        tensor = _image_tensor(image, self.input_size)
        if self.input_size and mask.shape[:2] != (self.input_size, self.input_size):
            mask = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)
        target = encode_ellipse_np(ellipse)
        return tensor, torch.from_numpy(target), 0, torch.from_numpy(mask.copy()).float()


class ClassificationFrameDataset(Dataset):
    """Raw informative frames with square padding and no rotation augmentation."""

    def __init__(self, df, img_dir, input_size=None, training=False, seed=0,
                 geometric=False, clahe=True):
        self.img_dir = Path(img_dir)
        self.input_size = input_size
        self.training = training
        self.seed = seed
        self.geometric = geometric
        self.clahe = clahe
        self._rng = None
        self._rng_worker = None
        self.records = []
        missing = 0
        for row in df.reset_index(drop=True).itertuples():
            path = self.img_dir / row.filename
            if path.exists():
                self.records.append({"path": path, "filename": row.filename, "label": int(row.label)})
            else:
                missing += 1
        if missing:
            print(f"WARNING: {missing}/{len(df)} classification frames missing in {self.img_dir}")

    def __len__(self):
        return len(self.records)

    @property
    def labels(self):
        return np.asarray([record["label"] for record in self.records], dtype=np.int64)

    @property
    def ellipses(self):
        return np.tile(np.array([0.5, 0.5, 0.36, 0.36], dtype=np.float32), (len(self), 1))

    @property
    def filenames(self):
        return [record["filename"] for record in self.records]

    @property
    def paths(self):
        return [record["path"] for record in self.records]

    def view(self, training, seed=0, input_size=None, geometric=None):
        return _copy_view(self, training, seed, input_size, geometric)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.imread(str(record["path"]))
        if image is None:
            raise FileNotFoundError(f"unreadable image {record['path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image, _, _, _ = pad_to_square_info(image)
        if self.input_size:
            image = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        if self.clahe:
            image = np.asarray(apply_clahe_cv2(Image.fromarray(image)))
        if self.training:
            rng = _dataset_rng(self)
            if rng.rand() > 0.5:
                image = np.flip(image, axis=1)
            if rng.rand() > 0.5:
                image = np.flip(image, axis=0)
            if self.geometric and rng.rand() < 0.7:
                height, width = image.shape[:2]
                scale_x = rng.uniform(0.85, 1.15)
                scale_y = rng.uniform(0.85, 1.15)
                shift_x = rng.uniform(-0.05, 0.05) * width
                shift_y = rng.uniform(-0.05, 0.05) * height
                matrix = np.array([[scale_x, 0, shift_x], [0, scale_y, shift_y]], dtype=np.float32)
                image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (width, height),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            gain = rng.uniform(0.85, 1.15)
            bias = rng.uniform(-8, 8)
            image = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        tensor = _image_tensor(image, None)
        target = encode_ellipse_np(np.array([0.5, 0.5, 0.36, 0.36], dtype=np.float32))
        return tensor, torch.from_numpy(target), record["label"], torch.tensor(0.0)


def make_real_loader(dataset, batch_size, training=False, seed=42, weighted=False,
                     num_workers=0, pin_memory=False, persistent_workers=False):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if training and weighted:
        counts = np.bincount(dataset.labels, minlength=2).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError("Weighted classification training requires both classes")
        weights = 1.0 / counts[dataset.labels]
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(),
                                        num_samples=len(dataset), generator=generator)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training and sampler is None,
                      sampler=sampler, num_workers=num_workers, generator=generator,
                      pin_memory=pin_memory,
                      persistent_workers=persistent_workers and num_workers > 0)


def real_task_prior(ellipse_dataset, cls_dataset):
    if not len(ellipse_dataset) or not len(cls_dataset):
        raise ValueError("Both real task datasets must be non-empty")
    return np.concatenate([ellipse_dataset.ellipses.mean(axis=0),
                           [cls_dataset.labels.mean()]]).astype(np.float32)


def load_timing_frames(dataset, max_frames):
    frames = []
    for path in dataset.paths[:max_frames]:
        frame = cv2.imread(str(path))
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise ValueError("No readable frames available for CPU timing")
    return frames


def _predict_real(model, dataset, config, device, batch_size, num_workers, amp=False):
    eval_dataset = dataset.view(training=False, input_size=config.img_size, geometric=False)
    loader = make_real_loader(eval_dataset, batch_size, training=False,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
    outputs = []
    with torch.no_grad():
        for images, _, _, _ in loader:
            images = images.to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                batch_outputs = model(images)
            outputs.append(batch_outputs.float().cpu())
    outputs = torch.cat(outputs)
    if not torch.isfinite(outputs).all():
        raise RuntimeError(
            f"Non-finite direct-model outputs for {type(dataset).__name__} on {device.type}")
    return outputs, eval_dataset


def evaluate_real_direct(model, ellipse_dataset, cls_dataset, config, device,
                         batch_size=64, num_workers=0, amp=False, details=False,
                         tasks=("ellipse", "cls")):
    """Evaluate ellipse and classification metrics on their separate real fold datasets."""
    model.eval()
    metrics = {}
    output_details = {}
    if "ellipse" in tasks:
        ellipse_output, ellipse_eval = _predict_real(
            model, ellipse_dataset, config, device, batch_size, num_workers, amp)
        ellipses = decode_ellipse(ellipse_output[:, :4]).numpy()
        eval_size = config.eval_size or config.img_size
        metrics.update(ellipse_metrics(ellipses, ellipse_eval, eval_size))
        metrics["ellipse_n_images"] = len(ellipse_eval)
        if details:
            ellipse_ious = []
            for predicted, target in zip(ellipses, ellipse_eval.ellipses):
                predicted_mask = render_ellipse(predicted, eval_size)
                target_mask = render_ellipse(target, eval_size)
                intersection, union = iou_counts(predicted_mask, target_mask)
                ellipse_ious.append(intersection / max(1, union))
            output_details["ellipse"] = {
                "filenames": ellipse_eval.filenames, "ellipses": ellipses,
                "ious": np.asarray(ellipse_ious),
            }
    if "cls" in tasks:
        cls_output, cls_eval = _predict_real(
            model, cls_dataset, config, device, batch_size, num_workers, amp)
        probabilities = torch.sigmoid(cls_output[:, 4]).numpy()
        metrics.update(classification_metrics(cls_eval.labels, probabilities))
        metrics["cls_n_images"] = len(cls_eval)
        if details:
            output_details["cls"] = {
                "filenames": cls_eval.filenames, "labels": cls_eval.labels,
                "probabilities": probabilities,
            }
    if not details:
        return metrics
    return metrics, output_details


def _check_cpu(model):
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    if device.type != "cpu":
        raise ValueError("CPU timing requires models mounted on CPU")


def _time_raw_frames(frames, warmup, iters, predict):
    for index in range(warmup):
        predict(frames[index % len(frames)])
    start = time.perf_counter()
    for index in range(iters):
        predict(frames[index % len(frames)])
    return (time.perf_counter() - start) / iters * 1000.0


def measure_direct_cpu(model, config, frames, warmup=3, iters=20, clahe=True):
    """Time raw-frame padding, preprocessing, five-output inference, and decoding on CPU."""
    _check_cpu(model)
    model.eval()

    def predict(frame):
        square, _, _, _ = pad_to_square_info(frame)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (config.img_size, config.img_size), interpolation=cv2.INTER_AREA)
        if clahe:
            rgb = np.asarray(apply_clahe_cv2(Image.fromarray(rgb)))
        tensor = _image_tensor(rgb, None).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            decode_ellipse(output[:, :4])
            torch.sigmoid(output[:, 4])

    latency = _time_raw_frames(frames, warmup, iters, predict)
    return {"latency_ms": latency, "params": sum(p.numel() for p in model.parameters()),
            "img_size": config.img_size, "timing_frames": len(frames),
            "timing_iterations": iters, "timing_warmup": warmup, "device": "cpu",
            "clahe": bool(clahe)}


def measure_baseline_cpu(seg_model, cls_model, config, frames, warmup=3, iters=20):
    """Time the complete raw-frame UNet, ellipse-fit, crop, and classifier path on CPU."""
    _check_cpu(seg_model)
    _check_cpu(cls_model)
    seg_model.eval()
    cls_model.eval()
    seg_size = getattr(config, "seg_img_size", getattr(config, "img_size", None))
    cls_size = getattr(config, "cls_img_size", seg_size)
    if seg_size is None or cls_size is None:
        raise ValueError("Baseline config must define seg_img_size/cls_img_size or img_size")
    cls_transform = cls_val_transforms(cls_size)

    def predict(frame):
        height, width = frame.shape[:2]
        tensor, y_off, x_off, side = seg_input_tensor(frame, seg_size)
        with torch.no_grad():
            probability = torch.sigmoid(seg_model(tensor.unsqueeze(0)))[0, 0].numpy()
        probability = cv2.resize(probability, (side, side))[y_off:y_off + height, x_off:x_off + width]
        fitted = fit_ellipse_on_cc((probability > 0.5).astype(np.uint8))
        ys, xs = np.nonzero(fitted)
        if len(xs):
            masked = cv2.bitwise_and(frame, frame, mask=fitted)
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            crop_size = max(x2 - x1, y2 - y1)
            crop = crop_and_pad(masked, (x1 + x2) / 2, (y1 + y2) / 2, crop_size)
        else:
            crop = cv2.resize(frame, (seg_size, seg_size))
        crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        cls_tensor = cls_transform(crop).unsqueeze(0)
        with torch.no_grad():
            cls_model(cls_tensor)

    latency = _time_raw_frames(frames, warmup, iters, predict)
    params = sum(p.numel() for p in seg_model.parameters()) + sum(p.numel() for p in cls_model.parameters())
    return {"latency_ms": latency, "params": params, "img_size": seg_size,
            "cls_img_size": cls_size, "timing_frames": len(frames),
            "timing_iterations": iters, "timing_warmup": warmup, "device": "cpu",
            "clahe": True}
