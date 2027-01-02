"""Deterministic synthetic fundus images with ellipse and informativeness labels.

The binary label controls vessel sharpness inside the fundus only. Sharp distracting
vessels outside the fundus are independent of the label, so a full-frame classifier
cannot solve the task by measuring background sharpness alone.
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .configs import DataConfig
from .geometry import encode_ellipse_np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _noise(rng, size, cells):
    small = rng.normal(0, 1, (cells, cells)).astype(np.float32)
    return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)


def _draw_vessels(image, mask, rng, label, focus=None):
    size = image.shape[0]
    layer = np.zeros_like(image)
    if focus is None:
        count = int(rng.randint(9, 15)) if label else int(rng.randint(3, 7))
    else:
        count = int(np.clip(round(3 + 11 * focus + rng.uniform(-1, 1)), 2, 15))
    for index in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.25, 0.75) * size
        cx = size * rng.uniform(0.35, 0.65)
        cy = size * rng.uniform(0.35, 0.65)
        x2 = int(np.clip(cx + np.cos(angle) * length, 0, size - 1))
        y2 = int(np.clip(cy + np.sin(angle) * length, 0, size - 1))
        x1 = int(np.clip(cx - np.cos(angle) * length * 0.4, 0, size - 1))
        y1 = int(np.clip(cy - np.sin(angle) * length * 0.4, 0, size - 1))
        if focus is not None:
            contrast = 0.25 + 0.75 * focus
            color = tuple((np.array([185, 105, 55]) - contrast * np.array([130, 85, 40])).tolist())
            thickness = 1 if focus < 0.65 else int(rng.randint(1, 3))
        elif label:
            color = (55 + index * 2, 20 + index, 15 + index)
            thickness = int(rng.randint(1, 3))
        else:
            color = (135, 85, 55)
            thickness = 1
        cv2.line(layer, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        if index % 2 == 0:
            bx = int((x1 + x2) / 2)
            by = int((y1 + y2) / 2)
            cv2.line(layer, (bx, by), (int(np.clip(bx + length * 0.25, 0, size - 1)),
                                      int(np.clip(by - length * 0.2, 0, size - 1))),
                     color, thickness, lineType=cv2.LINE_AA)
    if focus is not None:
        sigma = 0.15 + 2.2 * (1 - focus)
        if sigma > 0.2:
            layer = cv2.GaussianBlur(layer, (0, 0), sigma)
    elif not label:
        layer = cv2.GaussianBlur(layer, (0, 0), 2.0)
    return image * (1 - mask[..., None]) + (image + layer) * mask[..., None]


def make_synthetic_sample(rng, label, size=128, difficulty="easy"):
    if difficulty not in {"easy", "medium", "hard"}:
        raise ValueError("difficulty must be 'easy', 'medium', or 'hard'")
    background_noise = _noise(rng, size, 12)
    image = np.stack([
        28 + 12 * background_noise,
        18 + 8 * background_noise,
        14 + 6 * background_noise,
    ], axis=-1).astype(np.float32)

    rx = rng.uniform(0.29, 0.43)
    ry = float(np.clip(rx * rng.uniform(0.86, 1.14), 0.27, 0.45))
    cx = rng.uniform(rx + 0.025, 1 - rx - 0.025)
    cy = rng.uniform(ry + 0.025, 1 - ry - 0.025)
    ellipse = np.array([cx, cy, rx, ry], dtype=np.float32)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, (int(round(cx * size)), int(round(cy * size))),
                (int(round(rx * size)), int(round(ry * size))), 0, 0, 360, 1, -1,
                lineType=cv2.LINE_AA)
    soft_mask = mask.astype(np.float32)
    focus = None
    if difficulty == "medium":
        focus = rng.beta(8, 3) if label else rng.beta(3, 8)
    elif difficulty == "hard":
        focus = rng.beta(6, 3) if label else rng.beta(3, 6)

    texture = _noise(rng, size, 20)
    fine = rng.normal(0, 1, (size, size)).astype(np.float32)
    fundus = np.stack([
        185 + 28 * texture + 5 * fine,
        105 + 20 * texture + 4 * fine,
        55 + 14 * texture + 3 * fine,
    ], axis=-1).astype(np.float32)
    if focus is not None:
        fundus = cv2.GaussianBlur(fundus, (0, 0), 0.2 + 2.4 * (1 - focus))
        fundus = 128 + (fundus - 128) * (0.55 + 0.45 * focus)
    elif not label:
        fundus = cv2.GaussianBlur(fundus, (0, 0), 2.2)
        fundus = 128 + (fundus - 128) * 0.72
    image = image * (1 - soft_mask[..., None]) + fundus * soft_mask[..., None]
    image = _draw_vessels(image, soft_mask, rng, int(label), focus=focus)

    disc_x = int(np.clip(cx * size + rng.uniform(-0.25, 0.25) * rx * size, 0, size - 1))
    disc_y = int(np.clip(cy * size + rng.uniform(-0.25, 0.25) * ry * size, 0, size - 1))
    disc = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(disc, (disc_x, disc_y), max(2, int(size * 0.055)), 1, -1, lineType=cv2.LINE_AA)
    disc = cv2.bitwise_and(disc, mask).astype(np.float32)
    if focus is not None:
        disc = cv2.GaussianBlur(disc, (0, 0), 0.15 + 2.0 * (1 - focus))
    elif not label:
        disc = cv2.GaussianBlur(disc, (0, 0), 2.0)
    disc_color = np.array([235, 190, 125], dtype=np.float32)
    image = image * (1 - disc[..., None]) + disc_color * disc[..., None]

    outside = (1 - soft_mask)[..., None]
    distractors = np.zeros_like(image)
    for _ in range(int(rng.randint(7, 12))):
        x1, y1 = rng.randint(0, size, 2)
        x2, y2 = rng.randint(0, size, 2)
        color = (170, 145, 115) if rng.rand() > 0.5 else (5, 5, 5)
        cv2.line(distractors, (int(x1), int(y1)), (int(x2), int(y2)), color,
                 int(rng.randint(1, 3)), lineType=cv2.LINE_AA)
    distractor_mask = (distractors.sum(axis=2) > 0).astype(np.float32) * outside[..., 0]
    image = image * (1 - distractor_mask[..., None]) + distractors * distractor_mask[..., None]

    border = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(border, (int(round(cx * size)), int(round(cy * size))),
                (int(round(rx * size)), int(round(ry * size))), 0, 0, 360, 1, 2,
                lineType=cv2.LINE_AA)
    border = border.astype(np.float32) * 0.35
    image *= 1 - border[..., None]
    image += rng.normal(0, 1.8, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8), ellipse, mask


def generate_split(n_samples, seed, img_size=128, positive_rate=0.23, difficulty="easy",
                   geometric_augmentation=False):
    rng = np.random.RandomState(seed)
    n_positive = int(round(n_samples * positive_rate))
    labels = np.array([1] * n_positive + [0] * (n_samples - n_positive), dtype=np.int64)
    rng.shuffle(labels)
    images, ellipses, masks = [], [], []
    for label in labels:
        image, ellipse, mask = make_synthetic_sample(rng, int(label), img_size, difficulty)
        images.append(image)
        ellipses.append(ellipse)
        masks.append(mask)
    return SyntheticDataset(np.stack(images), np.stack(ellipses), labels, np.stack(masks),
                            geometric=geometric_augmentation)


def generate_splits(config: DataConfig):
    kwargs = {"img_size": config.img_size, "positive_rate": config.positive_rate,
              "difficulty": config.difficulty,
              "geometric_augmentation": config.geometric_augmentation}
    return {
        "train": generate_split(config.train_samples, config.seed, **kwargs),
        "val": generate_split(config.val_samples, config.seed + 1, **kwargs),
        "test": generate_split(config.test_samples, config.seed + 2, **kwargs),
    }


def _augment(image, rng, training):
    if not training:
        return image
    if rng.rand() > 0.5:
        image = np.flip(image, axis=1)
    if rng.rand() > 0.5:
        image = np.flip(image, axis=0)
    gain = rng.uniform(0.85, 1.15)
    bias = rng.uniform(-8, 8)
    return np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)


def _image_tensor(image, input_size):
    if input_size and image.shape[:2] != (input_size, input_size):
        image = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    array = image.astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class ImageDataset(Dataset):
    def __init__(self, images, labels, training=False, seed=0, input_size=None):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.training = training
        self.input_size = input_size
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = _augment(self.images[index], self.rng, self.training)
        return _image_tensor(image, self.input_size), int(self.labels[index])


class SyntheticDataset(Dataset):
    def __init__(self, images, ellipses, labels, masks, training=False, seed=0, input_size=None,
                 geometric=False):
        self.images = images
        self.ellipses = np.asarray(ellipses, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.masks = masks
        self.training = training
        self.input_size = input_size
        self.geometric = geometric
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.labels)

    def view(self, training, seed=0, input_size=None, geometric=None):
        geometric = self.geometric if geometric is None else geometric
        return SyntheticDataset(self.images, self.ellipses, self.labels, self.masks,
                                training=training, seed=seed, input_size=input_size,
                                geometric=geometric)

    def __getitem__(self, index):
        image = self.images[index]
        ellipse = self.ellipses[index].copy()
        mask = self.masks[index]
        if self.training:
            if self.rng.rand() > 0.5:
                image = np.flip(image, axis=1)
                mask = np.flip(mask, axis=1)
                ellipse[0] = 1 - ellipse[0]
            if self.rng.rand() > 0.5:
                image = np.flip(image, axis=0)
                mask = np.flip(mask, axis=0)
                ellipse[1] = 1 - ellipse[1]
            if self.geometric and self.rng.rand() < 0.7:
                height, width = image.shape[:2]
                scale_x = self.rng.uniform(0.85, 1.15)
                scale_y = self.rng.uniform(0.85, 1.15)
                shift_x = self.rng.uniform(-0.05, 0.05) * width
                shift_y = self.rng.uniform(-0.05, 0.05) * height
                matrix = np.array([[scale_x, 0, shift_x], [0, scale_y, shift_y]], dtype=np.float32)
                image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (width, height),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                mask = cv2.warpAffine(np.ascontiguousarray(mask), matrix, (width, height),
                                      flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                ellipse = np.array([
                    scale_x * ellipse[0] + shift_x / width,
                    scale_y * ellipse[1] + shift_y / height,
                    scale_x * ellipse[2], scale_y * ellipse[3],
                ], dtype=np.float32)
            image = _augment(image, self.rng, training=False)
            gain = self.rng.uniform(0.85, 1.15)
            bias = self.rng.uniform(-8, 8)
            image = np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        x = _image_tensor(image, self.input_size)
        if self.input_size and mask.shape[:2] != (self.input_size, self.input_size):
            mask = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)
        target = encode_ellipse_np(ellipse)
        return x, torch.from_numpy(target), int(self.labels[index]), torch.from_numpy(mask.copy()).float()


class CropDataset(ImageDataset):
    pass
