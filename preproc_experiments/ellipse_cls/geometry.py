"""Ellipse coding, differentiable masks, connected-component fitting, and cropping."""

import cv2
import numpy as np
import torch


def encode_ellipse_np(ellipse):
    ellipse = np.asarray(ellipse, dtype=np.float32)
    center = np.clip(ellipse[:2], 1e-4, 1 - 1e-4)
    radii = np.clip(ellipse[2:], 1e-4, 1.0)
    return np.concatenate([np.log(center / (1 - center)), np.log(radii)]).astype(np.float32)


def decode_ellipse(raw):
    center = torch.sigmoid(raw[..., :2])
    log_radii = torch.clamp(raw[..., 2:4], min=-5.0, max=0.0)
    return torch.cat([center, torch.exp(log_radii)], dim=-1)


def encode_ellipse(ellipse):
    center = ellipse[..., :2].clamp(1e-4, 1 - 1e-4)
    radii = ellipse[..., 2:4].clamp(1e-4, 1.0)
    return torch.cat([torch.log(center / (1 - center)), torch.log(radii)], dim=-1)


def ellipse_coordinates(size):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    return (xs + 0.5) / size, (ys + 0.5) / size


def render_ellipse(ellipse, size):
    cx, cy, rx, ry = [float(v) for v in ellipse]
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, (int(round(cx * size)), int(round(cy * size))),
                (max(1, int(round(rx * size))), max(1, int(round(ry * size)))),
                0, 0, 360, 1, -1, lineType=cv2.LINE_AA)
    return mask


def soft_ellipse_mask(ellipse, output_size, temperature=0.15):
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    height, width = output_size
    ys = (torch.arange(height, device=ellipse.device, dtype=ellipse.dtype) + 0.5) / height
    xs = (torch.arange(width, device=ellipse.device, dtype=ellipse.dtype) + 0.5) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cx = ellipse[:, 0].view(-1, 1, 1)
    cy = ellipse[:, 1].view(-1, 1, 1)
    rx = ellipse[:, 2].view(-1, 1, 1).clamp_min(1e-3)
    ry = ellipse[:, 3].view(-1, 1, 1).clamp_min(1e-3)
    radius = ((xx.unsqueeze(0) - cx) / rx).square() + ((yy.unsqueeze(0) - cy) / ry).square()
    return torch.sigmoid((1.0 - radius) / temperature).unsqueeze(1)


def ellipse_moments(probability):
    if probability.ndim == 3:
        probability = probability.unsqueeze(1)
    batch, _, height, width = probability.shape
    ys = (torch.arange(height, device=probability.device, dtype=probability.dtype) + 0.5) / height
    xs = (torch.arange(width, device=probability.device, dtype=probability.dtype) + 0.5) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.view(1, 1, height, width)
    yy = yy.view(1, 1, height, width)
    mass = probability.sum(dim=(1, 2, 3)).clamp_min(1e-6)
    cx = (probability * xx).sum(dim=(1, 2, 3)) / mass
    cy = (probability * yy).sum(dim=(1, 2, 3)) / mass
    dx = xx - cx.view(batch, 1, 1, 1)
    dy = yy - cy.view(batch, 1, 1, 1)
    variance_x = (probability * dx.square()).sum(dim=(1, 2, 3)) / mass
    variance_y = (probability * dy.square()).sum(dim=(1, 2, 3)) / mass
    center = torch.stack([cx, cy], dim=1).clamp(1e-4, 1 - 1e-4)
    radii = (2 * torch.sqrt(variance_x.clamp_min(1e-8))).clamp(1e-4, 1.0)
    radii_y = (2 * torch.sqrt(variance_y.clamp_min(1e-8))).clamp(1e-4, 1.0)
    return torch.cat([center, radii.unsqueeze(1), radii_y.unsqueeze(1)], dim=1)


def largest_cc_mask(mask):
    binary = (np.asarray(mask) > 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    if count <= 1:
        return np.zeros_like(binary)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)


def fit_ellipse_on_cc(mask):
    cc = largest_cc_mask(mask)
    contours, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return cc
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return cc
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(contour)
    fitted = np.zeros_like(cc)
    cv2.ellipse(fitted, (int(round(cx)), int(round(cy))),
                (max(1, int(round(d1 / 2))), max(1, int(round(d2 / 2)))),
                angle, 0, 360, 1, -1, lineType=cv2.LINE_AA)
    return fitted


def crop_and_pad(image, cx, cy, size):
    height, width = image.shape[:2]
    side = max(2, int(round(size)))
    half = side // 2
    x1, y1 = int(round(cx)) - half, int(round(cy)) - half
    x2, y2 = x1 + side, y1 + side
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    src_x1, src_x2 = max(0, x1), min(width, x2)
    src_y1, src_y2 = max(0, y1), min(height, y2)
    dst_x1, dst_y1 = src_x1 - x1, src_y1 - y1
    dst_x2 = dst_x1 + max(0, src_x2 - src_x1)
    dst_y2 = dst_y1 + max(0, src_y2 - src_y1)
    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]
    return canvas


def crop_from_mask(image, mask, out_size=128):
    binary = (np.asarray(mask) > 0.5).astype(np.uint8)
    ys, xs = np.nonzero(binary)
    if not len(xs):
        return cv2.resize(image, (out_size, out_size), interpolation=cv2.INTER_AREA)
    masked = cv2.bitwise_and(image, image, mask=binary)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    side = int(round(max(x2 - x1, y2 - y1) * 1.05))
    crop = crop_and_pad(masked, (x1 + x2) / 2, (y1 + y2) / 2, side)
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def iou_counts(predicted, target):
    predicted = np.asarray(predicted) > 0.5
    target = np.asarray(target) > 0.5
    intersection = int(np.logical_and(predicted, target).sum())
    union = int(np.logical_or(predicted, target).sum())
    return intersection, union
