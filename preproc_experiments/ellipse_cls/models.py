"""EfficientNet five-output models and the two-stage baseline model builders."""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torchvision import models as tv_models
from torchvision.ops import roi_align

from .configs import BaselineConfig, DirectConfig
from .geometry import (decode_ellipse, ellipse_moments, encode_ellipse,
                       soft_ellipse_mask)

_EFFICIENTNET = {
    "efficientnet-b0": (tv_models.efficientnet_b0, tv_models.EfficientNet_B0_Weights),
    "efficientnet-b1": (tv_models.efficientnet_b1, tv_models.EfficientNet_B1_Weights),
    "efficientnet-b2": (tv_models.efficientnet_b2, tv_models.EfficientNet_B2_Weights),
}
_SPATIAL_HEADS = {"spatial", "spatial_attention", "spatial_roi"}
_MOMENT_HEADS = {"moments", "moments_attention", "moments_roi", "moments_roi_early"}
_ROI_HEADS = {"roi", "spatial_roi", "moments_roi", "moments_roi_early"}


def _with_download_retries(factory):
    for attempt in range(3):
        try:
            return factory()
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _backbone(name, pretrained):
    if name not in _EFFICIENTNET:
        raise ValueError(f"Unknown backbone {name!r}; choose from {sorted(_EFFICIENTNET)}")
    constructor, weights = _EFFICIENTNET[name]
    return _with_download_retries(
        lambda: constructor(weights=weights.DEFAULT if pretrained else None))


def _ellipse_prior(prior):
    if prior is None:
        return np.array([0.5, 0.5, 0.36, 0.36, 0.23], dtype=np.float32)
    return np.asarray(prior, dtype=np.float32)


def _encoded_bias(prior):
    values = _ellipse_prior(prior)
    center = np.clip(values[:2], 1e-4, 1 - 1e-4)
    ellipse = np.concatenate([np.log(center / (1 - center)), np.log(values[2:4])])
    label = np.clip(values[4], 1e-4, 1 - 1e-4)
    return np.concatenate([ellipse, [np.log(label / (1 - label))]]).astype(np.float32)


def _with_coordinates(features):
    batch, _, height, width = features.shape
    ys = torch.linspace(-1, 1, height, device=features.device, dtype=features.dtype)
    xs = torch.linspace(-1, 1, width, device=features.device, dtype=features.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy = yy.view(1, 1, height, width).expand(batch, 1, height, width)
    xx = xx.view(1, 1, height, width).expand(batch, 1, height, width)
    return torch.cat([features, xx, yy], dim=1)


class EllipseEfficientNet(nn.Module):
    """Shared EfficientNet features with four ellipse values and one class logit.

    Pooled, coordinate-aware spatial, attention, and ROI heads return five values.
    Moment heads additionally expose a training mask through ``forward_with_mask``;
    differentiable spatial moments convert that mask to the same four parameters.
    The normal ``forward`` method always returns only the five-value tensor.
    """

    def __init__(self, config: DirectConfig, prior=None):
        super().__init__()
        allowed = {"single", "global", "attention", "roi"} | _SPATIAL_HEADS | _MOMENT_HEADS
        if config.head not in allowed:
            raise ValueError(f"Unknown head {config.head!r}")
        self.config = config
        self.is_spatial = config.head in _SPATIAL_HEADS
        self.is_moments = config.head in _MOMENT_HEADS
        self.is_roi = config.head in _ROI_HEADS
        self.uses_spatial_features = self.is_spatial or self.is_moments
        self.backbone = _backbone(config.backbone, config.pretrained)
        channels = self.backbone.classifier[1].in_features
        self.dropout = self.backbone.classifier[0]
        self.backbone.classifier = nn.Identity()
        bias = torch.from_numpy(_encoded_bias(prior))
        if config.head == "single":
            self.single_head = nn.Linear(channels, 5)
            with torch.no_grad():
                self.single_head.bias.copy_(bias)
        else:
            if self.is_moments:
                spatial_channels, _ = self._spatial_shape()
                self.mask_head = nn.Sequential(
                    nn.Conv2d(spatial_channels, 64, kernel_size=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(64, 1, kernel_size=1),
                )
                with torch.no_grad():
                    self.mask_head[-1].weight.mul_(0.01)
                    self.mask_head[-1].bias.zero_()
                prior_raw = bias[:4].unsqueeze(0)
                prior_ellipse = decode_ellipse(prior_raw)
                prior_probability = soft_ellipse_mask(
                    prior_ellipse, (config.iou_size, config.iou_size), 0.05)
                prior_probability = prior_probability.clamp(1e-4, 1 - 1e-4)
                self.register_buffer("mask_prior", torch.log(prior_probability / (1 - prior_probability)))
            elif self.is_spatial:
                spatial_channels, spatial_size = self._spatial_shape()
                self.spatial_conv = nn.Sequential(
                    nn.Conv2d(spatial_channels + 2, 64, kernel_size=1),
                    nn.SiLU(inplace=True),
                )
                self.spatial_head = nn.Linear(64 * spatial_size, 4)
                with torch.no_grad():
                    self.spatial_head.bias.copy_(bias[:4])
            else:
                self.ellipse_head = nn.Linear(channels, 4)
                with torch.no_grad():
                    self.ellipse_head.bias.copy_(bias[:4])
            if self.is_roi:
                self.roi_head = nn.Sequential(
                    nn.Conv2d(channels, 64, kernel_size=1),
                    nn.BatchNorm2d(64),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(64, 64, kernel_size=3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1),
                )
                self.roi_classifier = nn.Linear(64, 1)
                with torch.no_grad():
                    self.roi_classifier.bias.copy_(bias[4:])
                if config.head == "moments_roi_early":
                    self.roi_adapter = nn.Sequential(
                        nn.Conv2d(spatial_channels, spatial_channels, kernel_size=1),
                        nn.BatchNorm2d(spatial_channels),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(spatial_channels, spatial_channels, kernel_size=1),
                    )
                    with torch.no_grad():
                        self.roi_adapter[-1].weight.zero_()
                        self.roi_adapter[-1].bias.zero_()
            else:
                self.cls_head = nn.Linear(channels, 1)
                with torch.no_grad():
                    self.cls_head.bias.copy_(bias[4:])

    def _spatial_shape(self):
        level = len(self.backbone.features) - 1 if self.config.spatial_level == -1 else self.config.spatial_level
        if not 0 <= level < len(self.backbone.features):
            raise ValueError(f"spatial_level must be -1 or in [0, {len(self.backbone.features) - 1}]")
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                features = torch.zeros(1, 3, self.config.img_size, self.config.img_size)
                shape = None
                for index, layer in enumerate(self.backbone.features):
                    features = layer(features)
                    if index == level:
                        shape = (features.shape[1], features.shape[2] * features.shape[3])
                        break
        finally:
            self.backbone.train(was_training)
        return shape

    def _roi_align(self, features, ellipse, output_size):
        batch, _, height, width = features.shape
        cx, cy, rx, ry = [ellipse[:, i] for i in range(4)]
        x1 = (cx - rx).clamp(0, 1) * (width - 1)
        y1 = (cy - ry).clamp(0, 1) * (height - 1)
        x2 = (cx + rx).clamp(0, 1) * (width - 1)
        y2 = (cy + ry).clamp(0, 1) * (height - 1)
        x2 = torch.maximum(x2, x1 + 1)
        y2 = torch.maximum(y2, y1 + 1)
        index = torch.arange(batch, device=features.device, dtype=features.dtype).view(-1, 1)
        boxes = torch.cat([index, x1.view(-1, 1), y1.view(-1, 1),
                           x2.view(-1, 1), y2.view(-1, 1)], dim=1)
        return roi_align(features, boxes, output_size=output_size, spatial_scale=1.0, aligned=True)

    def _classify_roi(self, features, ellipse):
        roi = self._roi_align(features, ellipse, (4, 4))
        return self.roi_classifier(self.roi_head(roi).flatten(1))

    def _classify_roi_early(self, features, ellipse):
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            ellipse = ellipse.float()
            features = features + self.roi_adapter(features)
            batch, _, height, width = features.shape
            cx, cy, rx, ry = [ellipse[:, i] for i in range(4)]
            half_side = torch.maximum(rx, ry).clamp_min(1e-3) * 1.05
            x1 = (cx - half_side) * (width - 1)
            y1 = (cy - half_side) * (height - 1)
            x2 = (cx + half_side) * (width - 1)
            y2 = (cy + half_side) * (height - 1)
            index = torch.arange(batch, device=features.device, dtype=features.dtype).view(-1, 1)
            boxes = torch.cat([index, x1.view(-1, 1), y1.view(-1, 1),
                               x2.view(-1, 1), y2.view(-1, 1)], dim=1)
            roi = roi_align(features, boxes, output_size=(16, 16), spatial_scale=1.0, aligned=True)
            coordinates = torch.linspace(-1, 1, 16, device=features.device, dtype=features.dtype)
            yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
            normalized_rx = (rx / half_side).view(-1, 1, 1)
            normalized_ry = (ry / half_side).view(-1, 1, 1)
            radius = ((xx.unsqueeze(0) / normalized_rx).square()
                      + (yy.unsqueeze(0) / normalized_ry).square())
            attention = torch.sigmoid((1.0 - radius) / 0.05).unsqueeze(1)
            roi = roi * attention
            level = self.config.spatial_level
            for layer in self.backbone.features[level + 1:]:
                roi = layer(roi)
            pooled = self.roi_head(roi).flatten(1)
            return self.roi_classifier(self.dropout(pooled))

    def forward(self, images):
        outputs, _ = self.forward_with_mask(images)
        return outputs

    def forward_geometry(self, images):
        if not self.uses_spatial_features or self.config.spatial_level < 0:
            return self.forward_with_mask(images)
        features = images
        level = self.config.spatial_level
        for index, layer in enumerate(self.backbone.features):
            features = layer(features)
            if index == level:
                break
        auxiliary_mask = None
        if self.is_moments:
            mask_logits = self.mask_head(features)
            mask_logits = F.interpolate(mask_logits, size=(self.config.iou_size, self.config.iou_size),
                                        mode="bilinear", align_corners=False)
            auxiliary_mask = torch.sigmoid(mask_logits + self.mask_prior)
            ellipse_raw = encode_ellipse(ellipse_moments(auxiliary_mask))
        else:
            spatial = self.spatial_conv(_with_coordinates(features))
            ellipse_raw = self.spatial_head(spatial.flatten(1))
        class_logit = ellipse_raw.sum(dim=1, keepdim=True) * 0.0
        return torch.cat([ellipse_raw, class_logit], dim=1), auxiliary_mask

    def _forward_early_roi(self, images):
        features = images
        level = self.config.spatial_level
        for index, layer in enumerate(self.backbone.features):
            features = layer(features)
            if index == level:
                break
        mask_logits = self.mask_head(features)
        mask_logits = F.interpolate(mask_logits, size=(self.config.iou_size, self.config.iou_size),
                                    mode="bilinear", align_corners=False)
        auxiliary_mask = torch.sigmoid(mask_logits + self.mask_prior)
        ellipse_raw = encode_ellipse(ellipse_moments(auxiliary_mask))
        ellipse = decode_ellipse(ellipse_raw)
        if self.config.detach_ellipse:
            ellipse = ellipse.detach()
        class_logit = self._classify_roi_early(features, ellipse)
        return torch.cat([ellipse_raw, class_logit], dim=1), auxiliary_mask

    def forward_with_mask(self, images):
        if self.config.head == "moments_roi_early":
            return self._forward_early_roi(images)
        features = images
        spatial_features = None
        level = len(self.backbone.features) - 1 if self.config.spatial_level == -1 else self.config.spatial_level
        for index, layer in enumerate(self.backbone.features):
            features = layer(features)
            if self.uses_spatial_features and index == level:
                spatial_features = features
        if self.uses_spatial_features and spatial_features is None:
            spatial_features = features
        pooled = self.backbone.avgpool(features).flatten(1)
        dropped = self.dropout(pooled)
        if self.config.head == "single":
            return self.single_head(dropped), None
        auxiliary_mask = None
        if self.is_moments:
            mask_logits = self.mask_head(spatial_features)
            mask_logits = F.interpolate(mask_logits, size=(self.config.iou_size, self.config.iou_size),
                                        mode="bilinear", align_corners=False)
            auxiliary_mask = torch.sigmoid(mask_logits + self.mask_prior)
            ellipse_raw = encode_ellipse(ellipse_moments(auxiliary_mask))
        elif self.is_spatial:
            spatial = self.spatial_conv(_with_coordinates(spatial_features))
            ellipse_raw = self.spatial_head(spatial.flatten(1))
        else:
            ellipse_raw = self.ellipse_head(dropped)
        if self.config.head in {"global", "spatial", "moments"}:
            class_logit = self.cls_head(dropped)
        elif self.is_roi:
            ellipse = decode_ellipse(ellipse_raw)
            if self.config.detach_ellipse:
                ellipse = ellipse.detach()
            class_logit = self._classify_roi(features, ellipse)
        else:
            if self.is_moments:
                attention = auxiliary_mask
                if self.config.detach_ellipse:
                    attention = attention.detach()
                attention = F.interpolate(attention, size=features.shape[-2:],
                                          mode="bilinear", align_corners=False)
            else:
                ellipse = decode_ellipse(ellipse_raw)
                if self.config.detach_ellipse:
                    ellipse = ellipse.detach()
                attention = soft_ellipse_mask(ellipse, features.shape[-2:], self.config.temperature)
            masked = (features * attention).sum(dim=(2, 3)) / attention.sum(dim=(2, 3)).clamp_min(1e-4)
            class_logit = self.cls_head(self.dropout(masked))
        return torch.cat([ellipse_raw, class_logit], dim=1), auxiliary_mask


def build_direct_model(config: DirectConfig, prior=None):
    return EllipseEfficientNet(config, prior=prior)


def build_image_classifier(config: BaselineConfig, prior=None):
    model = _backbone(config.cls_backbone, config.pretrained)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    if prior is not None:
        label = float(np.clip(_ellipse_prior(prior)[4], 1e-4, 1 - 1e-4))
        with torch.no_grad():
            model.classifier[1].bias.fill_(float(np.log(label / (1 - label))))
    return model


def build_seg_model(config: BaselineConfig):
    return _with_download_retries(lambda: smp.Unet(
        encoder_name=config.seg_backbone,
        encoder_weights="imagenet" if config.pretrained else None,
        in_channels=3,
        classes=1,
    ))


def load_direct_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    values = dict(checkpoint["config"])
    values["pretrained"] = False
    config = DirectConfig(**values)
    model = build_direct_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


def load_baseline_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    values = dict(checkpoint["config"])
    values["pretrained"] = False
    config = BaselineConfig(**values)
    seg_model = build_seg_model(config).to(device)
    cls_model = build_image_classifier(config).to(device)
    seg_model.load_state_dict(checkpoint["seg_state"])
    cls_model.load_state_dict(checkpoint["cls_state"])
    return {"seg_model": seg_model.eval(), "cls_model": cls_model.eval(),
            "config": config, "checkpoint": checkpoint}
