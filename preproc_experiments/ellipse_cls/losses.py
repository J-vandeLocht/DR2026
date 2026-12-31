"""Joint ellipse-regression and binary-classification objectives."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import DirectConfig
from .geometry import decode_ellipse, soft_ellipse_mask


class EllipseClassificationLoss(nn.Module):
    """Combine parameter regression, fuzzy ellipse IoU, and BCE classification.

    Predicted and target ellipses use the same differentiable rasterizer. Fuzzy
    min/max intersection and union give exactly one IoU for identical parameters.
    Fixed mode uses ``ellipse_weight * ellipse_loss + cls_weight * cls_loss``.
    Uncertainty mode learns a log variance per task and optimizes
    ``precision * loss + 0.5 * log_variance`` for each task.
    """

    def __init__(self, config: DirectConfig):
        super().__init__()
        self.config = config
        if config.balancing not in {"fixed", "uncertainty"}:
            raise ValueError("balancing must be 'fixed' or 'uncertainty'")
        if config.balancing == "uncertainty":
            self.log_ellipse_variance = nn.Parameter(torch.zeros(()))
            self.log_cls_variance = nn.Parameter(torch.zeros(()))
        else:
            self.log_ellipse_variance = None
            self.log_cls_variance = None

    def forward(self, outputs, ellipse_targets, labels, masks,
                ellipse_enabled=True, cls_enabled=True, predicted_mask=None):
        if not ellipse_enabled and not cls_enabled:
            raise ValueError("At least one task must be enabled")
        zero = outputs.sum() * 0.0
        if ellipse_enabled:
            ellipse_raw = outputs[:, :4]
            parameter_loss = F.smooth_l1_loss(ellipse_raw, ellipse_targets, beta=0.1)
            ellipse = decode_ellipse(ellipse_raw)
            output_size = (self.config.iou_size, self.config.iou_size)
            if predicted_mask is None:
                predicted_mask = soft_ellipse_mask(ellipse, output_size, self.config.iou_temperature)
            elif predicted_mask.shape[-2:] != output_size:
                predicted_mask = F.interpolate(predicted_mask, size=output_size,
                                               mode="bilinear", align_corners=False)
            target_ellipse = decode_ellipse(ellipse_targets).detach()
            target_mask = soft_ellipse_mask(target_ellipse, output_size, self.config.iou_temperature)
            dims = (1, 2, 3)
            intersection = torch.minimum(predicted_mask, target_mask).sum(dim=dims)
            union = torch.maximum(predicted_mask, target_mask).sum(dim=dims)
            soft_iou = ((intersection + 1e-4) / (union + 1e-4)).mean()
            ellipse_loss = parameter_loss + self.config.iou_weight * (1 - soft_iou)
        else:
            parameter_loss = zero
            soft_iou = zero
            ellipse_loss = zero
        if cls_enabled:
            cls_loss = F.binary_cross_entropy_with_logits(outputs[:, 4], labels.float())
        else:
            cls_loss = zero

        if self.config.balancing == "uncertainty":
            log_ellipse = self.log_ellipse_variance.clamp(-4, 4)
            log_cls = self.log_cls_variance.clamp(-4, 4)
            ellipse_task_weight = torch.exp(-log_ellipse)
            cls_task_weight = torch.exp(-log_cls)
            total = zero
            if ellipse_enabled:
                total = total + ellipse_task_weight * ellipse_loss + 0.5 * log_ellipse
            if cls_enabled:
                total = total + cls_task_weight * cls_loss + 0.5 * log_cls
        else:
            ellipse_task_weight = torch.as_tensor(self.config.ellipse_weight, device=outputs.device)
            cls_task_weight = torch.as_tensor(self.config.cls_weight, device=outputs.device)
            total = ellipse_task_weight * ellipse_loss + cls_task_weight * cls_loss
        components = {
            "total": total.detach(),
            "ellipse": ellipse_loss.detach(),
            "parameter": parameter_loss.detach(),
            "soft_iou": soft_iou.detach(),
            "classification": cls_loss.detach(),
            "ellipse_task_weight": ellipse_task_weight.detach(),
            "cls_task_weight": cls_task_weight.detach(),
        }
        return total, components
