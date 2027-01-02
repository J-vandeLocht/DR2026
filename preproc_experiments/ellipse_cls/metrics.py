"""Metrics shared by the direct model and the two-stage baseline."""

import numpy as np
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .geometry import iou_counts, render_ellipse


def classification_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = probabilities > 0.5
    result = {
        "n_images": len(labels),
        "acc": float(accuracy_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
    }
    if len(np.unique(labels)) > 1:
        result["roc_auc"] = float(roc_auc_score(labels, probabilities))
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        result["pr_auc"] = float(auc(recall, precision))
    else:
        result["roc_auc"] = float("nan")
        result["pr_auc"] = float("nan")
    return result


def mask_iou_metrics(predicted_masks, target_masks):
    macro_values = []
    total_intersection = 0
    total_union = 0
    for predicted, target in zip(predicted_masks, target_masks):
        intersection, union = iou_counts(predicted, target)
        total_intersection += intersection
        total_union += union
        macro_values.append(intersection / max(1, union))
    return {
        "macro_iou": float(np.mean(macro_values)) if macro_values else float("nan"),
        "micro_iou": total_intersection / max(1, total_union),
    }


def ellipse_metrics(predicted_ellipses, dataset, img_size):
    predicted_ellipses = np.asarray(predicted_ellipses, dtype=np.float32).copy()
    predicted_ellipses[:, :2] = np.clip(predicted_ellipses[:, :2], 0, 1)
    predicted_ellipses[:, 2:] = np.clip(predicted_ellipses[:, 2:], 1.0 / img_size, 1.0)
    predicted_masks = [render_ellipse(ellipse, img_size) for ellipse in predicted_ellipses]
    target_masks = [render_ellipse(ellipse, img_size) for ellipse in dataset.ellipses]
    result = mask_iou_metrics(predicted_masks, target_masks)
    error = np.abs(predicted_ellipses - dataset.ellipses)
    result["center_mae"] = float(error[:, :2].mean())
    result["radius_mae"] = float(error[:, 2:].mean())
    return result
