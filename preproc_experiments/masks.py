"""Mask post-processing shared by evaluation and cropping: largest connected
component (CC) of a binary mask -- exactly what informative_frames.crop_frames
does during extraction -- and an ellipse fitted on that CC's contour
(cv2.fitEllipse, a direct least-squares conic fit, no Hough transform, so it
stays sub-millisecond per frame).
"""

import cv2
import numpy as np

from informative_frames.crop_frames import get_largest_component_mask


def largest_cc_mask(pred_bool_np):
    """Largest connected component of a binary mask (H, W), mirroring extraction
    post-processing. Empty prediction -> empty mask."""
    clean, _ = get_largest_component_mask(pred_bool_np.astype(np.uint8))
    if clean is None:
        return np.zeros_like(pred_bool_np, dtype=np.uint8)
    return clean


def cc_ellipse_params(pred_bool_np):
    """(center, axes, angle) of the ellipse fitted on the largest CC's contour,
    or None when no ellipse can be fitted."""
    cc = largest_cc_mask(pred_bool_np)
    if cc.sum() == 0:
        return None
    contours, _ = cv2.findContours(cc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return None
    return cv2.fitEllipse(contour)


def fit_ellipse_on_cc(pred_bool_np):
    """Rendered filled ellipse fitted on the largest CC of a binary mask (same H, W).
    Falls back to the CC mask itself when no ellipse can be fitted."""
    params = cc_ellipse_params(pred_bool_np)
    if params is None:
        return largest_cc_mask(pred_bool_np)
    (cx, cy), (d1, d2), angle = params
    out = np.zeros_like(pred_bool_np, dtype=np.uint8)
    cv2.ellipse(out, (int(round(cx)), int(round(cy))),
                (max(1, int(round(d1 / 2))), max(1, int(round(d2 / 2)))),
                angle, 0, 360, 1, -1)
    return out
