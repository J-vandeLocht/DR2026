"""Lens-swap augmentation: warp one frame's lens onto another frame.

Lenses are nearly circular and fall into size clusters (lens_clusters), so
training can be augmented by pasting frame B's lens region into frame A,
warped to A's ellipse. `swap_lens()` does the swap: an axis-aligned affine maps
B's ellipse exactly onto A's ellipse (scale rx_A/rx_B, ry_A/ry_B + translation
of the centers), warps B's image and its ellipse mask with cv2.warpAffine and
composites with a feathered mask. The new GT annotation is A's ellipse (the
pasted lens is warped to fit it).

Because annotations often have the ellipse extending beyond the frame, warped
pixels whose source lies outside the donor frame (black after the warp) are
first filled with the mean color of the donor's in-frame lens pixels.

Frames on disk are SQUARE 1920x1920 PNGs: the raw 1080x1920 (WxH) video frames are
padded with pure black by cropping.sample_frames.pad_to_square, i.e. side=1920,
x_off=(1920-1080)//2=420, y_off=0 -- the real frame occupies the central
1080-wide column strip, the rest is padding. The annotation CSV coordinates are
already in this square space. PNG is lossless, so the padding is exactly 0.
"""

import cv2
import numpy as np

RAW_W, RAW_H = 1080, 1920          # raw video frame, width x height
FRAME_H = FRAME_W = 1920           # square padded frame on disk
X_OFF = (FRAME_W - RAW_W) // 2     # 420, as in pad_to_square
Y_OFF = (FRAME_H - RAW_H) // 2     # 0


def ellipse_mask(row, shape=(FRAME_H, FRAME_W)):
    mask = np.zeros(shape, dtype=np.float32)
    cv2.ellipse(mask, (int(row["center_x"]), int(row["center_y"])),
                (int(row["radius_x"]), int(row["radius_y"])), 0, 0, 360, 1.0, -1)
    return mask


def swap_lens(img_a, row_a, img_b, row_b):
    """Paste B's lens region into A, warped to A's ellipse. Returns the composite
    image (uint8 RGB). The matching new GT mask is ellipse_mask(row_a).

    Annotations often have the ellipse extending beyond the square frame, so
    parts of the source lens do not exist and the warp would fill them black.
    Since the frames are lossless PNGs, background is exactly 0, so we detect
    those black outlier pixels (threshold 0) inside the warped lens -- including
    the feathered rim, i.e. exactly the places where the warp needs information
    from outside the image -- and replace them with the mean color of B's
    actual non-black lens pixels. Afterwards the padding outside the raw
    1080x1920 frame strip is set back to black."""
    sx = row_a["radius_x"] / row_b["radius_x"]
    sy = row_a["radius_y"] / row_b["radius_y"]
    m = np.array([[sx, 0, row_a["center_x"] - sx * row_b["center_x"]],
                  [0, sy, row_a["center_y"] - sy * row_b["center_y"]]], dtype=np.float64)
    warped_b = cv2.warpAffine(img_b, m, (FRAME_W, FRAME_H))
    warped_mask = cv2.warpAffine(ellipse_mask(row_b), m, (FRAME_W, FRAME_H))
    warped_mask = cv2.GaussianBlur(warped_mask, (0, 0), 3)  # feathered edge
    lens_px = img_b[ellipse_mask(row_b) > 0]
    lens_px = lens_px[lens_px.max(axis=1) > 0]  # non-black lens pixels only
    mean_color = lens_px.mean(axis=0) if len(lens_px) else img_b.reshape(-1, 3).mean(axis=0)
    outlier = (warped_mask > 0) & (warped_b.max(axis=2) == 0)  # black, threshold 0
    warped_b[outlier] = mean_color
    out = img_a.astype(np.float32) * (1 - warped_mask[..., None]) \
        + warped_b.astype(np.float32) * warped_mask[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[:, :X_OFF] = 0             # padding outside the raw 1080x1920 strip
    out[:, X_OFF + RAW_W:] = 0     # is black again in the square frame
    return out
