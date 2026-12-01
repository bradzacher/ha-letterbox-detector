"""Lid-region crop shared by training and the add-on runtime.

The package camera is mounted above the gate, looking down. The closed
lid is only a sliver at the bottom-right. An open lid, or a parcel in
the mouth, fills the right-hand side and hides the plants. Tree shadows
move across the pavers and the plants but leave that geometry alone, so
the classifier sees a fixed crop instead of the whole frame.

The crop is the right 52% of the frame, starting a little above the
plants (y=0.12) so the raised lid and a satchel are both inside it.
Do not flip it: the lid is always on the right.
"""

from __future__ import annotations

import numpy as np

# x0, y0, x1, y1 as fractions of the full frame.
ROI_X0 = 0.48
ROI_Y0 = 0.12
ROI_X1 = 1.00
ROI_Y1 = 1.00
INPUT_SIZE = 128
MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.array([0.25, 0.25, 0.25], dtype=np.float32)


def crop_lid_roi(bgr: np.ndarray, jitter: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """Return a BGR crop of the lid region, resized to INPUT_SIZE.

    ``jitter`` is (dx0, dy0, dx1, dy1) added to the fractional corners.
    Training uses it. Runtime passes None so the crop stays fixed.
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("empty frame")
    import cv2

    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = ROI_X0, ROI_Y0, ROI_X1, ROI_Y1
    if jitter is not None:
        dx0, dy0, dx1, dy1 = jitter
        x0 = min(0.80, max(0.20, x0 + dx0))
        y0 = min(0.50, max(0.00, y0 + dy0))
        x1 = min(1.00, max(x0 + 0.15, x1 + dx1))
        y1 = min(1.00, max(y0 + 0.20, y1 + dy1))
    xa, xb = int(w * x0), max(int(w * x0) + 2, int(w * x1))
    ya, yb = int(h * y0), max(int(h * y0) + 2, int(h * y1))
    xb = min(w, xb)
    yb = min(h, yb)
    crop = bgr[ya:yb, xa:xb]
    if crop.size == 0:
        crop = bgr
    return cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)


def to_nchw(roi_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 crop -> float32 NCHW batch of 1, matching the exported model."""
    rgb = roi_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (rgb - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None, ...]
