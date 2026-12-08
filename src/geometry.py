
"""Pixel-space geometry using half-open bounding boxes."""

import numpy as np

Box = tuple[int, int, int, int]


def mask_box(mask: np.ndarray) -> Box | None:
    y, x = np.nonzero(mask)
    if not x.size:
        return None
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def crop(frame: np.ndarray, box: Box, mask: np.ndarray | None = None) -> np.ndarray:
    x1, y1, x2, y2 = box
    region = frame[y1:y2, x1:x2].copy()
    if mask is not None:
        region[~mask[y1:y2, x1:x2].astype(bool)] = 0
    return region


def overlay(frame: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    image = frame.copy()
    if mask is not None:
        image[mask] = 0.55 * frame[mask] + 0.45 * np.array([35, 225, 35])
    return image
