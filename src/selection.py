
"""Shared point-driven initialization for all experiments."""

from pathlib import Path

import cv2
import numpy as np

from .geometry import crop, mask_box, overlay
from .video import save_image

Point = tuple[int, int, int]


def select(frame: np.ndarray, segmenter, points: list[Point] | None) -> np.ndarray:
    height, width = frame.shape[:2]
    segmenter.set_frame(frame)

    def predict(clicks):
        if not any(label == 1 for _, _, label in clicks):
            raise ValueError("Select at least one positive point")
        if any(not (0 <= x < width and 0 <= y < height) for x, y, _ in clicks):
            raise ValueError(f"Prompt lies outside the {width} x {height} frame")
        return segmenter.points(clicks)

    if points is not None:
        mask = predict(points)
        if not mask.any():
            raise ValueError("SAM 2 returned an empty initial mask")
        return mask

    window = "Select target: left +, right -, U undo, R reset, Enter confirm, Esc cancel"
    clicks: list[Point] = []
    dirty = True
    mask = None
    scale = min(1.0, 1280 / width, 720 / height)
    display_size = (max(1, round(width * scale)), max(1, round(height * scale)))

    def on_click(event, x, y, _flags, _userdata):
        nonlocal dirty
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            clicks.append((min(width - 1, x * width // display_size[0]),
                           min(height - 1, y * height // display_size[1]),
                           int(event == cv2.EVENT_LBUTTONDOWN)))
            dirty = True

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(window, cv2.resize(frame, display_size))
        cv2.setMouseCallback(window, on_click)
        while True:
            if dirty:
                mask = predict(clicks) if any(p[2] for p in clicks) else None
                preview = overlay(frame, mask)
                for x, y, label in clicks:
                    color = (0, 255, 0) if label else (0, 0, 255)
                    cv2.circle(preview, (x, y), 5, color, -1)
                cv2.imshow(window, cv2.resize(preview, display_size))
                dirty = False
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Target selection cancelled")
            if key in (10, 13) and not dirty and mask is not None and mask.any():
                return mask
            if key == ord("u") and clicks:
                clicks.pop()
                dirty = True
            if key == ord("r"):
                clicks.clear()
                dirty = True
    finally:
        cv2.destroyAllWindows()


def save_selection(directory: Path, frame: np.ndarray, mask: np.ndarray) -> None:
    box = mask_box(mask)
    if box is None:
        raise ValueError("Cannot save an empty target mask")
    save_image(directory / "first_frame.png", frame)
    save_image(directory / "first_mask.png", mask.astype(np.uint8) * 255)
    save_image(directory / "first_overlay.png", overlay(frame, mask))
    save_image(directory / "first_foreground.png", crop(frame, box, mask))
