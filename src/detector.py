
"""Ultralytics YOLOv8 person-only detection."""

from collections.abc import Iterator
import math

import numpy as np

from .geometry import Box


class PersonDetector:
    def __init__(self, weights: str, device: str, confidence: float, image_size: int):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device
        self.confidence = confidence
        self.image_size = image_size
        self.class_ids = [index for index, name in self.model.names.items() if name == "person"]
        if not self.class_ids:
            raise ValueError("YOLO checkpoint has no person class")

    def __call__(self, frame: np.ndarray) -> Iterator[tuple[Box, float]]:
        height, width = frame.shape[:2]
        result = self.model.predict(
            frame, classes=self.class_ids, conf=self.confidence, imgsz=self.image_size,
            device=self.device, verbose=False
        )[0]
        if result.boxes is None:
            return
        for coords, confidence in zip(result.boxes.xyxy.cpu().tolist(),
                                      result.boxes.conf.cpu().tolist()):
            left, top, right, bottom = coords
            box = (max(0, math.floor(left)), max(0, math.floor(top)),
                   min(width, math.ceil(right)), min(height, math.ceil(bottom)))
            if box[0] < box[2] and box[1] < box[3]:
                yield box, confidence
