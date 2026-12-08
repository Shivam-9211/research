
"""Official SAM 2.1 image predictor adapter."""

from pathlib import Path

import cv2
import numpy as np

from .geometry import Box


class Segmenter:
    def __init__(self, config: str, checkpoint: Path, device: str):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if not checkpoint.is_file():
            raise ValueError(f"SAM 2 checkpoint missing: {checkpoint}")
        model = build_sam2(config, str(checkpoint), device=device, apply_postprocessing=False)
        self.predictor = SAM2ImagePredictor(model)

    def set_frame(self, frame: np.ndarray) -> None:
        self.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def points(self, prompts: list[tuple[int, int, int]]) -> np.ndarray:
        points = np.array([(x, y) for x, y, _ in prompts], dtype=np.float32)
        labels = np.array([label for _, _, label in prompts], dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=points, point_labels=labels, multimask_output=True
        )
        return masks[int(np.argmax(scores))].astype(bool)

    def box(self, box: Box) -> np.ndarray:
        x1, y1, x2, y2 = box
        prompt = np.array([x1, y1, x2 - 1, y2 - 1], dtype=np.float32)
        masks, _, _ = self.predictor.predict(box=prompt, multimask_output=False)
        return masks[0].astype(bool)
