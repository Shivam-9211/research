
"""Sequential OpenCV decoding with explicit input and output checks."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int | None

    @property
    def duration(self) -> float | None:
        return self.frame_count / self.fps if self.frame_count is not None else None


@contextmanager
def open_video(path: Path) -> Iterator[tuple[VideoInfo, Iterator[np.ndarray]]]:
    if not path.is_file():
        raise ValueError(f"Video file does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        ok, first = capture.read()
        if not ok:
            raise ValueError(f"Could not decode the first video frame: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"Video has invalid FPS metadata: {path}")
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        height, width = first.shape[:2]
        info = VideoInfo(fps, width, height, int(count) if isfinite(count) and count > 0 else None)

        def frames() -> Iterator[np.ndarray]:
            frame, decoded = first, 0
            while frame is not None:
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Resolution changed at frame {decoded}")
                yield frame
                decoded += 1
                ok, frame = capture.read()
                if not ok:
                    break
            if info.frame_count is not None and decoded < info.frame_count:
                raise ValueError(
                    f"Decoded {decoded} of {info.frame_count} reported frames. "
                    "Check the file for corruption or inaccurate container metadata."
                )

        yield info, frames()
    finally:
        capture.release()


def save_image(path: Path, image: np.ndarray) -> None:
    # imencode plus pathlib also handles non-ASCII Windows paths.
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    path.write_bytes(encoded.tobytes())
