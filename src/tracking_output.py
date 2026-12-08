
"""Annotated MP4, per-frame CSV and descriptive plots."""

import csv
from contextlib import ExitStack

import cv2

from .geometry import overlay
from .video import save_image


class FrameOutput:
    def __init__(self, directory, info, save_masks):
        self.directory = directory
        self.info = info
        self.save_masks = save_masks
        self.resources = ExitStack()

    def __enter__(self):
        video = cv2.VideoWriter(
            str(self.directory / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            self.info.fps, (self.info.width, self.info.height)
        )
        with ExitStack() as opening:
            opening.callback(video.release)
            if not video.isOpened():
                raise ValueError("Could not initialize MP4 output writer")
            stream = opening.enter_context(
                (self.directory / "tracking.csv").open("w", newline="", encoding="utf-8")
            )
            self.csv = csv.writer(stream)
            self.csv.writerow([
                "frame_index", "timestamp", "track_id", "detection_confidence",
                "similarity_score", "second_best_similarity", "tracking_state",
                "x1", "y1", "x2", "y2", "mask_area", "processing_time", "processing_fps"
            ])
            self.video = video
            if self.save_masks:
                (self.directory / "masks").mkdir()
            self.resources = opening.pop_all()
        return self

    def __exit__(self, *args):
        return self.resources.__exit__(*args)

    def write(self, index, frame, *, state, box=None, mask=None, confidence=None,
              best=None, second=None, elapsed=None):
        coordinates = box if box is not None else (None,) * 4
        fps = 1 / elapsed if elapsed else None
        self.csv.writerow([
            index, index / self.info.fps, 1, confidence, best, second, state,
            *coordinates, int(mask.sum()) if mask is not None else None, elapsed, fps
        ])
        image = overlay(frame, mask)
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (0, 225, 0), 2)
        title = f"Frame {index} | ID 1 | {state}"
        if best is not None:
            title += f" | sim {best:.3f}"
        if fps is not None:
            title += f" | {fps:.1f} FPS"
        cv2.putText(image, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        self.video.write(image)
        if self.save_masks and mask is not None:
            save_image(self.directory / "masks" / f"{index:06d}.png",
                       mask.astype("uint8") * 255)


def plot_tracking(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    records = pd.read_csv(directory / "tracking.csv")
    frames = records["frame_index"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    axes[0].plot(frames, records["similarity_score"], label="Best")
    axes[0].plot(frames, records["second_best_similarity"], label="Second best")
    axes[0].set(ylabel="Cosine similarity")
    axes[0].legend()
    states = ["LOST", "UNCERTAIN", "TRACKED"]
    axes[1].step(frames, records["tracking_state"].map(dict(zip(states, range(3)))), where="post")
    axes[1].set(yticks=range(3), yticklabels=states, ylabel="Target state")
    axes[2].plot(frames, records["processing_fps"])
    axes[2].set(xlabel="Frame index", ylabel="Inference FPS")
    fig.savefig(directory / "tracking.png", dpi=140)
    plt.close(fig)
