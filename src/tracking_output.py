
"""Annotated MP4, per-frame CSV, JSON, 16-bit masks, and descriptive plots."""

import csv
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from .geometry import overlay
from .video import VideoInfo, save_image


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


MULTI_CSV_COLUMNS = [
    "frame_index",
    "timestamp",
    "track_id",
    "detection_confidence",
    "similarity_score",
    "second_best_similarity",
    "tracking_state",
    "x1",
    "y1",
    "x2",
    "y2",
    "mask_area",
    "processing_time",
    "processing_fps",
    "mask_iou_score",
    "motion_score",
    "association_score",
]

SAM31_CSV_COLUMNS = MULTI_CSV_COLUMNS + [
    "sam_obj_id",
    "observation_source",
    "is_prediction_only",
    "occlusion_level",
    "mahalanobis_d2",
]

RUN_ARTIFACT_FILES = (
    "annotated.mp4",
    "tracking.csv",
    "tracking.json",
    "tracking.png",
    "run.json",
    "evaluation.csv",
    "evaluation.json",
)


def clean_run_directory(directory: Path) -> None:
    """Remove stale tracking/evaluation artifacts and mask PNGs from a reused directory."""
    directory = Path(directory)
    if not directory.exists():
        return
    for filename in RUN_ARTIFACT_FILES:
        target = directory / filename
        if target.is_file() or target.is_symlink():
            target.unlink()
    masks_dir = directory / "masks"
    if masks_dir.is_dir():
        for mask_file in masks_dir.glob("*.png"):
            if mask_file.is_file() or mask_file.is_symlink():
                mask_file.unlink()
        try:
            masks_dir.rmdir()
        except OSError:
            pass


def _format_fps(fps_value: float) -> str:
    if 0.0 < fps_value < 1.0:
        return f"{fps_value:.2f}"
    return f"{fps_value:.1f}"


class PreviewWindow:
    """Resizable OpenCV live-preview window supporting safe Q/Esc/close exit."""

    def __init__(
        self,
        window_name: str,
        width: int,
        height: int,
        *,
        max_width: int = 1280,
        max_height: int = 720,
    ) -> None:
        self.window_name = window_name
        self.active = False
        self._created = False
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._created = True
            scale = min(1.0, max_width / max(1, width), max_height / max(1, height))
            disp_w = max(1, round(width * scale))
            disp_h = max(1, round(height * scale))
            cv2.resizeWindow(self.window_name, disp_w, disp_h)
            self.active = True
        except cv2.error as exc:
            print(f"Warning: preview window unavailable ({exc}); continuing without preview.", file=sys.stderr)
            self.close()

    def show(self, frame: np.ndarray) -> bool:
        if not self.active:
            return False
        try:
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                self.close()
                return False
            visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
            if visible < 1:
                self.close()
                return False
            return True
        except cv2.error as exc:
            print(f"Warning: preview closed due to OpenCV error ({exc}); continuing without preview.", file=sys.stderr)
            self.close()
            return False

    def close(self) -> None:
        self.active = False
        if self._created:
            self._created = False
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass

    def __enter__(self) -> "PreviewWindow":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _track_color_bgr(track_id: int) -> tuple[int, int, int]:
    """Deterministic golden-angle HSV-to-BGR color palette keyed by track_id."""
    hue_deg = (int(track_id) * 137.508) % 360.0
    hsv = np.array([[[hue_deg / 2.0, 220.0, 235.0]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _state_name(state: Any) -> str:
    return state.value if hasattr(state, "value") else str(state)


def _priority_key(obs: Any) -> tuple[float, float, int]:
    conf = float(obs.confidence) if obs.confidence is not None else -1.0
    assoc = float(obs.association_score) if obs.association_score is not None else -1.0
    return (conf, assoc, int(obs.mask_area))


class MultiFrameOutput:
    """Multi-person output writer producing annotated.mp4, CSV, JSON, and 16-bit PNG masks."""

    def __init__(
        self,
        directory: Path,
        info: VideoInfo,
        save_masks: bool = False,
        schema_mode: str = "legacy",
    ):
        if schema_mode not in ("legacy", "sam31"):
            raise ValueError(
                f"schema_mode must be 'legacy' or 'sam31', got {schema_mode!r}"
            )
        self.directory = Path(directory)
        self.info = info
        self.save_masks = bool(save_masks)
        self.schema_mode = schema_mode
        self.resources = ExitStack()
        self._json_frames: list[dict[str, Any]] = []
        self._seen_ids: set[int] = set()

    def __enter__(self) -> "MultiFrameOutput":
        self.directory.mkdir(parents=True, exist_ok=True)
        video = cv2.VideoWriter(
            str(self.directory / "annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.info.fps,
            (self.info.width, self.info.height),
        )
        with ExitStack() as opening:
            opening.callback(video.release)
            if not video.isOpened():
                raise ValueError("Could not initialize MP4 output writer")
            stream = opening.enter_context(
                (self.directory / "tracking.csv").open("w", newline="", encoding="utf-8")
            )
            self.csv = csv.writer(stream)
            self.csv.writerow(
                SAM31_CSV_COLUMNS if self.schema_mode == "sam31" else MULTI_CSV_COLUMNS
            )
            self.video = video
            masks_dir = self.directory / "masks"
            if masks_dir.is_dir():
                for stale_mask in masks_dir.glob("*.png"):
                    if stale_mask.is_file() or stale_mask.is_symlink():
                        stale_mask.unlink()
            if self.save_masks:
                masks_dir.mkdir(parents=True, exist_ok=True)
            self.resources = opening.pop_all()
        return self

    def __exit__(self, *args: Any) -> bool:
        try:
            payload = {
                "schema_version": "2.0-sam31" if self.schema_mode == "sam31" else "1.0",
                "video_info": {**asdict(self.info), "duration": self.info.duration},
                "frames": self._json_frames,
            }
            (self.directory / "tracking.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        finally:
            suppressed = self.resources.__exit__(*args)
        return bool(suppressed)

    def write(
        self,
        frame_index: int,
        frame: np.ndarray,
        tracks: Sequence[Any],
        *,
        timestamp: float | None = None,
        processing_time: float | None = None,
        total_ids: int | None = None,
    ) -> np.ndarray:
        ts = (
            float(timestamp)
            if timestamp is not None
            else float(frame_index / self.info.fps)
        )
        fps = (
            float(1.0 / processing_time)
            if (processing_time is not None and processing_time > 0)
            else None
        )

        track_list = sorted(tracks, key=lambda o: int(o.track_id))
        for obs in track_list:
            self._seen_ids.add(int(obs.track_id))
        resolved_total = (
            int(total_ids) if total_ids is not None else len(self._seen_ids)
        )

        json_tracks: list[dict[str, Any]] = []
        image = frame.copy()

        # Draw masks first (translucent overlay), then boxes/labels on top
        expected_hw = (self.info.height, self.info.width)
        for obs in track_list:
            if bool(getattr(obs, "is_prediction_only", False)):
                continue
            if obs.mask is not None and np.any(obs.mask):
                m = obs.mask.astype(bool, copy=False)
                if m.shape != expected_hw:
                    raise ValueError(
                        f"Mask shape {m.shape} for track {obs.track_id} does not match frame resolution {expected_hw}"
                    )
                color = np.array(_track_color_bgr(obs.track_id), dtype=np.float32)
                image[m] = np.clip(0.55 * image[m] + 0.45 * color, 0, 255).astype(
                    np.uint8
                )

        for obs in track_list:
            tid = int(obs.track_id)
            state_str = _state_name(obs.state)
            is_pred_only = bool(getattr(obs, "is_prediction_only", False))
            color = _track_color_bgr(tid)
            x1, y1, x2, y2 = (int(v) for v in obs.box)
            if is_pred_only or state_str == "OCCLUDED":
                box_color = tuple(int(c * 0.55) for c in color)
                thickness = 1
            else:
                box_color = color
                thickness = 2

            cv2.rectangle(
                image,
                (x1, y1),
                (max(x1, x2 - 1), max(y1, y2 - 1)),
                box_color,
                thickness,
            )

            if is_pred_only:
                label = f"ID:{tid} OCCLUDED (PRED)"
                text_color = box_color
            else:
                label = f"ID:{tid} {state_str}"
                if obs.confidence is not None:
                    label += f" {obs.confidence:.2f}"
                text_color = color
            text_y = max(16, y1 - 6)
            cv2.putText(
                image,
                label,
                (max(0, x1), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                label,
                (max(0, x1), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                1,
                cv2.LINE_AA,
            )

            mask_area_val = 0 if is_pred_only else int(obs.mask_area)
            csv_row: list[Any] = [
                int(frame_index),
                ts,
                tid,
                obs.confidence,
                obs.similarity_score,
                obs.second_best_similarity,
                state_str,
                x1,
                y1,
                x2,
                y2,
                mask_area_val,
                processing_time,
                fps,
                obs.mask_iou_score,
                obs.motion_score,
                obs.association_score,
            ]
            if self.schema_mode == "sam31":
                sam_obj_id_val = getattr(obs, "sam_obj_id", None)
                d2_val = getattr(obs, "mahalanobis_d2", None)
                csv_row.extend(
                    [
                        int(sam_obj_id_val) if sam_obj_id_val is not None else None,
                        getattr(obs, "observation_source", None),
                        is_pred_only,
                        getattr(obs, "occlusion_level", None),
                        float(d2_val) if d2_val is not None else None,
                    ]
                )
            self.csv.writerow(csv_row)

            json_entry: dict[str, Any] = {
                "track_id": tid,
                "tracking_state": state_str,
                "detection_confidence": (
                    float(obs.confidence) if obs.confidence is not None else None
                ),
                "similarity_score": (
                    float(obs.similarity_score)
                    if obs.similarity_score is not None
                    else None
                ),
                "second_best_similarity": (
                    float(obs.second_best_similarity)
                    if obs.second_best_similarity is not None
                    else None
                ),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "mask_area": mask_area_val,
                "mask_iou_score": (
                    float(obs.mask_iou_score)
                    if obs.mask_iou_score is not None
                    else None
                ),
                "motion_score": (
                    float(obs.motion_score)
                    if obs.motion_score is not None
                    else None
                ),
                "association_score": (
                    float(obs.association_score)
                    if obs.association_score is not None
                    else None
                ),
            }
            if self.schema_mode == "sam31" or hasattr(obs, "is_prediction_only"):
                sam_obj_id_val = getattr(obs, "sam_obj_id", None)
                d2_val = getattr(obs, "mahalanobis_d2", None)
                json_entry.update(
                    {
                        "sam_obj_id": int(sam_obj_id_val) if sam_obj_id_val is not None else None,
                        "observation_source": getattr(obs, "observation_source", None),
                        "is_prediction_only": is_pred_only,
                        "occlusion_level": getattr(obs, "occlusion_level", None),
                        "mahalanobis_d2": float(d2_val) if d2_val is not None else None,
                    }
                )
            json_tracks.append(json_entry)

        fps_display = fps if fps is not None else 0.0
        hud = f"Frame {frame_index} | Active {len(track_list)} | Total IDs {resolved_total} | {_format_fps(fps_display)} FPS"
        cv2.putText(
            image, hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            image,
            hud,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        self.video.write(image)

        if self.save_masks:
            mask_canvas = np.zeros(
                (self.info.height, self.info.width), dtype=np.uint16
            )
            for obs in sorted(track_list, key=_priority_key):
                if bool(getattr(obs, "is_prediction_only", False)):
                    continue
                if obs.mask is not None and np.any(obs.mask):
                    tid_int = int(obs.track_id)
                    if not (1 <= tid_int <= 65535):
                        raise ValueError(
                            f"track_id {tid_int} cannot be encoded in a 16-bit PNG mask"
                        )
                    mask_canvas[obs.mask.astype(bool, copy=False)] = np.uint16(tid_int)
            save_image(
                self.directory / "masks" / f"{frame_index:06d}.png", mask_canvas
            )

        self._json_frames.append(
            {
                "frame_index": int(frame_index),
                "timestamp": ts,
                "processing_time": (
                    float(processing_time) if processing_time is not None else None
                ),
                "processing_fps": fps,
                "tracks": json_tracks,
            }
        )
        return image


def plot_multi_tracking(directory: Path) -> None:
    """Plot 3-panel multi-person diagnostics from tracking.json / tracking.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    directory = Path(directory)
    json_path = directory / "tracking.json"
    frames: list[int] = []
    active_counts: list[int] = []
    occluded_counts: list[int] = []
    fps_values: list[float] = []
    mean_assoc_scores: list[float] = []

    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for entry in payload.get("frames", []):
            frames.append(int(entry["frame_index"]))
            tracks = entry.get("tracks", [])
            n_occ = sum(1 for tr in tracks if tr.get("tracking_state") == "OCCLUDED")
            n_act = len(tracks) - n_occ
            active_counts.append(n_act)
            occluded_counts.append(n_occ)
            fps = entry.get("processing_fps")
            fps_values.append(float(fps) if fps is not None else np.nan)
            scores = [
                float(tr["association_score"])
                for tr in tracks
                if tr.get("association_score") is not None
            ]
            mean_assoc_scores.append(float(np.mean(scores)) if scores else np.nan)
    else:
        records = pd.read_csv(directory / "tracking.csv")
        if not records.empty:
            for f_idx, grp in records.groupby("frame_index"):
                frames.append(int(f_idx))
                n_occ = int((grp["tracking_state"] == "OCCLUDED").sum())
                active_counts.append(int(len(grp)) - n_occ)
                occluded_counts.append(n_occ)
                fps_col = grp["processing_fps"].dropna()
                fps_values.append(float(fps_col.iloc[0]) if not fps_col.empty else np.nan)
                assoc_col = grp["association_score"].dropna()
                mean_assoc_scores.append(
                    float(assoc_col.mean()) if not assoc_col.empty else np.nan
                )

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    if frames:
        axes[0].plot(frames, active_counts, label="Active (NEW/TRACKED/REENTERED)")
        axes[0].plot(frames, occluded_counts, label="OCCLUDED")
        axes[0].legend()
        axes[1].plot(frames, fps_values)
        axes[2].plot(frames, mean_assoc_scores, marker="o", markersize=2)
    axes[0].set(ylabel="Track count")
    axes[1].set(ylabel="Inference FPS")
    axes[2].set(xlabel="Frame index", ylabel="Mean assoc. score")
    fig.savefig(directory / "tracking.png", dpi=140)
    plt.close(fig)
