"""Bounded-RAM streaming frame store and single-pass SAM 2.1 multi-person runner."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import AbstractContextManager
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .detector import PersonDetector
from .features import Features
from .geometry import crop, mask_box
from .multi_tracker import Detection, MultiPersonTracker, TrackUpdateDirective
from .video import VideoInfo, open_video

SAM2_IMAGE_MEAN = (0.485, 0.456, 0.406)
SAM2_IMAGE_STD = (0.229, 0.224, 0.225)
JPEG_SUFFIXES = {".jpg", ".jpeg"}


def _list_sorted_jpegs(directory: Path) -> list[Path]:
    files = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in JPEG_SUFFIXES
    ]
    if not files:
        raise ValueError(f"No JPEG frames found in directory: {directory}")
    try:
        files.sort(key=lambda p: int(p.stem))
    except ValueError as exc:
        raise ValueError(
            f"JPEG frame filenames in {directory} must have integer stems"
        ) from exc
    return files


def _read_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError(f"Could not decode image frame: {path}")
    return image


class FrameSource:
    """Unified sequential reader for video files and chronological JPEG directories."""

    def __init__(
        self,
        path: Path,
        start_frame: int = 0,
        max_frames: int | None = None,
        default_fps: float = 30.0,
    ) -> None:
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {max_frames}")
        if not math.isfinite(default_fps) or default_fps <= 0:
            raise ValueError(f"default_fps must be finite and > 0, got {default_fps}")

        self.path = Path(path)
        self.start_frame = int(start_frame)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.default_fps = float(default_fps)

        self._video_cm: AbstractContextManager[tuple[VideoInfo, Iterator[np.ndarray]]] | None = None
        self._video_iter: Iterator[np.ndarray] | None = None
        self._jpeg_paths: list[Path] | None = None
        self._first_frame: np.ndarray | None = None
        self._info: VideoInfo | None = None
        self._consumed = False

    @property
    def info(self) -> VideoInfo:
        if self._info is None:
            raise RuntimeError("FrameSource must be entered as a context manager first")
        return self._info

    @property
    def is_seekable(self) -> bool:
        return self._jpeg_paths is not None

    @property
    def frame_paths(self) -> list[Path] | None:
        return self._jpeg_paths

    def __enter__(self) -> "FrameSource":
        if self.max_frames == 0:
            raise ValueError("max_frames must be >= 1 or None")

        if self.path.is_dir():
            all_files = _list_sorted_jpegs(self.path)
            end = (
                self.start_frame + self.max_frames
                if self.max_frames is not None
                else len(all_files)
            )
            sliced = all_files[self.start_frame : end]
            if not sliced:
                raise ValueError(
                    f"No frames in slice [{self.start_frame}:{end}] for {self.path}"
                )
            first = _read_bgr_image(sliced[0])
            h, w = first.shape[:2]
            self._jpeg_paths = sliced
            self._first_frame = first
            self._info = VideoInfo(
                fps=self.default_fps,
                width=int(w),
                height=int(h),
                frame_count=len(sliced),
            )
            return self

        if self.path.is_file():
            cm = open_video(self.path)
            raw_info, frame_iter = cm.__enter__()
            self._video_cm = cm
            self._video_iter = frame_iter
            try:
                first: np.ndarray | None = None
                for idx, frame in enumerate(frame_iter):
                    if idx == self.start_frame:
                        first = frame
                        break
                if first is None:
                    raise ValueError(
                        f"start_frame={self.start_frame} exceeds frame count in {self.path}"
                    )
                self._first_frame = first
                if raw_info.frame_count is not None:
                    remaining = max(0, raw_info.frame_count - self.start_frame)
                    sliced_count: int | None = (
                        min(remaining, self.max_frames)
                        if self.max_frames is not None
                        else remaining
                    )
                else:
                    sliced_count = None
                self._info = VideoInfo(
                    fps=raw_info.fps,
                    width=raw_info.width,
                    height=raw_info.height,
                    frame_count=sliced_count,
                )
                return self
            except Exception:
                cm.__exit__(None, None, None)
                self._video_cm = None
                self._video_iter = None
                raise

        raise ValueError(f"Input path does not exist: {self.path}")

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._video_cm is not None:
            self._video_cm.__exit__(exc_type, exc_val, exc_tb)
            self._video_cm = None
            self._video_iter = None

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self._info is None or self._first_frame is None:
            raise RuntimeError("FrameSource must be entered as a context manager first")
        if self._consumed:
            raise RuntimeError("FrameSource iterator can only be consumed once")
        self._consumed = True

        fps = self._info.fps
        if self._jpeg_paths is not None:
            yield 0, 0.0, self._first_frame
            expected_hw = (self._info.height, self._info.width)
            for idx, img_path in enumerate(self._jpeg_paths[1:], start=1):
                frame = _read_bgr_image(img_path)
                if frame.shape[:2] != expected_hw:
                    raise ValueError(
                        f"Resolution changed at frame {idx}: expected {expected_hw}, got {frame.shape[:2]}"
                    )
                yield idx, idx / fps, frame
            return

        assert self._video_iter is not None
        yield 0, 0.0, self._first_frame
        if self.max_frames == 1:
            return
        idx = 1
        for frame in self._video_iter:
            yield idx, idx / fps, frame
            idx += 1
            if self.max_frames is not None and idx >= self.max_frames:
                break


class StreamingFrameStore:
    """Bounded-RAM LRU tensor store compatible with SAM2VideoPredictor `images`."""

    def __init__(
        self,
        image_size: int = 1024,
        frame_cache_size: int = 4,
        known_frame_count: int | None = None,
        seekable_paths: list[Path] | None = None,
        img_mean: tuple[float, float, float] = SAM2_IMAGE_MEAN,
        img_std: tuple[float, float, float] = SAM2_IMAGE_STD,
    ) -> None:
        if frame_cache_size < 2:
            raise ValueError(f"frame_cache_size must be >= 2, got {frame_cache_size}")
        self.image_size = int(image_size)
        self.cache_size = int(frame_cache_size)
        self.known_frame_count = known_frame_count
        self.seekable_paths = seekable_paths
        self._mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
        self._std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
        self._cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._seen_count = 0

    def preprocess_bgr(self, bgr_frame: np.ndarray) -> torch.Tensor:
        """Convert BGR uint8 HxWx3 frame into normalized float32 [3, S, S] tensor."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            rgb = cv2.resize(
                rgb,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR,
            )
        tensor = (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0
        )
        tensor = (tensor - self._mean) / self._std
        return tensor

    def _insert(self, frame_idx: int, tensor: torch.Tensor) -> None:
        if frame_idx in self._cache:
            self._cache.move_to_end(frame_idx)
            self._cache[frame_idx] = tensor
            return
        self._cache[frame_idx] = tensor
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def push_frame(
        self,
        frame_idx: int,
        bgr_frame: np.ndarray,
        inference_state: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Ingest a sequential frame into the bounded LRU cache."""
        if frame_idx < 0:
            raise IndexError(f"frame_idx must be >= 0, got {frame_idx}")
        tensor = self.preprocess_bgr(bgr_frame)
        self._insert(frame_idx, tensor)
        self._seen_count = max(self._seen_count, frame_idx + 1)
        if inference_state is not None and self.known_frame_count is None:
            current_len = int(inference_state.get("num_frames", 0))
            inference_state["num_frames"] = max(current_len, frame_idx + 1)
        return tensor

    def finalize(self, inference_state: dict[str, Any] | None = None) -> None:
        """Freeze final frame count when a sequential stream reaches EOF."""
        self.known_frame_count = self._seen_count
        if inference_state is not None:
            inference_state["num_frames"] = self._seen_count

    def cached_indices(self) -> list[int]:
        return list(self._cache.keys())

    def __len__(self) -> int:
        if self.known_frame_count is not None:
            return int(self.known_frame_count)
        return self._seen_count

    def __contains__(self, frame_idx: object) -> bool:
        return isinstance(frame_idx, int) and frame_idx in self._cache

    def __getitem__(self, frame_idx: int) -> torch.Tensor:
        if not isinstance(frame_idx, int):
            raise TypeError(f"Frame index must be int, got {type(frame_idx).__name__}")
        if frame_idx < 0:
            raise IndexError(f"Negative frame index not supported: {frame_idx}")
        if frame_idx in self._cache:
            self._cache.move_to_end(frame_idx)
            return self._cache[frame_idx]
        if (
            self.seekable_paths is not None
            and 0 <= frame_idx < len(self.seekable_paths)
        ):
            tensor = self.preprocess_bgr(_read_bgr_image(self.seekable_paths[frame_idx]))
            self._insert(frame_idx, tensor)
            self._seen_count = max(self._seen_count, frame_idx + 1)
            return tensor
        raise IndexError(
            f"Frame {frame_idx} is not in the bounded LRU cache (cached={list(self._cache.keys())}) "
            "and cannot be reloaded from a non-seekable stream"
        )

    def build_inference_state(
        self,
        video_height: int,
        video_width: int,
        device: str | torch.device,
        offload_video_to_cpu: bool = True,
        offload_state_to_cpu: bool = True,
    ) -> dict[str, Any]:
        """Construct a SAM2VideoPredictor-compatible `inference_state` dict."""
        compute_device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        storage_device = (
            torch.device("cpu") if offload_state_to_cpu else compute_device
        )
        return {
            "images": self,
            "num_frames": len(self),
            "offload_video_to_cpu": offload_video_to_cpu,
            "offload_state_to_cpu": offload_state_to_cpu,
            "video_height": int(video_height),
            "video_width": int(video_width),
            "device": compute_device,
            "storage_device": storage_device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
        }


class MultiPersonSAMRunner:
    """Orchestrates YOLOv8 + shared SAM 2.1 backbone + ResNet-18 + MultiPersonTracker."""

    def __init__(
        self,
        config: dict[str, Any],
        device: str,
        *,
        video_info: VideoInfo,
        sam_checkpoint: Path | None = None,
        seekable_paths: list[Path] | None = None,
        detector: Any | None = None,
        features: Any | None = None,
        video_predictor: Any | None = None,
        image_predictor: Any | None = None,
        tracker: MultiPersonTracker | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.video_info = video_info

        self.tracker = tracker or MultiPersonTracker(
            config, frame_shape=(video_info.height, video_info.width)
        )
        self.detector = detector or PersonDetector(
            config["yolo_weights"],
            device,
            config["yolo_confidence"],
            config["yolo_image_size"],
        )
        self.features = features or Features(device)

        if video_predictor is None:
            from sam2.build_sam import build_sam2_video_predictor

            ckpt = (
                Path(sam_checkpoint)
                if sam_checkpoint is not None
                else Path(config["sam_checkpoint"])
            )
            if not ckpt.is_file():
                raise ValueError(f"SAM 2 checkpoint missing: {ckpt}")
            video_predictor = build_sam2_video_predictor(
                config["sam_config"],
                str(ckpt),
                device=device,
                mode="eval",
                apply_postprocessing=False,
            )
        self.video_predictor = video_predictor

        if image_predictor is None:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            image_predictor = SAM2ImagePredictor(self.video_predictor)
        self.image_predictor = image_predictor

        image_size = int(getattr(self.video_predictor, "image_size", 1024))
        self.frame_store = StreamingFrameStore(
            image_size=image_size,
            frame_cache_size=self.tracker.config.frame_cache_size,
            known_frame_count=video_info.frame_count,
            seekable_paths=seekable_paths,
        )
        self.inference_state = self.frame_store.build_inference_state(
            video_height=video_info.height,
            video_width=video_info.width,
            device=device,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )

    def _inject_image_predictor_features(self, frame_idx: int) -> None:
        """Share Hiera backbone features computed by SAM2VideoPredictor into SAM2ImagePredictor."""
        cached = self.inference_state["cached_features"].get(frame_idx)
        if cached is None:
            self.video_predictor._get_image_feature(
                self.inference_state, frame_idx, batch_size=1
            )
            cached = self.inference_state["cached_features"][frame_idx]

        _, backbone_out = cached
        _, vision_feats, _, _ = self.video_predictor._prepare_backbone_features(
            backbone_out
        )
        if getattr(self.video_predictor, "directly_add_no_mem_embed", False):
            vision_feats[-1] = vision_feats[-1] + self.video_predictor.no_mem_embed

        feat_sizes = getattr(
            self.image_predictor,
            "_bb_feat_sizes",
            [(256, 256), (128, 128), (64, 64)],
        )
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        self.image_predictor._features = {
            "image_embed": feats[-1],
            "high_res_feats": feats[:-1],
        }
        self.image_predictor._orig_hw = [
            (self.video_info.height, self.video_info.width)
        ]
        self.image_predictor._is_image_set = True
        self.image_predictor._is_batch = False

    def _prune_memory(self, frame_idx: int) -> None:
        """Bound SAM non-conditioning memory, cached inputs, and cached frame features."""
        cutoff = frame_idx - self.tracker.config.sam_history_window
        for obj_idx, obj_out in self.inference_state["output_dict_per_obj"].items():
            cond_frames = obj_out.get("cond_frame_outputs", {})
            non_cond = obj_out.get("non_cond_frame_outputs", {})
            stale = [k for k in non_cond if k < cutoff]
            for k in stale:
                del non_cond[k]

            for container_key in (
                "mask_inputs_per_obj",
                "point_inputs_per_obj",
                "frames_tracked_per_obj",
            ):
                per_obj = self.inference_state.get(container_key, {}).get(obj_idx)
                if per_obj:
                    stale_in = [
                        k for k in per_obj if k < cutoff and k not in cond_frames
                    ]
                    for k in stale_in:
                        del per_obj[k]

        stale_feats = [
            k for k in self.inference_state["cached_features"] if k < frame_idx
        ]
        for k in stale_feats:
            del self.inference_state["cached_features"][k]

    def process_frame(
        self, frame_idx: int, bgr_frame: np.ndarray
    ) -> TrackUpdateDirective:
        """Run one streaming multi-person detection, propagation, association, and SAM sync step."""
        self.frame_store.push_frame(
            frame_idx, bgr_frame, inference_state=self.inference_state
        )

        # 1. Propagate existing active/lost SAM objects on frame t > 0
        sam_masks: dict[int, np.ndarray] = {}
        if len(self.inference_state["obj_ids"]) > 0 and frame_idx > 0:
            step_iter = self.video_predictor.propagate_in_video(
                self.inference_state,
                start_frame_idx=frame_idx,
                max_frame_num_to_track=0,
            )
            step_out = next(iter(step_iter), None)
            if step_out is not None:
                _, obj_ids, video_res_masks = step_out
                for idx, oid in enumerate(obj_ids):
                    mask_tensor = video_res_masks[idx, 0] > 0
                    if isinstance(mask_tensor, torch.Tensor):
                        mask_arr = mask_tensor.detach().cpu().numpy().astype(bool)
                    else:
                        mask_arr = np.asarray(mask_tensor, dtype=bool)
                    sam_masks[int(oid)] = mask_arr

        # 2. Detect persons and segment boxes via single-pass shared Hiera features
        raw_dets = list(self.detector(bgr_frame))
        detections: list[Detection] = []
        if raw_dets:
            self._inject_image_predictor_features(frame_idx)
            for det_box, conf in raw_dets:
                x1, y1, x2, y2 = det_box
                prompt_box = np.array(
                    [x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], dtype=np.float32
                )
                with torch.inference_mode():
                    masks, _, _ = self.image_predictor.predict(
                        box=prompt_box, multimask_output=False
                    )
                mask = np.asarray(masks[0], dtype=bool)
                region_box = mask_box(mask)
                if region_box is None:
                    continue
                feature = self.features(crop(bgr_frame, region_box, mask))
                detections.append(
                    Detection(
                        box=region_box,
                        confidence=float(conf),
                        mask=mask,
                        feature=feature,
                        mask_area=int(np.count_nonzero(mask)),
                    )
                )

        # 3. Advance association and track lifecycle state machine
        directive = self.tracker.step(
            frame_idx,
            detections,
            sam_masks=sam_masks if sam_masks else None,
            frame_shape=(self.video_info.height, self.video_info.width),
        )

        # 4. Apply SAM directives: removals BEFORE registrations and reseeds
        cached_current = self.inference_state["cached_features"].get(frame_idx)
        for tid in directive.to_remove:
            self.video_predictor.remove_object(
                self.inference_state, tid, strict=False, need_output=False
            )
            if (
                cached_current is not None
                and frame_idx not in self.inference_state["cached_features"]
            ):
                self.inference_state["cached_features"][frame_idx] = cached_current

        for tid, mask in directive.to_register:
            self.video_predictor.add_new_mask(
                self.inference_state, frame_idx=frame_idx, obj_id=tid, mask=mask
            )

        for tid, mask in directive.to_reseed:
            self.video_predictor.add_new_mask(
                self.inference_state, frame_idx=frame_idx, obj_id=tid, mask=mask
            )

        # 5. Bound SAM temporal memory and frame feature cache
        self._prune_memory(frame_idx)
        return directive
