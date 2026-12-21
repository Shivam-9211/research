"""Multi-person tracking state machine with two-stage cascade and SAM directives."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np

from .evaluate import box_iou, mask_iou
from .features import unit_vector
from .geometry import Box, mask_box
from .multi_association import (
    INFEASIBLE_COST,
    DetectionQuery,
    TrackQuery,
    associate_stage1,
    associate_stage2,
    compute_appearance_similarity,
    compute_mask_or_box_iou,
    is_duplicate_detection,
    linear_assignment,
    mask_containment,
)
from .tracker import center


class TrackingState(str, Enum):
    """Lifecycle states for multi-person tracks."""

    NEW = "NEW"
    TRACKED = "TRACKED"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    REENTERED = "REENTERED"
    EXITED = "EXITED"


@dataclass
class Detection:
    """Single frame person detection with optional SAM mask and 512-D embedding."""

    box: Box
    confidence: float
    mask: np.ndarray | None = None
    feature: np.ndarray | None = None
    mask_area: int = 0

    def __post_init__(self) -> None:
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)
            if self.mask_area == 0:
                self.mask_area = int(np.count_nonzero(self.mask))


@dataclass
class TrackObservation:
    """Emitted per-frame observation for downstream video/CSV/JSON outputs."""

    track_id: int
    state: TrackingState
    box: Box
    mask: np.ndarray | None
    mask_area: int
    confidence: float | None
    similarity_score: float | None = None
    second_best_similarity: float | None = None
    mask_iou_score: float | None = None
    motion_score: float | None = None
    association_score: float | None = None


@dataclass
class TrackUpdateDirective:
    """SAM predictor synchronization directives and emitted frame observations."""

    to_register: list[tuple[int, np.ndarray]] = field(default_factory=list)
    to_reseed: list[tuple[int, np.ndarray]] = field(default_factory=list)
    to_remove: list[int] = field(default_factory=list)
    emitted_tracks: list[TrackObservation] = field(default_factory=list)


@dataclass
class TrackRecord:
    """Internal state for an active or lost multi-person track."""

    track_id: int
    state: TrackingState
    box: Box
    mask: np.ndarray | None
    anchor_feature: np.ndarray | None
    ema_feature: np.ndarray | None
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    width: float = 0.0
    height: float = 0.0
    confidence: float | None = None
    missed: int = 0
    missed_det: int = 0
    occlusion_frames: int = 0
    border_exit_frames: int = 0
    last_seen_frame: int = 0
    last_motion_frame: int = 0
    created_frame: int = 0
    last_mask_area: int = 0


@dataclass
class TentativeTrack:
    """Unconfirmed detection candidate awaiting consecutive confirmation."""

    temp_id: int
    box: Box
    mask: np.ndarray | None
    feature: np.ndarray | None
    confidence: float
    hits: int = 1
    missed: int = 0
    last_frame: int = 0


@dataclass
class ExitedTrack:
    """Archived track retained for appearance-based re-entry matching."""

    track_id: int
    last_box: Box
    anchor_feature: np.ndarray | None
    ema_feature: np.ndarray | None
    cx: float
    cy: float
    vx: float
    vy: float
    width: float
    height: float
    exit_frame: int
    last_seen_frame: int
    exited_at_border: bool


class ExitedTrackGallery:
    """Gallery storing exited tracks keyed by persistent `track_id`."""

    def __init__(self) -> None:
        self._tracks: dict[int, ExitedTrack] = {}

    def add(self, track: ExitedTrack) -> None:
        self._tracks[track.track_id] = track

    def pop(self, track_id: int) -> ExitedTrack | None:
        return self._tracks.pop(track_id, None)

    def get(self, track_id: int) -> ExitedTrack | None:
        return self._tracks.get(track_id)

    def values(self) -> list[ExitedTrack]:
        return list(self._tracks.values())

    def __len__(self) -> int:
        return len(self._tracks)

    def __contains__(self, track_id: int) -> bool:
        return track_id in self._tracks


@dataclass
class MultiTrackerConfig:
    """Configuration contract for `MultiPersonTracker` (see SPEC.md §2.2)."""

    # Top-level preserved keys
    acceptance_threshold: float = 0.75
    ambiguity_margin: float = 0.05
    lost_after: int = 3
    max_center_jump_fraction: float = 0.25
    continuity_frames: int = 5

    # multi_person section keys
    min_mask_area: int = 16
    confirm_frames: int = 2
    confirm_high_conf: float = 0.55
    tentative_max_missed: int = 2
    dup_mask_iou_thresh: float = 0.35
    dup_containment_thresh: float = 0.65
    dup_box_iou_thresh: float = 0.50
    w_iou: float = 0.45
    w_app: float = 0.35
    w_motion: float = 0.20
    min_association_score: float = 0.35
    min_iou_gate: float = 0.10
    motion_sigma: float = 0.60
    ema_alpha: float = 0.10
    occlusion_overlap_thresh: float = 0.20
    occlusion_patience: int = 15
    sam_only_patience: int = 3
    reseed_iou_threshold: float = 0.30
    reid_threshold: float = 0.78
    reenter_min_missed: int = 2
    max_lost_frames: int = 30
    exit_border_px: int = 15
    exit_border_frames: int = 3
    sam_history_window: int = 20
    frame_cache_size: int = 4

    @classmethod
    def from_dict(cls, config: dict[str, Any] | None = None) -> "MultiTrackerConfig":
        """Build a config safely from full or partial YAML dictionaries."""
        if not config:
            return cls()
        mp = config.get("multi_person") or {}
        defaults = cls()

        def pick(key: str, source: dict[str, Any], default: Any) -> Any:
            return source[key] if key in source and source[key] is not None else default

        return cls(
            acceptance_threshold=float(
                pick("acceptance_threshold", config, defaults.acceptance_threshold)
            ),
            ambiguity_margin=float(
                pick("ambiguity_margin", config, defaults.ambiguity_margin)
            ),
            lost_after=int(pick("lost_after", config, defaults.lost_after)),
            max_center_jump_fraction=float(
                pick(
                    "max_center_jump_fraction",
                    config,
                    defaults.max_center_jump_fraction,
                )
            ),
            continuity_frames=int(
                pick("continuity_frames", config, defaults.continuity_frames)
            ),
            min_mask_area=int(pick("min_mask_area", mp, defaults.min_mask_area)),
            confirm_frames=int(pick("confirm_frames", mp, defaults.confirm_frames)),
            confirm_high_conf=float(
                pick("confirm_high_conf", mp, defaults.confirm_high_conf)
            ),
            tentative_max_missed=int(
                pick("tentative_max_missed", mp, defaults.tentative_max_missed)
            ),
            dup_mask_iou_thresh=float(
                pick("dup_mask_iou_thresh", mp, defaults.dup_mask_iou_thresh)
            ),
            dup_containment_thresh=float(
                pick("dup_containment_thresh", mp, defaults.dup_containment_thresh)
            ),
            dup_box_iou_thresh=float(
                pick("dup_box_iou_thresh", mp, defaults.dup_box_iou_thresh)
            ),
            w_iou=float(pick("w_iou", mp, defaults.w_iou)),
            w_app=float(pick("w_app", mp, defaults.w_app)),
            w_motion=float(pick("w_motion", mp, defaults.w_motion)),
            min_association_score=float(
                pick("min_association_score", mp, defaults.min_association_score)
            ),
            min_iou_gate=float(pick("min_iou_gate", mp, defaults.min_iou_gate)),
            motion_sigma=float(pick("motion_sigma", mp, defaults.motion_sigma)),
            ema_alpha=float(pick("ema_alpha", mp, defaults.ema_alpha)),
            occlusion_overlap_thresh=float(
                pick("occlusion_overlap_thresh", mp, defaults.occlusion_overlap_thresh)
            ),
            occlusion_patience=int(
                pick("occlusion_patience", mp, defaults.occlusion_patience)
            ),
            sam_only_patience=int(
                pick("sam_only_patience", mp, defaults.sam_only_patience)
            ),
            reseed_iou_threshold=float(
                pick("reseed_iou_threshold", mp, defaults.reseed_iou_threshold)
            ),
            reid_threshold=float(pick("reid_threshold", mp, defaults.reid_threshold)),
            reenter_min_missed=int(
                pick("reenter_min_missed", mp, defaults.reenter_min_missed)
            ),
            max_lost_frames=int(pick("max_lost_frames", mp, defaults.max_lost_frames)),
            exit_border_px=int(pick("exit_border_px", mp, defaults.exit_border_px)),
            exit_border_frames=int(
                pick("exit_border_frames", mp, defaults.exit_border_frames)
            ),
            sam_history_window=int(
                pick("sam_history_window", mp, defaults.sam_history_window)
            ),
            frame_cache_size=int(
                pick("frame_cache_size", mp, defaults.frame_cache_size)
            ),
        )


def _normalize_feature(feature: np.ndarray | None) -> np.ndarray | None:
    if feature is None:
        return None
    return unit_vector(np.asarray(feature, dtype=np.float32))


def _box_dimensions(box: Box) -> tuple[float, float]:
    return max(0.0, float(box[2] - box[0])), max(0.0, float(box[3] - box[1]))


def _predicted_box(track: TrackRecord | ExitedTrack) -> Box:
    pred_cx = track.cx + track.vx
    pred_cy = track.cy + track.vy
    half_w = track.width / 2.0
    half_h = track.height / 2.0
    x1 = int(round(pred_cx - half_w))
    y1 = int(round(pred_cy - half_h))
    x2 = int(round(pred_cx + half_w))
    y2 = int(round(pred_cy + half_h))
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1
    return (x1, y1, x2, y2)


def _point_in_box(px: float, py: float, box: Box) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


class MultiPersonTracker:
    """Simultaneous multi-person association and lifecycle manager."""

    def __init__(
        self,
        config: MultiTrackerConfig | dict[str, Any] | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> None:
        if isinstance(config, MultiTrackerConfig):
            self.config = config
        else:
            self.config = MultiTrackerConfig.from_dict(config)
        self.frame_shape: tuple[int, int] | None = frame_shape

        self.active_tracks: dict[int, TrackRecord] = {}
        self.lost_tracks: dict[int, TrackRecord] = {}
        self.exited_gallery = ExitedTrackGallery()
        self.tentative_tracks: list[TentativeTrack] = []

        self._next_track_id = 1
        self._next_temp_id = 1
        self._initialized = False

    @property
    def active_track_ids(self) -> list[int]:
        return sorted(self.active_tracks.keys())

    @property
    def total_assigned_ids(self) -> int:
        return self._next_track_id - 1

    def get_track(self, track_id: int) -> TrackRecord | ExitedTrack | None:
        if track_id in self.active_tracks:
            return self.active_tracks[track_id]
        if track_id in self.lost_tracks:
            return self.lost_tracks[track_id]
        return self.exited_gallery.get(track_id)

    def _allocate_track_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def _infer_frame_shape(
        self,
        detections: list[Detection],
        sam_masks: dict[int, np.ndarray] | None,
        frame_shape: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        if frame_shape is not None:
            self.frame_shape = frame_shape
            return frame_shape
        if self.frame_shape is not None:
            return self.frame_shape
        if sam_masks:
            for mask in sam_masks.values():
                if mask is not None and mask.ndim >= 2:
                    self.frame_shape = (int(mask.shape[0]), int(mask.shape[1]))
                    return self.frame_shape
        for det in detections:
            if det.mask is not None and det.mask.ndim >= 2:
                self.frame_shape = (int(det.mask.shape[0]), int(det.mask.shape[1]))
                return self.frame_shape
        return None

    def _max_jump(self, frame_shape: tuple[int, int] | None) -> float | None:
        if frame_shape is None:
            return None
        h, w = frame_shape
        return self.config.max_center_jump_fraction * math.hypot(w, h)

    def _filter_valid_detections(self, detections: list[Detection]) -> list[Detection]:
        valid: list[Detection] = []
        for det in detections:
            x1, y1, x2, y2 = det.box
            if x2 <= x1 or y2 <= y1:
                continue
            area = det.mask_area if det.mask is not None else (x2 - x1) * (y2 - y1)
            if area < self.config.min_mask_area:
                continue
            valid.append(det)
        return valid

    def _resolve_sam_register_mask(
        self, det: Detection, frame_shape: tuple[int, int] | None
    ) -> np.ndarray:
        if det.mask is not None:
            return det.mask.astype(bool, copy=False)
        x1, y1, x2, y2 = det.box
        if frame_shape is not None:
            h, w = frame_shape
        else:
            h, w = max(1, y2), max(1, x2)
        mask = np.zeros((h, w), dtype=bool)
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)
        if cx2 > cx1 and cy2 > cy1:
            mask[cy1:cy2, cx1:cx2] = True
        return mask

    def _nms_detections(self, detections: list[Detection]) -> list[Detection]:
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []
        for det in ordered:
            if any(
                is_duplicate_detection(
                    det.box,
                    det.mask,
                    ref.box,
                    ref.mask,
                    self.config.dup_mask_iou_thresh,
                    self.config.dup_containment_thresh,
                    self.config.dup_box_iou_thresh,
                )
                for ref in kept
            ):
                continue
            kept.append(det)
        return kept

    def _update_ema_feature(
        self,
        track: TrackRecord,
        det_feature: np.ndarray | None,
        max_other_iou: float,
    ) -> None:
        unit_det = _normalize_feature(det_feature)
        if unit_det is None:
            return
        if track.anchor_feature is None:
            track.anchor_feature = unit_det
        if max_other_iou >= self.config.occlusion_overlap_thresh:
            return
        if track.ema_feature is None:
            track.ema_feature = unit_det
            return
        blended = (
            1.0 - self.config.ema_alpha
        ) * track.ema_feature + self.config.ema_alpha * unit_det
        normalized = unit_vector(blended)
        if normalized is not None:
            track.ema_feature = normalized

    def _create_new_track(
        self,
        frame_idx: int,
        det: Detection,
        frame_shape: tuple[int, int] | None,
        directive: TrackUpdateDirective,
    ) -> TrackRecord:
        tid = self._allocate_track_id()
        unit_feat = _normalize_feature(det.feature)
        cx, cy = center(det.box)
        w, h = _box_dimensions(det.box)
        reg_mask = self._resolve_sam_register_mask(det, frame_shape)
        track = TrackRecord(
            track_id=tid,
            state=TrackingState.NEW,
            box=det.box,
            mask=det.mask,
            anchor_feature=unit_feat,
            ema_feature=unit_feat,
            cx=float(cx),
            cy=float(cy),
            vx=0.0,
            vy=0.0,
            width=w,
            height=h,
            confidence=det.confidence,
            missed=0,
            missed_det=0,
            occlusion_frames=0,
            border_exit_frames=0,
            last_seen_frame=frame_idx,
            last_motion_frame=frame_idx,
            created_frame=frame_idx,
            last_mask_area=det.mask_area if det.mask is not None else int(np.count_nonzero(reg_mask)),
        )
        self.active_tracks[tid] = track
        directive.to_register.append((tid, reg_mask))
        directive.emitted_tracks.append(
            TrackObservation(
                track_id=tid,
                state=TrackingState.NEW,
                box=det.box,
                mask=det.mask,
                mask_area=det.mask_area,
                confidence=det.confidence,
            )
        )
        return track

    def _archive_to_exited(
        self,
        track: TrackRecord,
        frame_idx: int,
        exited_at_border: bool,
        directive: TrackUpdateDirective,
    ) -> None:
        track.state = TrackingState.EXITED
        directive.to_remove.append(track.track_id)
        self.exited_gallery.add(
            ExitedTrack(
                track_id=track.track_id,
                last_box=track.box,
                anchor_feature=track.anchor_feature,
                ema_feature=track.ema_feature,
                cx=track.cx,
                cy=track.cy,
                vx=track.vx,
                vy=track.vy,
                width=track.width,
                height=track.height,
                exit_frame=frame_idx,
                last_seen_frame=track.last_seen_frame,
                exited_at_border=exited_at_border,
            )
        )

    def _is_border_exit(
        self,
        track: TrackRecord,
        pred_box: Box,
        sam_mask: np.ndarray | None,
        frame_shape: tuple[int, int] | None,
    ) -> bool:
        if frame_shape is None:
            return False
        h, w = frame_shape
        b = self.config.exit_border_px
        x1, y1, x2, y2 = pred_box
        tx1, ty1, tx2, ty2 = track.box
        near_left = min(x1, tx1) <= b and track.vx < -1e-3
        near_right = max(x2, tx2) >= w - b and track.vx > 1e-3
        near_top = min(y1, ty1) <= b and track.vy < -1e-3
        near_bottom = max(y2, ty2) >= h - b and track.vy > 1e-3
        if not (near_left or near_right or near_top or near_bottom):
            return False
        if sam_mask is None:
            return True
        sam_area = int(np.count_nonzero(sam_mask))
        return sam_area == 0 or sam_area < track.last_mask_area

    def _update_matched_motion(
        self, track: TrackRecord, det: Detection, frame_idx: int, *, reset_vel: bool = False
    ) -> None:
        obs_cx, obs_cy = center(det.box)
        dt = max(1, frame_idx - track.last_motion_frame)
        if reset_vel:
            track.vx = 0.0
            track.vy = 0.0
        else:
            inst_vx = float(obs_cx - track.cx) / dt
            inst_vy = float(obs_cy - track.cy) / dt
            beta = 0.7 if (track.vx == 0.0 and track.vy == 0.0) else 0.5
            track.vx = (1.0 - beta) * track.vx + beta * inst_vx
            track.vy = (1.0 - beta) * track.vy + beta * inst_vy
        track.cx = float(obs_cx)
        track.cy = float(obs_cy)
        track.width, track.height = _box_dimensions(det.box)
        track.box = det.box
        track.confidence = det.confidence
        track.last_seen_frame = frame_idx
        track.last_motion_frame = frame_idx

    def _step_initial(
        self,
        frame_idx: int,
        valid_dets: list[Detection],
        frame_shape: tuple[int, int] | None,
    ) -> TrackUpdateDirective:
        self._initialized = True
        directive = TrackUpdateDirective()
        kept = self._nms_detections(valid_dets)
        for det in kept:
            self._create_new_track(frame_idx, det, frame_shape, directive)
        return directive

    def _update_tentative_tracks(
        self,
        frame_idx: int,
        surviving_dets: list[Detection],
        frame_shape: tuple[int, int] | None,
        directive: TrackUpdateDirective,
    ) -> None:
        cfg = self.config
        n_tent = len(self.tentative_tracks)
        n_dets = len(surviving_dets)
        matched_tent_to_det: dict[int, int] = {}

        if n_tent > 0 and n_dets > 0:
            cost = np.full((n_tent, n_dets), INFEASIBLE_COST, dtype=np.float64)
            for i, tent in enumerate(self.tentative_tracks):
                for j, det in enumerate(surviving_dets):
                    iou = compute_mask_or_box_iou(tent.mask, tent.box, det.mask, det.box)
                    _, raw_cos = compute_appearance_similarity(
                        tent.feature, None, det.feature
                    )
                    if iou >= 0.30 or (
                        raw_cos is not None and raw_cos >= cfg.acceptance_threshold
                    ):
                        sim = max(iou, max(0.0, raw_cos) if raw_cos is not None else 0.0)
                        cost[i, j] = 1.0 - sim
            pairs, _, _ = linear_assignment(cost)
            matched_tent_to_det = {i: j for i, j in pairs}

        matched_dets = set(matched_tent_to_det.values())
        promoted_indices: set[int] = set()
        for i, j in matched_tent_to_det.items():
            tent = self.tentative_tracks[i]
            det = surviving_dets[j]
            tent.hits += 1
            tent.missed = 0
            tent.box = det.box
            tent.mask = det.mask
            norm_feat = _normalize_feature(det.feature)
            if norm_feat is not None:
                tent.feature = norm_feat
            tent.confidence = det.confidence
            tent.last_frame = frame_idx
            if (
                det.confidence >= cfg.confirm_high_conf
                or tent.hits >= cfg.confirm_frames
            ):
                self._create_new_track(frame_idx, det, frame_shape, directive)
                promoted_indices.add(i)

        next_tentative: list[TentativeTrack] = []
        for i, tent in enumerate(self.tentative_tracks):
            if i in promoted_indices:
                continue
            if i not in matched_tent_to_det:
                tent.missed += 1
                if tent.missed >= cfg.tentative_max_missed:
                    continue
            next_tentative.append(tent)

        for j, det in enumerate(surviving_dets):
            if j in matched_dets:
                continue
            if det.confidence >= cfg.confirm_high_conf or cfg.confirm_frames <= 1:
                self._create_new_track(frame_idx, det, frame_shape, directive)
            else:
                next_tentative.append(
                    TentativeTrack(
                        temp_id=self._next_temp_id,
                        box=det.box,
                        mask=det.mask,
                        feature=_normalize_feature(det.feature),
                        confidence=det.confidence,
                        hits=1,
                        missed=0,
                        last_frame=frame_idx,
                    )
                )
                self._next_temp_id += 1

        self.tentative_tracks = next_tentative

    def step(
        self,
        frame_idx: int,
        detections: list[Detection],
        sam_masks: dict[int, np.ndarray] | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> TrackUpdateDirective:
        """Advance multi-person tracking by one frame and emit SAM directives."""
        cfg = self.config
        resolved_shape = self._infer_frame_shape(detections, sam_masks, frame_shape)
        valid_dets = self._filter_valid_detections(detections)

        if not self._initialized:
            return self._step_initial(frame_idx, valid_dets, resolved_shape)

        directive = TrackUpdateDirective()
        max_jump = self._max_jump(resolved_shape)

        # Snapshot Stage-1 active tracks & predicted geometry
        active_ids = sorted(self.active_tracks.keys())
        pred_boxes: dict[int, Box] = {}
        raw_sam_masks: dict[int, np.ndarray | None] = {}
        stage1_queries: list[TrackQuery] = []

        for tid in active_ids:
            track = self.active_tracks[tid]
            pbox = _predicted_box(track)
            pred_boxes[tid] = pbox
            s_mask = sam_masks.get(tid) if sam_masks is not None else None
            if s_mask is not None:
                s_mask = np.asarray(s_mask, dtype=bool)
                if np.count_nonzero(s_mask) < cfg.min_mask_area:
                    s_mask = None
            raw_sam_masks[tid] = s_mask

            # If an OCCLUDED track's SAM mask was suppressed or absent, fall back
            # to predicted box IoU in Stage 1 to avoid snapping onto the occluder.
            query_mask = s_mask
            if track.state == TrackingState.OCCLUDED and track.mask is None:
                query_mask = None

            stage1_queries.append(
                TrackQuery(
                    track_id=tid,
                    pred_box=pbox,
                    sam_mask=query_mask,
                    ema_feature=track.ema_feature,
                    anchor_feature=track.anchor_feature,
                    missed=track.missed,
                )
            )

        det_queries = [
            DetectionQuery(
                box=d.box, mask=d.mask, feature=d.feature, confidence=d.confidence
            )
            for d in valid_dets
        ]

        # ---- Stage 1: Active tracks <-> Detections ----
        s1_res = associate_stage1(
            stage1_queries,
            det_queries,
            w_iou=cfg.w_iou,
            w_app=cfg.w_app,
            w_motion=cfg.w_motion,
            min_association_score=cfg.min_association_score,
            min_iou_gate=cfg.min_iou_gate,
            acceptance_threshold=cfg.acceptance_threshold,
            motion_sigma=cfg.motion_sigma,
            max_jump=max_jump,
            continuity_frames=cfg.continuity_frames,
        )

        matched_active_ids: set[int] = set()
        matched_det_indices: set[int] = set()
        stage1_matched_boxes: dict[int, Box] = {}

        for m in s1_res.matches:
            tid = active_ids[m.track_index]
            matched_active_ids.add(tid)
            matched_det_indices.add(m.det_index)
            stage1_matched_boxes[tid] = valid_dets[m.det_index].box

        # Process Stage-1 matches
        for m in s1_res.matches:
            tid = active_ids[m.track_index]
            track = self.active_tracks[tid]
            det = valid_dets[m.det_index]
            prev_missed = track.missed

            other_boxes = [
                stage1_matched_boxes.get(other_tid, pred_boxes[other_tid])
                for other_tid in active_ids
                if other_tid != tid
            ]
            max_other_iou = (
                max(box_iou(det.box, ob) for ob in other_boxes) if other_boxes else 0.0
            )

            self._update_ema_feature(track, det.feature, max_other_iou)
            self._update_matched_motion(track, det, frame_idx)

            s_mask = raw_sam_masks[tid]
            if sam_masks is not None and det.mask is not None:
                need_reseed = False
                if s_mask is None:
                    need_reseed = True
                else:
                    sm_iou = mask_iou(s_mask, det.mask)
                    if sm_iou < cfg.reseed_iou_threshold:
                        confident_cos = (
                            m.affinity.raw_cosine is not None
                            and m.affinity.raw_cosine >= cfg.acceptance_threshold
                        )
                        unambiguous_iou = (
                            m.affinity.iou >= cfg.min_iou_gate
                            and det.confidence >= cfg.confirm_high_conf
                        )
                        if confident_cos or unambiguous_iou:
                            need_reseed = True
                if need_reseed:
                    directive.to_reseed.append((tid, det.mask))

            track.mask = det.mask if det.mask is not None else s_mask
            track.last_mask_area = (
                det.mask_area
                if det.mask is not None
                else (int(np.count_nonzero(s_mask)) if s_mask is not None else 0)
            )
            track.missed = 0
            track.missed_det = 0
            track.occlusion_frames = 0
            track.border_exit_frames = 0
            track.state = (
                TrackingState.REENTERED
                if prev_missed >= cfg.reenter_min_missed
                else TrackingState.TRACKED
            )

            obs_mask = track.mask
            obs_area = (
                int(np.count_nonzero(obs_mask)) if obs_mask is not None else 0
            )
            directive.emitted_tracks.append(
                TrackObservation(
                    track_id=tid,
                    state=track.state,
                    box=det.box,
                    mask=obs_mask,
                    mask_area=obs_area,
                    confidence=det.confidence,
                    similarity_score=m.affinity.raw_cosine,
                    second_best_similarity=m.second_best_cosine,
                    mask_iou_score=m.affinity.iou,
                    motion_score=m.affinity.motion,
                    association_score=m.affinity.score,
                )
            )

        # Suppress unmatched detections that are duplicates of Stage-1 matched tracks
        # before Stage-2 re-ID so duplicates cannot steal LOST/EXITED identities.
        matched_refs = [self.active_tracks[tid] for tid in matched_active_ids]
        post_s1_det_indices: list[int] = []
        for j in s1_res.unmatched_det_indices:
            det = valid_dets[j]
            if any(
                is_duplicate_detection(
                    det.box,
                    det.mask,
                    ref.box,
                    ref.mask,
                    cfg.dup_mask_iou_thresh,
                    cfg.dup_containment_thresh,
                    cfg.dup_box_iou_thresh,
                )
                for ref in matched_refs
            ):
                continue
            post_s1_det_indices.append(j)

        # ---- Stage 2: LOST tracks + ExitedTrackGallery <-> Remaining Detections ----
        lost_ids = sorted(self.lost_tracks.keys())
        exited_list = self.exited_gallery.values()
        stage2_entries: list[tuple[str, int, TrackQuery]] = []

        for tid in lost_ids:
            t_rec = self.lost_tracks[tid]
            stage2_entries.append(
                (
                    "lost",
                    tid,
                    TrackQuery(
                        track_id=tid,
                        pred_box=_predicted_box(t_rec),
                        sam_mask=None,
                        ema_feature=t_rec.ema_feature,
                        anchor_feature=t_rec.anchor_feature,
                        missed=t_rec.missed,
                        is_exited=False,
                    ),
                )
            )
        for ex in exited_list:
            frames_since_seen = max(1, frame_idx - ex.last_seen_frame)
            stage2_entries.append(
                (
                    "exited",
                    ex.track_id,
                    TrackQuery(
                        track_id=ex.track_id,
                        pred_box=ex.last_box,
                        sam_mask=None,
                        ema_feature=ex.ema_feature,
                        anchor_feature=ex.anchor_feature,
                        missed=frames_since_seen,
                        is_exited=True,
                    ),
                )
            )

        s2_det_queries = [det_queries[j] for j in post_s1_det_indices]
        s2_res = associate_stage2(
            [entry[2] for entry in stage2_entries],
            s2_det_queries,
            reid_threshold=cfg.reid_threshold,
            ambiguity_margin=cfg.ambiguity_margin,
            motion_sigma=cfg.motion_sigma,
            max_jump=max_jump,
            continuity_frames=cfg.continuity_frames,
        )

        matched_lost_ids: set[int] = set()
        stage2_matched_det_orig_indices: set[int] = set()

        for m in s2_res.matches:
            kind, tid, _ = stage2_entries[m.candidate_index]
            orig_j = post_s1_det_indices[m.det_index]
            det = valid_dets[orig_j]
            stage2_matched_det_orig_indices.add(orig_j)

            other_boxes = [
                obs.box for obs in directive.emitted_tracks
            ] + [
                pred_boxes[aid]
                for aid in active_ids
                if aid not in matched_active_ids
            ]
            max_other_iou = (
                max(box_iou(det.box, ob) for ob in other_boxes) if other_boxes else 0.0
            )

            if kind == "lost":
                matched_lost_ids.add(tid)
                track = self.lost_tracks.pop(tid)
                self._update_ema_feature(track, det.feature, max_other_iou)
                self._update_matched_motion(track, det, frame_idx, reset_vel=True)
                reg_mask = self._resolve_sam_register_mask(det, resolved_shape)
                track.mask = det.mask
                track.last_mask_area = (
                    det.mask_area
                    if det.mask is not None
                    else int(np.count_nonzero(reg_mask))
                )
                track.missed = 0
                track.missed_det = 0
                track.occlusion_frames = 0
                track.border_exit_frames = 0
                track.state = TrackingState.REENTERED
                self.active_tracks[tid] = track
                directive.to_reseed.append((tid, reg_mask))
            else:
                ex = self.exited_gallery.pop(tid)
                assert ex is not None
                cx, cy = center(det.box)
                w, h = _box_dimensions(det.box)
                reg_mask = self._resolve_sam_register_mask(det, resolved_shape)
                track = TrackRecord(
                    track_id=tid,
                    state=TrackingState.REENTERED,
                    box=det.box,
                    mask=det.mask,
                    anchor_feature=ex.anchor_feature,
                    ema_feature=ex.ema_feature,
                    cx=float(cx),
                    cy=float(cy),
                    vx=0.0,
                    vy=0.0,
                    width=w,
                    height=h,
                    confidence=det.confidence,
                    missed=0,
                    missed_det=0,
                    occlusion_frames=0,
                    border_exit_frames=0,
                    last_seen_frame=frame_idx,
                    last_motion_frame=frame_idx,
                    created_frame=ex.last_seen_frame,
                    last_mask_area=(
                        det.mask_area
                        if det.mask is not None
                        else int(np.count_nonzero(reg_mask))
                    ),
                )
                self._update_ema_feature(track, det.feature, max_other_iou)
                self.active_tracks[tid] = track
                directive.to_register.append((tid, reg_mask))

            obs_mask = track.mask
            obs_area = int(np.count_nonzero(obs_mask)) if obs_mask is not None else 0
            directive.emitted_tracks.append(
                TrackObservation(
                    track_id=tid,
                    state=TrackingState.REENTERED,
                    box=det.box,
                    mask=obs_mask,
                    mask_area=obs_area,
                    confidence=det.confidence,
                    similarity_score=m.affinity.raw_cosine,
                    second_best_similarity=m.second_best_cosine,
                    mask_iou_score=m.affinity.iou,
                    motion_score=m.affinity.motion,
                    association_score=m.affinity.score,
                )
            )

        # Advance missed counters for remaining unmatched LOST tracks
        for tid in lost_ids:
            if tid in matched_lost_ids:
                continue
            track = self.lost_tracks[tid]
            track.missed += 1
            track.missed_det += 1
            if track.missed >= cfg.max_lost_frames:
                self.lost_tracks.pop(tid)
                self._archive_to_exited(
                    track, frame_idx, exited_at_border=False, directive=directive
                )

        # ---- Unmatched Active Tracks: Border Exit / SAM-Only / Occlusion / Lost ----
        # Reference boxes/masks from already-matched tracks (Stage 1 + Stage 2)
        matched_emitted = list(directive.emitted_tracks)
        unmatched_active_ids = [
            tid for tid in active_ids if tid not in matched_active_ids
        ]

        for tid in unmatched_active_ids:
            track = self.active_tracks[tid]
            pbox = pred_boxes[tid]
            s_mask = raw_sam_masks[tid]

            # 1. Border exit check
            if self._is_border_exit(track, pbox, s_mask, resolved_shape):
                track.border_exit_frames += 1
                if track.border_exit_frames >= cfg.exit_border_frames:
                    self.active_tracks.pop(tid)
                    self._archive_to_exited(
                        track, frame_idx, exited_at_border=True, directive=directive
                    )
                    continue
            else:
                track.border_exit_frames = 0

            # Other active emitted masks/boxes on frame t (including earlier SAM-only tracks)
            other_obs = [obs for obs in directive.emitted_tracks if obs.track_id != tid]
            other_masks = [obs.mask for obs in other_obs if obs.mask is not None]
            other_boxes = [obs.box for obs in other_obs]

            max_mask_overlap = 0.0
            if s_mask is not None and other_masks:
                for om in other_masks:
                    ov = max(
                        mask_iou(s_mask, om),
                        mask_containment(s_mask, om),
                    )
                    if ov > max_mask_overlap:
                        max_mask_overlap = ov

            sam_box = mask_box(s_mask) if s_mask is not None else None
            eval_box = sam_box if sam_box is not None else pbox
            max_other_box_iou = (
                max(box_iou(eval_box, ob) for ob in other_boxes) if other_boxes else 0.0
            )

            # 2. SAM-only propagation within sam_only_patience
            if (
                s_mask is not None
                and sam_box is not None
                and max_mask_overlap < 0.70
                and track.missed_det < cfg.sam_only_patience
            ):
                track.missed_det += 1
                track.box = sam_box
                track.mask = s_mask
                sam_area = int(np.count_nonzero(s_mask))
                if max_other_box_iou >= 0.15:
                    track.state = TrackingState.OCCLUDED
                    track.occlusion_frames += 1
                else:
                    track.state = TrackingState.TRACKED
                    scx, scy = center(sam_box)
                    track.cx = float(scx)
                    track.cy = float(scy)
                    track.width, track.height = _box_dimensions(sam_box)
                    track.last_motion_frame = frame_idx
                directive.emitted_tracks.append(
                    TrackObservation(
                        track_id=tid,
                        state=track.state,
                        box=sam_box,
                        mask=s_mask,
                        mask_area=sam_area,
                        confidence=None,
                    )
                )
                continue

            # 3. Complete / heavy occlusion retention
            visible_occluders = [
                obs.box
                for obs in matched_emitted
                if obs.state
                in (
                    TrackingState.TRACKED,
                    TrackingState.NEW,
                    TrackingState.REENTERED,
                )
            ]
            pred_c = center(pbox)
            occluded_by_active = any(
                box_iou(pbox, ob) >= 0.15 or _point_in_box(pred_c[0], pred_c[1], ob)
                for ob in visible_occluders
            )
            if occluded_by_active and track.occlusion_frames < cfg.occlusion_patience:
                track.state = TrackingState.OCCLUDED
                track.occlusion_frames += 1
                track.missed += 1
                track.cx = float(pred_c[0])
                track.cy = float(pred_c[1])
                track.vx *= 0.7
                track.vy *= 0.7
                track.box = pbox
                track.mask = None
                track.last_motion_frame = frame_idx
                directive.emitted_tracks.append(
                    TrackObservation(
                        track_id=tid,
                        state=TrackingState.OCCLUDED,
                        box=pbox,
                        mask=None,
                        mask_area=0,
                        confidence=None,
                    )
                )
                continue

            # 4. Missed detection -> LOST -> EXITED
            track.missed += 1
            track.missed_det += 1
            if track.missed >= cfg.max_lost_frames:
                self.active_tracks.pop(tid)
                self._archive_to_exited(
                    track, frame_idx, exited_at_border=False, directive=directive
                )
            elif track.missed >= cfg.lost_after:
                track.state = TrackingState.LOST
                track.mask = None
                track.vx *= 0.5
                track.vy *= 0.5
                self.active_tracks.pop(tid)
                self.lost_tracks[tid] = track
            else:
                track.cx = float(pred_c[0])
                track.cy = float(pred_c[1])
                track.vx *= 0.8
                track.vy *= 0.8
                track.box = pbox
                track.mask = None
                track.last_motion_frame = frame_idx

        # ---- Unmatched Remaining Detections: Duplicate Suppression & New Arrivals ----
        remaining_dets = [
            valid_dets[j]
            for j in post_s1_det_indices
            if j not in stage2_matched_det_orig_indices
        ]
        surviving_dets: list[Detection] = []
        active_emitted = list(directive.emitted_tracks)
        for det in remaining_dets:
            if any(
                is_duplicate_detection(
                    det.box,
                    det.mask,
                    obs.box,
                    obs.mask,
                    cfg.dup_mask_iou_thresh,
                    cfg.dup_containment_thresh,
                    cfg.dup_box_iou_thresh,
                )
                for obs in active_emitted
            ):
                continue
            surviving_dets.append(det)

        surviving_dets = self._nms_detections(surviving_dets)
        self._update_tentative_tracks(
            frame_idx, surviving_dets, resolved_shape, directive
        )

        return directive
