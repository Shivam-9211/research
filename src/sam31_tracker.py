"""SAM 3.1 + ViT-B/16 + Kalman Filter multi-person tracker and Ablation A-E engine.

This module implements persistent research track ID assignment, bidirectional
SAM-native-to-research ID mapping, per-track 8-state Kalman filtering,
contamination-protected ViT-B/16 appearance memory, occlusion-aware adaptive
fusion, Stage-1/Stage-2 Hungarian association, and Ablation modes A through E.

It strictly avoids importing any legacy detector, ResNet-18, or SAM 2.1 modules.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import Box, mask_box
from .kalman_filter import KalmanConfig, KalmanPrediction, PersonKalmanFilter, cxcywh_to_box
from .sam31_backend import Sam31Observation
from .vit_features import (
    AppearanceMemory,
    ViTFeatureConfig,
    ViTFeatureExtractor,
    cosine_similarity,
    unit_vector_768,
)

VALID_ABLATION_MODES: tuple[str, ...] = ("A", "B", "C", "D", "E")
VALID_OCCLUSION_LEVELS: tuple[str, ...] = ("none", "partial", "complete")
VALID_OBS_SOURCES: tuple[str, ...] = ("sam31_visible", "kalman_prediction_only")

INFEASIBLE_COST = 1e6
MAX_VALID_COST = 1e5


class TrackingState(str, Enum):
    """Lifecycle states for multi-person tracks."""

    NEW = "NEW"
    TRACKED = "TRACKED"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    REENTERED = "REENTERED"
    EXITED = "EXITED"


def _box_iou(a: Box, b: Box) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("Masks must share a resolution to compute IoU")
    ab = a.astype(bool, copy=False)
    bb = b.astype(bool, copy=False)
    union = int(np.count_nonzero(ab | bb))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(ab & bb))
    return float(inter / union)


def _mask_containment(inner: np.ndarray | None, outer: np.ndarray | None) -> float:
    if inner is None or outer is None:
        return 0.0
    if inner.shape != outer.shape:
        raise ValueError("Masks must share a resolution to compute containment")
    ib = inner.astype(bool, copy=False)
    area = int(np.count_nonzero(ib))
    if area == 0:
        return 0.0
    ob = outer.astype(bool, copy=False)
    inter = int(np.count_nonzero(ib & ob))
    return float(inter / area)


def _has_mask(mask: np.ndarray | None) -> bool:
    return mask is not None and bool(np.any(mask))


def _compute_mask_or_box_iou(
    mask_a: np.ndarray | None,
    box_a: Box,
    mask_b: np.ndarray | None,
    box_b: Box,
) -> float:
    if _has_mask(mask_a) and _has_mask(mask_b):
        assert mask_a is not None and mask_b is not None
        return _mask_iou(mask_a, mask_b)
    return _box_iou(box_a, box_b)


def _box_center(box: Box) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def _point_in_box(px: float, py: float, box: Box) -> bool:
    return float(box[0]) <= px <= float(box[2]) and float(box[1]) <= py <= float(box[3])


def _normalized_center_dist(box_a: Box, box_b: Box) -> float:
    ax, ay = _box_center(box_a)
    bx, by = _box_center(box_b)
    w = max(0.0, float(box_a[2] - box_a[0]))
    h = max(0.0, float(box_a[3] - box_a[1]))
    scale = max(math.hypot(w, h), 32.0)
    return float(math.hypot(bx - ax, by - ay) / scale)


def _is_duplicate_detection(
    det_box: Box,
    det_mask: np.ndarray | None,
    ref_box: Box,
    ref_mask: np.ndarray | None,
    dup_mask_iou_thresh: float,
    dup_containment_thresh: float,
    dup_box_iou_thresh: float,
) -> bool:
    if _has_mask(det_mask) and _has_mask(ref_mask):
        assert det_mask is not None and ref_mask is not None
        if _mask_iou(det_mask, ref_mask) >= dup_mask_iou_thresh:
            return True
        if _mask_containment(det_mask, ref_mask) >= dup_containment_thresh:
            return True
        return False
    return _box_iou(det_box, ref_box) >= dup_box_iou_thresh


def _mode_defaults(mode: str) -> tuple[bool, bool, bool]:
    """Return `(use_kalman, use_vit, adaptive_fusion)` for ablation mode A-E."""
    if mode == "A":
        return False, False, False
    if mode == "B":
        return False, True, False
    if mode == "C":
        return True, False, False
    if mode == "D":
        return True, True, False
    if mode == "E":
        return True, True, True
    raise ValueError(f"Unsupported ablation_mode {mode!r}; expected one of {VALID_ABLATION_MODES}")


@dataclass
class Sam31TrackerConfig:
    """Configuration for `Sam31Tracker` matching `tracker:` and `ablation:` YAML sections."""

    ablation_mode: str = "E"
    use_kalman: bool | None = None
    use_vit: bool | None = None
    adaptive_fusion: bool | None = None

    w_iou: float = 0.40
    w_app: float = 0.35
    w_motion: float = 0.25
    sam_id_bonus: float = 0.05

    min_association_score: float = 0.30
    min_iou_gate: float = 0.10
    max_center_dist_norm: float = 1.5
    acceptance_threshold: float = 0.70
    reid_threshold: float = 0.75
    ambiguity_margin: float = 0.05
    mahalanobis_gate: float = 13.28
    continuity_frames: int = 5

    occlusion_overlap_thresh: float = 0.20
    partial_area_drop_ratio: float = 0.55
    occlusion_patience: int = 15
    lost_after: int = 3
    max_lost_frames: int = 30
    confirm_frames: int = 2
    confirm_high_conf: float = 0.55
    tentative_max_missed: int = 2
    exit_border_px: int = 15
    exit_border_frames: int = 3
    dup_mask_iou_thresh: float = 0.35
    dup_containment_thresh: float = 0.65
    dup_box_iou_thresh: float = 0.50

    min_mask_area: int = 16
    reenter_min_missed: int = 2

    def __post_init__(self) -> None:
        self.ablation_mode = str(self.ablation_mode).strip().upper()
        if self.ablation_mode not in VALID_ABLATION_MODES:
            raise ValueError(
                f"ablation_mode must be one of {VALID_ABLATION_MODES}, got {self.ablation_mode!r}"
            )
        def_kalman, def_vit, def_adapt = _mode_defaults(self.ablation_mode)
        self.use_kalman = def_kalman if self.use_kalman is None else bool(self.use_kalman)
        self.use_vit = def_vit if self.use_vit is None else bool(self.use_vit)
        self.adaptive_fusion = (
            def_adapt if self.adaptive_fusion is None else bool(self.adaptive_fusion)
        )

        float_nonneg = (
            "w_iou",
            "w_app",
            "w_motion",
            "sam_id_bonus",
            "min_association_score",
            "min_iou_gate",
            "max_center_dist_norm",
            "acceptance_threshold",
            "reid_threshold",
            "ambiguity_margin",
            "mahalanobis_gate",
            "occlusion_overlap_thresh",
            "partial_area_drop_ratio",
            "confirm_high_conf",
            "dup_mask_iou_thresh",
            "dup_containment_thresh",
            "dup_box_iou_thresh",
        )
        for name in float_nonneg:
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Sam31TrackerConfig.{name} must be finite and >= 0, got {val!r}")
            setattr(self, name, val)

        if self.mahalanobis_gate <= 0.0:
            raise ValueError("Sam31TrackerConfig.mahalanobis_gate must be > 0")
        if self.max_center_dist_norm <= 0.0:
            raise ValueError("Sam31TrackerConfig.max_center_dist_norm must be > 0")

        int_fields = (
            ("continuity_frames", 0),
            ("occlusion_patience", 0),
            ("lost_after", 1),
            ("max_lost_frames", 1),
            ("confirm_frames", 1),
            ("tentative_max_missed", 1),
            ("exit_border_px", 0),
            ("exit_border_frames", 1),
            ("min_mask_area", 1),
            ("reenter_min_missed", 1),
        )
        for name, min_val in int_fields:
            val = int(getattr(self, name))
            if val < min_val:
                raise ValueError(
                    f"Sam31TrackerConfig.{name} must be >= {min_val}, got {val!r}"
                )
            setattr(self, name, val)

        if self.max_lost_frames < self.lost_after:
            raise ValueError("max_lost_frames must be >= lost_after")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "Sam31TrackerConfig":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Sam31TrackerConfig.from_dict expects a mapping or None, got {type(data)}"
            )

        has_nested = isinstance(data.get("tracker"), Mapping) or isinstance(
            data.get("ablation"), Mapping
        )
        if has_nested:
            tracker_sec = data.get("tracker") or {}
            ablation_sec = data.get("ablation") or {}
            if not isinstance(tracker_sec, Mapping):
                raise TypeError("tracker section must be a mapping")
            if not isinstance(ablation_sec, Mapping):
                raise TypeError("ablation section must be a mapping")
            merged: dict[str, Any] = dict(tracker_sec)
            if "ablation_mode" not in merged and "default_mode" in ablation_sec:
                merged["ablation_mode"] = ablation_sec["default_mode"]
            source = merged
        else:
            source = dict(data)
            if "ablation_mode" not in source and "default_mode" in source:
                source["ablation_mode"] = source["default_mode"]

        valid_names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in source.items() if k in valid_names and v is not None}
        return cls(**kwargs)


@dataclass
class Sam31TrackObservation:
    """Emitted per-frame track observation compatible with `MultiFrameOutput`."""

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
    sam_obj_id: int | None = None
    observation_source: str = "sam31_visible"
    is_prediction_only: bool = False
    occlusion_level: str = "none"
    mahalanobis_d2: float | None = None
    age: int = 1
    missed: int = 0
    is_tentative: bool = False

    def __post_init__(self) -> None:
        if self.observation_source not in VALID_OBS_SOURCES:
            raise ValueError(
                f"observation_source must be one of {VALID_OBS_SOURCES}, got {self.observation_source!r}"
            )
        if self.occlusion_level not in VALID_OCCLUSION_LEVELS:
            raise ValueError(
                f"occlusion_level must be one of {VALID_OCCLUSION_LEVELS}, got {self.occlusion_level!r}"
            )
        if self.is_prediction_only:
            self.mask = None
            self.mask_area = 0
            self.observation_source = "kalman_prediction_only"
            self.occlusion_level = "complete"
        elif self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)
            if self.mask_area <= 0:
                self.mask_area = int(np.count_nonzero(self.mask))

    @property
    def appearance_sim(self) -> float | None:
        return self.similarity_score

    @property
    def motion_sim(self) -> float | None:
        return self.motion_score

    @property
    def iou_sim(self) -> float | None:
        return self.mask_iou_score

    @property
    def combined_score(self) -> float | None:
        return self.association_score


@dataclass
class _TrackRecord:
    """Internal mutable state for an active or lost persistent research track."""

    track_id: int
    sam_obj_id: int | None
    state: TrackingState
    kf: PersonKalmanFilter | None
    appearance: AppearanceMemory
    box: Box
    mask: np.ndarray | None
    last_mask_area: int
    confidence: float | None
    created_frame: int
    last_seen_frame: int
    age: int = 1
    hits: int = 1
    missed: int = 0
    occlusion_frames: int = 0
    border_exit_frames: int = 0
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    last_pred: KalmanPrediction | None = None


@dataclass
class _TentativeTrack:
    """Unconfirmed detection candidate awaiting confirmation."""

    temp_id: int
    sam_obj_id: int | None
    box: Box
    mask: np.ndarray | None
    mask_area: int
    feature: np.ndarray | None
    confidence: float
    hits: int = 1
    missed: int = 0
    last_frame: int = 0


@dataclass
class _ExitedTrack:
    """Archived track stored in `ExitedTrackGallery` for Stage-2 re-entry."""

    track_id: int
    last_sam_obj_id: int | None
    last_box: Box
    kf: PersonKalmanFilter | None
    appearance: AppearanceMemory
    last_mask_area: int
    created_frame: int
    exit_frame: int
    last_seen_frame: int
    exited_at_border: bool
    velocity_xy: tuple[float, float] = (0.0, 0.0)


class ExitedTrackGallery:
    """Gallery storing exited tracks keyed by persistent `track_id`."""

    def __init__(self) -> None:
        self._tracks: dict[int, _ExitedTrack] = {}

    def add(self, track: _ExitedTrack) -> None:
        self._tracks[track.track_id] = track

    def pop(self, track_id: int) -> _ExitedTrack | None:
        return self._tracks.pop(track_id, None)

    def get(self, track_id: int) -> _ExitedTrack | None:
        return self._tracks.get(track_id)

    def values(self) -> list[_ExitedTrack]:
        return list(self._tracks.values())

    def clear(self) -> None:
        self._tracks.clear()

    def __len__(self) -> int:
        return len(self._tracks)

    def __contains__(self, track_id: int) -> bool:
        return track_id in self._tracks


@dataclass(frozen=True)
class _PreparedDet:
    obs: Sam31Observation
    feature: np.ndarray | None
    max_other_overlap: float


@dataclass(frozen=True)
class _PairScore:
    iou: float
    app: float
    raw_cos: float | None
    motion: float
    d2: float | None
    score: float
    feasible: bool
    cost: float
    is_partial: bool
    noise_scale: float
    weights: tuple[float, float, float]


class Sam31Tracker:
    """Occlusion-aware multi-person tracker for SAM 3.1 + ViT-B/16 + Kalman Filter."""

    def __init__(
        self,
        config: Sam31TrackerConfig | Mapping[str, Any] | None = None,
        *,
        kalman_config: KalmanConfig | None = None,
        vit_extractor: ViTFeatureExtractor | None = None,
        vit_config: ViTFeatureConfig | None = None,
    ) -> None:
        if isinstance(config, Sam31TrackerConfig):
            self.config = config
            raw_mapping: Mapping[str, Any] | None = None
        else:
            raw_mapping = config
            self.config = Sam31TrackerConfig.from_dict(config)

        if kalman_config is not None:
            self.kalman_config = kalman_config
        elif raw_mapping is not None and isinstance(raw_mapping.get("kalman"), Mapping):
            self.kalman_config = KalmanConfig.from_dict(raw_mapping.get("kalman"))
        else:
            self.kalman_config = KalmanConfig(mahalanobis_gate=self.config.mahalanobis_gate)

        if vit_config is not None:
            self.vit_config = vit_config
        elif vit_extractor is not None:
            self.vit_config = vit_extractor.config
        elif raw_mapping is not None and isinstance(raw_mapping.get("vit"), Mapping):
            self.vit_config = ViTFeatureConfig.from_dict(raw_mapping.get("vit"))
        else:
            self.vit_config = ViTFeatureConfig()

        self.vit_extractor = vit_extractor

        self.active_tracks: dict[int, _TrackRecord] = {}
        self.lost_tracks: dict[int, _TrackRecord] = {}
        self.exited_gallery = ExitedTrackGallery()
        self.tentative_tracks: list[_TentativeTrack] = []
        self.sam_to_research_id: dict[int, int] = {}
        self.research_to_sam_id: dict[int, int] = {}

        self._next_track_id: int = 1
        self._next_temp_id: int = 1
        self._last_frame_idx: int | None = None
        self.frame_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        """Reset all per-video track state and ID mappings."""
        self.active_tracks.clear()
        self.lost_tracks.clear()
        self.exited_gallery.clear()
        self.tentative_tracks.clear()
        self.sam_to_research_id.clear()
        self.research_to_sam_id.clear()
        self._next_track_id = 1
        self._next_temp_id = 1
        self._last_frame_idx = None
        self.frame_shape = None

    @property
    def active_track_ids(self) -> list[int]:
        return sorted(self.active_tracks.keys())

    @property
    def total_assigned_ids(self) -> int:
        return self._next_track_id - 1

    def get_track(self, track_id: int) -> _TrackRecord | _ExitedTrack | None:
        if track_id in self.active_tracks:
            return self.active_tracks[track_id]
        if track_id in self.lost_tracks:
            return self.lost_tracks[track_id]
        return self.exited_gallery.get(track_id)

    def _allocate_track_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def _bind_sam_id(self, research_id: int, sam_obj_id: int | None) -> None:
        """Maintain 1-to-1 consistency between `sam_to_research_id` and `research_to_sam_id`."""
        old_sam = self.research_to_sam_id.pop(research_id, None)
        if old_sam is not None and self.sam_to_research_id.get(old_sam) == research_id:
            self.sam_to_research_id.pop(old_sam, None)

        if sam_obj_id is None:
            return

        sid = int(sam_obj_id)
        old_research = self.sam_to_research_id.get(sid)
        if old_research is not None and old_research != research_id:
            self.research_to_sam_id.pop(old_research, None)
            if old_research in self.active_tracks:
                self.active_tracks[old_research].sam_obj_id = None
            if old_research in self.lost_tracks:
                self.lost_tracks[old_research].sam_obj_id = None

        self.sam_to_research_id[sid] = research_id
        self.research_to_sam_id[research_id] = sid

    def _unbind_research_id(self, research_id: int) -> None:
        old_sam = self.research_to_sam_id.pop(research_id, None)
        if old_sam is not None and self.sam_to_research_id.get(old_sam) == research_id:
            self.sam_to_research_id.pop(old_sam, None)

    def _infer_frame_shape(
        self,
        observations: Sequence[Sam31Observation],
        bgr_frame: np.ndarray | None,
        frame_shape: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        if frame_shape is not None:
            self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
            return self.frame_shape
        if bgr_frame is not None and bgr_frame.ndim >= 2:
            self.frame_shape = (int(bgr_frame.shape[0]), int(bgr_frame.shape[1]))
            return self.frame_shape
        for obs in observations:
            if obs.mask is not None and obs.mask.ndim >= 2:
                self.frame_shape = (int(obs.mask.shape[0]), int(obs.mask.shape[1]))
                return self.frame_shape
        return self.frame_shape

    def _filter_valid_observations(
        self,
        observations: Sequence[Sam31Observation],
        embeddings: Sequence[np.ndarray | None] | None,
    ) -> list[tuple[Sam31Observation, np.ndarray | None]]:
        if embeddings is not None and len(embeddings) != len(observations):
            raise ValueError(
                f"Length of embeddings ({len(embeddings)}) must match observations ({len(observations)})"
            )
        valid: list[tuple[Sam31Observation, np.ndarray | None]] = []
        for idx, obs in enumerate(observations):
            x1, y1, x2, y2 = obs.box
            if x2 <= x1 or y2 <= y1:
                continue
            area = (
                int(np.count_nonzero(obs.mask))
                if obs.mask is not None
                else int(obs.mask_area)
            )
            if area < self.config.min_mask_area:
                continue
            emb = unit_vector_768(embeddings[idx]) if embeddings is not None else None
            valid.append((obs, emb))
        return valid

    def _deduplicate_observations(
        self,
        items: list[tuple[Sam31Observation, np.ndarray | None]],
    ) -> list[tuple[Sam31Observation, np.ndarray | None]]:
        active_sam_ids = {
            sid
            for sid, tid in self.sam_to_research_id.items()
            if tid in self.active_tracks
        }
        ordered = sorted(
            items,
            key=lambda pair: (
                0 if int(pair[0].sam_obj_id) in active_sam_ids else 1,
                -float(pair[0].confidence),
                -int(pair[0].mask_area),
                int(pair[0].sam_obj_id),
            ),
        )
        kept: list[tuple[Sam31Observation, np.ndarray | None]] = []
        cfg = self.config
        for obs, emb in ordered:
            obs_tid = self.sam_to_research_id.get(int(obs.sam_obj_id))
            is_dup = False
            for ref_obs, _ in kept:
                ref_tid = self.sam_to_research_id.get(int(ref_obs.sam_obj_id))
                if (
                    obs_tid is not None
                    and ref_tid is not None
                    and obs_tid != ref_tid
                    and obs_tid in self.active_tracks
                    and ref_tid in self.active_tracks
                ):
                    if _has_mask(obs.mask) and _has_mask(ref_obs.mask):
                        if _mask_iou(obs.mask, ref_obs.mask) >= 0.75:
                            is_dup = True
                            break
                    continue
                if _is_duplicate_detection(
                    obs.box,
                    obs.mask,
                    ref_obs.box,
                    ref_obs.mask,
                    cfg.dup_mask_iou_thresh,
                    cfg.dup_containment_thresh,
                    cfg.dup_box_iou_thresh,
                ):
                    is_dup = True
                    break
            if not is_dup:
                kept.append((obs, emb))
        return kept

    def _prepare_detections(
        self,
        observations: Sequence[Sam31Observation],
        *,
        bgr_frame: np.ndarray | None,
        embeddings: Sequence[np.ndarray | None] | None,
    ) -> list[_PreparedDet]:
        valid = self._filter_valid_observations(observations, embeddings)
        dedup = self._deduplicate_observations(valid)
        if not dedup:
            return []

        if not self.config.use_vit:
            features: list[np.ndarray | None] = [None] * len(dedup)
        elif embeddings is not None:
            features = [emb for _, emb in dedup]
        elif self.vit_extractor is not None and bgr_frame is not None:
            items = [(obs.box, obs.mask) for obs, _ in dedup]
            raw_feats = self.vit_extractor.extract_batch(bgr_frame, items)
            features = [unit_vector_768(f) for f in raw_feats]
        else:
            features = [None] * len(dedup)

        n = len(dedup)
        overlaps: list[float] = [0.0] * n
        for i in range(n):
            obs_i = dedup[i][0]
            max_ov = 0.0
            for j in range(n):
                if i == j:
                    continue
                obs_j = dedup[j][0]
                b_iou = _box_iou(obs_i.box, obs_j.box)
                m_iou = (
                    _mask_iou(obs_i.mask, obs_j.mask)
                    if (_has_mask(obs_i.mask) and _has_mask(obs_j.mask))
                    else 0.0
                )
                m_cont = (
                    _mask_containment(obs_i.mask, obs_j.mask)
                    if (_has_mask(obs_i.mask) and _has_mask(obs_j.mask))
                    else 0.0
                )
                ov = max(b_iou, m_iou, m_cont)
                if ov > max_ov:
                    max_ov = ov
            overlaps[i] = max_ov

        return [
            _PreparedDet(obs=obs, feature=feat, max_other_overlap=ov)
            for (obs, _), feat, ov in zip(dedup, features, overlaps)
        ]

    def _create_track_record(
        self,
        frame_idx: int,
        det: _PreparedDet,
        *,
        initial_state: TrackingState = TrackingState.NEW,
        extra_feature: np.ndarray | None = None,
    ) -> _TrackRecord:
        tid = self._allocate_track_id()
        obs = det.obs
        kf = (
            PersonKalmanFilter(obs.box, config=self.kalman_config, initial_frame=frame_idx)
            if self.config.use_kalman
            else None
        )
        memory = AppearanceMemory(self.vit_config)
        if self.config.use_vit:
            if extra_feature is not None:
                memory.update(
                    extra_feature,
                    confidence=obs.confidence,
                    mask_area=obs.mask_area,
                    max_overlap_iou=det.max_other_overlap,
                    is_partial=False,
                    is_predicted_only=False,
                )
            memory.update(
                det.feature,
                confidence=obs.confidence,
                mask_area=obs.mask_area,
                max_overlap_iou=det.max_other_overlap,
                is_partial=det.max_other_overlap >= self.config.occlusion_overlap_thresh,
                is_predicted_only=False,
            )

        sid = int(obs.sam_obj_id)
        self._bind_sam_id(tid, sid)
        record = _TrackRecord(
            track_id=tid,
            sam_obj_id=sid,
            state=initial_state,
            kf=kf,
            appearance=memory,
            box=obs.box,
            mask=obs.mask,
            last_mask_area=int(obs.mask_area),
            confidence=float(obs.confidence),
            created_frame=frame_idx,
            last_seen_frame=frame_idx,
            age=1,
            hits=1,
            missed=0,
            occlusion_frames=0,
            border_exit_frames=0,
            velocity_xy=(0.0, 0.0),
        )
        self.active_tracks[tid] = record
        return record

    def _archive_to_exited(
        self,
        track: _TrackRecord,
        frame_idx: int,
        *,
        exited_at_border: bool,
        keep_sam_mapping: bool = False,
    ) -> None:
        track.state = TrackingState.EXITED
        track.mask = None
        if not keep_sam_mapping:
            self._unbind_research_id(track.track_id)
        vx, vy = self._track_velocity(track)
        self.exited_gallery.add(
            _ExitedTrack(
                track_id=track.track_id,
                last_sam_obj_id=track.sam_obj_id,
                last_box=track.box,
                kf=track.kf,
                appearance=track.appearance,
                last_mask_area=track.last_mask_area,
                created_frame=track.created_frame,
                exit_frame=frame_idx,
                last_seen_frame=track.last_seen_frame,
                exited_at_border=exited_at_border,
                velocity_xy=(vx, vy),
            )
        )

    def _track_velocity(self, track: _TrackRecord) -> tuple[float, float]:
        if track.kf is not None:
            return float(track.kf.state[4]), float(track.kf.state[5])
        return track.velocity_xy

    def _predict_box_no_kalman(
        self,
        track: _TrackRecord,
        dt: float,
        frame_shape: tuple[int, int] | None,
    ) -> Box:
        cx, cy = _box_center(track.box)
        w = max(2.0, float(track.box[2] - track.box[0]))
        h = max(2.0, float(track.box[3] - track.box[1]))
        vx, vy = track.velocity_xy
        pred_cx = cx + vx * dt
        pred_cy = cy + vy * dt
        return cxcywh_to_box(
            np.array([pred_cx, pred_cy, w, h], dtype=np.float64),
            frame_shape=frame_shape,
        )

    def _estimate_occlusion_reliability(
        self,
        track: _TrackRecord,
        det: _PreparedDet,
    ) -> tuple[float, bool]:
        """Compute observation reliability `o_i in [0, 1]` and `is_partial` flag."""
        cfg = self.config
        overlap = det.max_other_overlap
        if overlap >= cfg.occlusion_overlap_thresh:
            r_overlap = max(0.15, 1.0 - overlap)
        else:
            r_overlap = 1.0

        baseline = (
            track.appearance.baseline_area
            if track.appearance.baseline_area is not None
            else float(track.last_mask_area)
        )
        if baseline > 0.0 and cfg.partial_area_drop_ratio > 0.0:
            area_ratio = float(det.obs.mask_area) / baseline
            if area_ratio < cfg.partial_area_drop_ratio:
                r_area = max(0.15, area_ratio / cfg.partial_area_drop_ratio)
            else:
                r_area = 1.0
        else:
            r_area = 1.0

        min_conf = self.vit_config.min_update_confidence
        if min_conf > 0.0 and det.obs.confidence < min_conf:
            r_conf = max(0.15, float(det.obs.confidence) / min_conf)
        else:
            r_conf = 1.0

        reliability = min(r_overlap, r_area, r_conf)
        is_partial = reliability < 1.0
        return float(reliability), bool(is_partial)

    def _compute_fusion_weights(
        self,
        reliability: float,
        *,
        has_appearance: bool,
    ) -> tuple[float, float, float]:
        """Compute normalized `(w_iou, w_app, w_motion)` according to ablation mode."""
        cfg = self.config
        w_i = cfg.w_iou
        w_a = cfg.w_app if (cfg.use_vit and has_appearance) else 0.0
        w_m = cfg.w_motion if cfg.use_kalman else 0.0

        if cfg.adaptive_fusion and cfg.use_kalman and reliability < 1.0:
            # Reduce unreliable mask/appearance weights and shift weight to Kalman motion.
            w_i_mod = w_i * (0.5 + 0.5 * reliability)
            w_a_mod = w_a * reliability
            w_m_mod = w_m + (w_i - w_i_mod) + (w_a - w_a_mod)
            w_i, w_a, w_m = w_i_mod, w_a_mod, w_m_mod

        total = w_i + w_a + w_m
        if total <= 0.0:
            return (1.0, 0.0, 0.0)
        return (w_i / total, w_a / total, w_m / total)

    def _score_stage1_pair(
        self,
        track: _TrackRecord,
        pred_box: Box,
        det: _PreparedDet,
    ) -> _PairScore:
        cfg = self.config
        obs = det.obs

        # When OCCLUDED with no visible mask, compare det against predicted box.
        track_mask = None if track.state == TrackingState.OCCLUDED else track.mask
        iou_ij = _compute_mask_or_box_iou(track_mask, pred_box, obs.mask, obs.box)
        if track_mask is not None and _has_mask(obs.mask):
            pred_box_iou = _box_iou(pred_box, obs.box)
            if pred_box_iou >= 0.50 and (0.5 * pred_box_iou) > iou_ij:
                iou_ij = 0.5 * pred_box_iou

        if cfg.use_vit and det.feature is not None:
            raw_cos = track.appearance.similarity(det.feature)
            app_ij = max(0.0, raw_cos) if raw_cos is not None else 0.0
        else:
            raw_cos = None
            app_ij = 0.0

        reliability, is_partial = self._estimate_occlusion_reliability(track, det)
        noise_scale = (
            self.kalman_config.partial_meas_noise_scale
            if (cfg.adaptive_fusion and is_partial)
            else 1.0
        )

        if cfg.use_kalman:
            assert track.kf is not None
            gate_scale = (
                2.5
                if (cfg.adaptive_fusion and is_partial and iou_ij >= cfg.min_iou_gate)
                else 1.0
            )
            _, d2, _ = track.kf.motion_score(
                obs.box,
                noise_scale=noise_scale,
                gate_scale=gate_scale,
            )
            motion_ok = d2 <= (cfg.mahalanobis_gate * gate_scale)
            # 4-DOF chi-square calibrated motion affinity so feasible partial-occlusion
            # matches do not collapse under exp(-0.5 * d2) when w_motion increases.
            mot_ij = float(math.exp(-d2 / (8.0 * gate_scale)))
        else:
            d2 = None
            mot_ij = 0.0
            dist_norm = _normalized_center_dist(pred_box, obs.box)
            motion_ok = (iou_ij >= cfg.min_iou_gate) or (
                dist_norm <= cfg.max_center_dist_norm
            )

        weights = self._compute_fusion_weights(
            reliability,
            has_appearance=(raw_cos is not None),
        )
        w_i, w_a, w_m = weights
        base_score = w_i * iou_ij + w_a * app_ij + w_m * mot_ij

        spatial_or_app_ok = (
            (iou_ij >= cfg.min_iou_gate)
            or (raw_cos is not None and raw_cos >= cfg.acceptance_threshold)
            or (
                track.state == TrackingState.OCCLUDED
                and cfg.use_kalman
                and motion_ok
                and mot_ij >= 0.5
            )
        )
        eff_min_score = (
            cfg.min_association_score * max(0.40, reliability)
            if (cfg.adaptive_fusion and is_partial)
            else cfg.min_association_score
        )
        sam_match = (
            track.sam_obj_id is not None
            and obs.sam_obj_id == track.sam_obj_id
            and (raw_cos is None or raw_cos >= 0.40)
        )
        bonus = cfg.sam_id_bonus if sam_match else 0.0
        candidate_score = base_score + bonus
        feasible = bool(
            motion_ok
            and spatial_or_app_ok
            and candidate_score >= eff_min_score
        )

        if feasible:
            score = candidate_score
            cost = 1.0 - score
        else:
            score = base_score
            cost = INFEASIBLE_COST

        return _PairScore(
            iou=float(iou_ij),
            app=float(app_ij),
            raw_cos=raw_cos,
            motion=float(mot_ij),
            d2=d2,
            score=float(score),
            feasible=feasible,
            cost=float(cost),
            is_partial=is_partial,
            noise_scale=float(noise_scale),
            weights=weights,
        )

    def _is_border_exit(
        self,
        track: _TrackRecord,
        pred_box: Box,
        frame_shape: tuple[int, int] | None,
    ) -> bool:
        if frame_shape is None:
            return False
        h, w = frame_shape
        b = self.config.exit_border_px
        vx, vy = self._track_velocity(track)
        x1, y1, x2, y2 = pred_box
        tx1, ty1, tx2, ty2 = track.box
        near_left = min(x1, tx1) <= b and vx < -1e-3
        near_right = max(x2, tx2) >= (w - b) and vx > 1e-3
        near_top = min(y1, ty1) <= b and vy < -1e-3
        near_bottom = max(y2, ty2) >= (h - b) and vy > 1e-3
        return bool(near_left or near_right or near_top or near_bottom)

    def _emit_visible_obs(
        self,
        track: _TrackRecord,
        obs: Sam31Observation,
        *,
        occlusion_level: str,
        similarity_score: float | None = None,
        second_best_similarity: float | None = None,
        mask_iou_score: float | None = None,
        motion_score: float | None = None,
        association_score: float | None = None,
        mahalanobis_d2: float | None = None,
    ) -> Sam31TrackObservation:
        return Sam31TrackObservation(
            track_id=track.track_id,
            state=track.state,
            box=obs.box,
            mask=obs.mask,
            mask_area=int(obs.mask_area),
            confidence=float(obs.confidence),
            similarity_score=similarity_score,
            second_best_similarity=second_best_similarity,
            mask_iou_score=mask_iou_score,
            motion_score=motion_score,
            association_score=association_score,
            sam_obj_id=int(obs.sam_obj_id),
            observation_source="sam31_visible",
            is_prediction_only=False,
            occlusion_level=occlusion_level,
            mahalanobis_d2=mahalanobis_d2,
            age=track.age,
            missed=track.missed,
            is_tentative=False,
        )

    def _step_mode_a(
        self,
        frame_idx: int,
        observations: Sequence[Sam31Observation],
    ) -> list[Sam31TrackObservation]:
        """Native SAM 3.1 baseline: 1:1 `sam_obj_id` -> persistent research ID."""
        # Keep highest-confidence observation if SAM emits duplicate sam_obj_id in one frame.
        by_sam_id: dict[int, Sam31Observation] = {}
        for obs in observations:
            x1, y1, x2, y2 = obs.box
            if x2 <= x1 or y2 <= y1 or obs.mask_area < self.config.min_mask_area:
                continue
            sid = int(obs.sam_obj_id)
            prev = by_sam_id.get(sid)
            if prev is None or obs.confidence > prev.confidence:
                by_sam_id[sid] = obs

        emitted: list[Sam31TrackObservation] = []
        seen_tids: set[int] = set()

        for sid in sorted(by_sam_id):
            obs = by_sam_id[sid]
            if sid in self.sam_to_research_id:
                tid = self.sam_to_research_id[sid]
                if tid in self.active_tracks:
                    track = self.active_tracks[tid]
                    prev_missed = track.missed
                    track.age += 1
                    track.state = (
                        TrackingState.REENTERED
                        if prev_missed >= self.config.reenter_min_missed
                        else TrackingState.TRACKED
                    )
                elif tid in self.lost_tracks:
                    track = self.lost_tracks.pop(tid)
                    prev_missed = track.missed
                    track.age += 1
                    track.state = (
                        TrackingState.REENTERED
                        if prev_missed >= self.config.reenter_min_missed
                        else TrackingState.TRACKED
                    )
                    self.active_tracks[tid] = track
                else:
                    ex = self.exited_gallery.pop(tid)
                    assert ex is not None
                    track = _TrackRecord(
                        track_id=tid,
                        sam_obj_id=sid,
                        state=TrackingState.REENTERED,
                        kf=None,
                        appearance=ex.appearance,
                        box=obs.box,
                        mask=obs.mask,
                        last_mask_area=int(obs.mask_area),
                        confidence=float(obs.confidence),
                        created_frame=ex.created_frame,
                        last_seen_frame=frame_idx,
                        age=max(1, frame_idx - ex.created_frame + 1),
                    )
                    self.active_tracks[tid] = track
            else:
                tid = self._allocate_track_id()
                self._bind_sam_id(tid, sid)
                track = _TrackRecord(
                    track_id=tid,
                    sam_obj_id=sid,
                    state=TrackingState.NEW,
                    kf=None,
                    appearance=AppearanceMemory(self.vit_config),
                    box=obs.box,
                    mask=obs.mask,
                    last_mask_area=int(obs.mask_area),
                    confidence=float(obs.confidence),
                    created_frame=frame_idx,
                    last_seen_frame=frame_idx,
                )
                self.active_tracks[tid] = track

            track.box = obs.box
            track.mask = obs.mask
            track.last_mask_area = int(obs.mask_area)
            track.confidence = float(obs.confidence)
            track.missed = 0
            track.hits += 1
            track.last_seen_frame = frame_idx
            seen_tids.add(track.track_id)
            emitted.append(self._emit_visible_obs(track, obs, occlusion_level="none"))

        for tid in sorted(list(self.active_tracks.keys())):
            if tid in seen_tids:
                continue
            track = self.active_tracks[tid]
            track.missed += 1
            track.age += 1
            track.mask = None
            if track.missed >= self.config.max_lost_frames:
                self.active_tracks.pop(tid)
                self._archive_to_exited(
                    track, frame_idx, exited_at_border=False, keep_sam_mapping=True
                )
            elif track.missed >= self.config.lost_after:
                track.state = TrackingState.LOST
                self.active_tracks.pop(tid)
                self.lost_tracks[tid] = track

        for tid in sorted(list(self.lost_tracks.keys())):
            if tid in seen_tids:
                continue
            track = self.lost_tracks[tid]
            track.missed += 1
            track.age += 1
            if track.missed >= self.config.max_lost_frames:
                self.lost_tracks.pop(tid)
                self._archive_to_exited(
                    track, frame_idx, exited_at_border=False, keep_sam_mapping=True
                )

        emitted.sort(key=lambda o: o.track_id)
        return emitted

    def _update_tentative_tracks(
        self,
        frame_idx: int,
        remaining_dets: list[_PreparedDet],
        emitted: list[Sam31TrackObservation],
    ) -> None:
        cfg = self.config
        n_tent = len(self.tentative_tracks)
        n_dets = len(remaining_dets)
        matched_tent_to_det: dict[int, int] = {}

        if n_tent > 0 and n_dets > 0:
            cost = np.full((n_tent, n_dets), INFEASIBLE_COST, dtype=np.float64)
            for i, tent in enumerate(self.tentative_tracks):
                for j, det in enumerate(remaining_dets):
                    iou = _compute_mask_or_box_iou(
                        tent.mask, tent.box, det.obs.mask, det.obs.box
                    )
                    raw_cos = (
                        cosine_similarity(tent.feature, det.feature)
                        if (cfg.use_vit and tent.feature is not None and det.feature is not None)
                        else None
                    )
                    if iou >= 0.30 or (
                        raw_cos is not None and raw_cos >= cfg.acceptance_threshold
                    ):
                        sim = max(iou, max(0.0, raw_cos) if raw_cos is not None else 0.0)
                        cost[i, j] = 1.0 - sim
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r, c] < MAX_VALID_COST:
                    matched_tent_to_det[r] = c

        matched_det_indices = set(matched_tent_to_det.values())
        promoted_indices: set[int] = set()

        for i, j in matched_tent_to_det.items():
            tent = self.tentative_tracks[i]
            det = remaining_dets[j]
            obs = det.obs
            prev_feature = tent.feature
            tent.hits += 1
            tent.missed = 0
            tent.sam_obj_id = int(obs.sam_obj_id)
            tent.box = obs.box
            tent.mask = obs.mask
            tent.mask_area = int(obs.mask_area)
            if det.feature is not None:
                tent.feature = det.feature
            tent.confidence = float(obs.confidence)
            tent.last_frame = frame_idx

            if obs.confidence >= cfg.confirm_high_conf or tent.hits >= cfg.confirm_frames:
                track = self._create_track_record(
                    frame_idx,
                    det,
                    initial_state=TrackingState.NEW,
                    extra_feature=prev_feature,
                )
                emitted.append(self._emit_visible_obs(track, obs, occlusion_level="none"))
                promoted_indices.add(i)

        next_tentative: list[_TentativeTrack] = []
        for i, tent in enumerate(self.tentative_tracks):
            if i in promoted_indices:
                continue
            if i not in matched_tent_to_det:
                tent.missed += 1
                if tent.missed >= cfg.tentative_max_missed:
                    continue
            next_tentative.append(tent)

        for j, det in enumerate(remaining_dets):
            if j in matched_det_indices:
                continue
            obs = det.obs
            if obs.confidence >= cfg.confirm_high_conf or cfg.confirm_frames <= 1:
                track = self._create_track_record(
                    frame_idx, det, initial_state=TrackingState.NEW
                )
                emitted.append(self._emit_visible_obs(track, obs, occlusion_level="none"))
            else:
                next_tentative.append(
                    _TentativeTrack(
                        temp_id=self._next_temp_id,
                        sam_obj_id=int(obs.sam_obj_id),
                        box=obs.box,
                        mask=obs.mask,
                        mask_area=int(obs.mask_area),
                        feature=det.feature,
                        confidence=float(obs.confidence),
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
        observations: Sequence[Sam31Observation],
        *,
        bgr_frame: np.ndarray | None = None,
        embeddings: Sequence[np.ndarray | None] | None = None,
        dt: float = 1.0,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[Sam31TrackObservation]:
        """Advance tracking by one chronological frame and emit `Sam31TrackObservation`s."""
        step_frame = int(frame_idx)
        if self._last_frame_idx is not None and step_frame <= self._last_frame_idx:
            raise ValueError(
                f"Sam31Tracker.step requires strictly increasing frame_idx > "
                f"{self._last_frame_idx}, got {step_frame}"
            )
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")

        self._last_frame_idx = step_frame
        resolved_shape = self._infer_frame_shape(observations, bgr_frame, frame_shape)

        if self.config.ablation_mode == "A":
            return self._step_mode_a(step_frame, observations)

        cfg = self.config
        dets = self._prepare_detections(
            observations,
            bgr_frame=bgr_frame,
            embeddings=embeddings,
        )

        # ---- Step 1: Kalman Predict (once per active/LOST track before association) ----
        active_ids = sorted(self.active_tracks.keys())
        lost_ids = sorted(self.lost_tracks.keys())
        pred_boxes: dict[int, Box] = {}

        for tid in active_ids:
            track = self.active_tracks[tid]
            track.age += 1
            if cfg.use_kalman:
                assert track.kf is not None
                pred = track.kf.predict(step_frame, dt=dt_val)
                track.last_pred = pred
                pred_boxes[tid] = cxcywh_to_box(pred.state[:4], frame_shape=resolved_shape)
            else:
                pred_boxes[tid] = self._predict_box_no_kalman(track, dt_val, resolved_shape)

        for tid in lost_ids:
            track = self.lost_tracks[tid]
            track.age += 1
            if cfg.use_kalman:
                assert track.kf is not None
                pred = track.kf.predict(step_frame, dt=dt_val)
                track.last_pred = pred
                pred_boxes[tid] = cxcywh_to_box(pred.state[:4], frame_shape=resolved_shape)
            else:
                pred_boxes[tid] = self._predict_box_no_kalman(track, dt_val, resolved_shape)

        # ---- Step 2: Stage-1 Active Association (Hungarian) ----
        n_active = len(active_ids)
        n_dets = len(dets)
        s1_pairs: list[tuple[int, int]] = []
        s1_scores: list[list[_PairScore]] = []

        if n_active > 0 and n_dets > 0:
            cost = np.full((n_active, n_dets), INFEASIBLE_COST, dtype=np.float64)
            for i, tid in enumerate(active_ids):
                track = self.active_tracks[tid]
                pbox = pred_boxes[tid]
                row_scores: list[_PairScore] = []
                for j, det in enumerate(dets):
                    ps = self._score_stage1_pair(track, pbox, det)
                    row_scores.append(ps)
                    cost[i, j] = ps.cost
                s1_scores.append(row_scores)

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                if cost[r, c] < MAX_VALID_COST:
                    s1_pairs.append((r, c))

        matched_active_ids: set[int] = set()
        matched_det_indices: set[int] = set()
        emitted: list[Sam31TrackObservation] = []

        for i, j in s1_pairs:
            tid = active_ids[i]
            track = self.active_tracks[tid]
            det = dets[j]
            obs = det.obs
            ps = s1_scores[i][j]

            matched_active_ids.add(tid)
            matched_det_indices.add(j)

            cos_scores = sorted(
                (s.raw_cos for s in s1_scores[i] if s.raw_cos is not None),
                reverse=True,
            )
            second_best_cos = cos_scores[1] if len(cos_scores) > 1 else None

            if cfg.use_kalman:
                assert track.kf is not None
                track.kf.update(step_frame, obs.box, noise_scale=ps.noise_scale)
            else:
                old_cx, old_cy = _box_center(track.box)
                new_cx, new_cy = _box_center(obs.box)
                track.velocity_xy = ((new_cx - old_cx) / dt_val, (new_cy - old_cy) / dt_val)

            if cfg.use_vit:
                track.appearance.update(
                    det.feature,
                    confidence=obs.confidence,
                    mask_area=obs.mask_area,
                    max_overlap_iou=det.max_other_overlap,
                    is_partial=ps.is_partial,
                    is_predicted_only=False,
                )

            self._bind_sam_id(tid, int(obs.sam_obj_id))
            track.sam_obj_id = int(obs.sam_obj_id)
            prev_missed = track.missed
            track.box = obs.box
            track.mask = obs.mask
            track.last_mask_area = int(obs.mask_area)
            track.confidence = float(obs.confidence)
            track.missed = 0
            track.hits += 1
            track.occlusion_frames = 0
            track.border_exit_frames = 0
            track.last_seen_frame = step_frame
            track.state = (
                TrackingState.REENTERED
                if prev_missed >= cfg.reenter_min_missed
                else TrackingState.TRACKED
            )
            occ_level = "partial" if ps.is_partial else "none"
            emitted.append(
                self._emit_visible_obs(
                    track,
                    obs,
                    occlusion_level=occ_level,
                    similarity_score=ps.raw_cos,
                    second_best_similarity=second_best_cos,
                    mask_iou_score=ps.iou,
                    motion_score=ps.motion if cfg.use_kalman else None,
                    association_score=ps.score,
                    mahalanobis_d2=ps.d2,
                )
            )

        # Suppress unmatched detections that duplicate Stage-1 matched tracks
        matched_tracks_list = [self.active_tracks[tid] for tid in matched_active_ids]
        post_s1_det_indices: list[int] = []
        for j in range(n_dets):
            if j in matched_det_indices:
                continue
            det = dets[j]
            if any(
                _is_duplicate_detection(
                    det.obs.box,
                    det.obs.mask,
                    ref.box,
                    ref.mask,
                    cfg.dup_mask_iou_thresh,
                    cfg.dup_containment_thresh,
                    cfg.dup_box_iou_thresh,
                )
                for ref in matched_tracks_list
            ):
                continue
            post_s1_det_indices.append(j)

        # ---- Step 3: Stage-2 Identity Recovery (LOST + ExitedTrackGallery) ----
        stage2_candidates: list[tuple[str, int, Any, Box, int]] = []
        for tid in lost_ids:
            t_rec = self.lost_tracks[tid]
            stage2_candidates.append(("lost", tid, t_rec, pred_boxes[tid], t_rec.missed))
        for ex in self.exited_gallery.values():
            gap = max(1, step_frame - ex.last_seen_frame)
            stage2_candidates.append(("exited", ex.track_id, ex, ex.last_box, gap))

        n_cands = len(stage2_candidates)
        n_s2_dets = len(post_s1_det_indices)
        matched_lost_ids: set[int] = set()
        s2_matched_orig_det_indices: set[int] = set()

        if n_cands > 0 and n_s2_dets > 0:
            raw_cos_mat: list[list[float | None]] = [
                [None] * n_s2_dets for _ in range(n_cands)
            ]
            mot_mat = np.zeros((n_cands, n_s2_dets), dtype=np.float64)
            d2_mat: list[list[float | None]] = [[None] * n_s2_dets for _ in range(n_cands)]
            motion_ok_mat = np.zeros((n_cands, n_s2_dets), dtype=bool)
            iou_mat = np.zeros((n_cands, n_s2_dets), dtype=np.float64)

            for i, (kind, _, cand_obj, cand_box, missed_gap) in enumerate(stage2_candidates):
                short_gap = missed_gap <= cfg.continuity_frames
                for j_local, orig_j in enumerate(post_s1_det_indices):
                    det = dets[orig_j]
                    obs = det.obs
                    iou_mat[i, j_local] = _box_iou(cand_box, obs.box)

                    if cfg.use_vit and det.feature is not None:
                        raw_cos_mat[i][j_local] = cand_obj.appearance.similarity(det.feature)

                    if cfg.use_kalman and kind == "lost" and cand_obj.kf is not None:
                        mot_val, d2_val, _ = cand_obj.kf.motion_score(obs.box)
                        mot_mat[i, j_local] = mot_val
                        d2_mat[i][j_local] = d2_val
                        # Relax/disable hard Mahalanobis gate after continuity_frames
                        motion_ok_mat[i, j_local] = (
                            (d2_val <= cfg.mahalanobis_gate) if short_gap else True
                        )
                    elif not cfg.use_kalman and kind == "lost":
                        dist_norm = _normalized_center_dist(cand_box, obs.box)
                        motion_ok_mat[i, j_local] = (
                            dist_norm <= cfg.max_center_dist_norm * (1.0 + 0.25 * missed_gap)
                            if short_gap
                            else True
                        )
                    else:
                        # Exited gallery: long-gap appearance recovery (motion gate relaxed)
                        motion_ok_mat[i, j_local] = True

            # Ambiguity margin check per detection across feasible candidates
            det_clear = [False] * n_s2_dets
            det_second_best: list[float | None] = [None] * n_s2_dets
            if cfg.use_vit:
                for j_local in range(n_s2_dets):
                    feasible_cos = sorted(
                        (
                            raw_cos_mat[i][j_local]
                            for i in range(n_cands)
                            if motion_ok_mat[i, j_local]
                            and raw_cos_mat[i][j_local] is not None
                        ),
                        reverse=True,
                    )
                    if not feasible_cos:
                        continue
                    best_cos = feasible_cos[0]
                    second_cos = feasible_cos[1] if len(feasible_cos) > 1 else None
                    det_second_best[j_local] = second_cos
                    if second_cos is None or (best_cos - second_cos) >= cfg.ambiguity_margin:
                        det_clear[j_local] = True

            s2_cost = np.full((n_cands, n_s2_dets), INFEASIBLE_COST, dtype=np.float64)
            s2_score_mat = np.zeros((n_cands, n_s2_dets), dtype=np.float64)
            for i, (kind, _, _, _, missed_gap) in enumerate(stage2_candidates):
                short_gap = missed_gap <= cfg.continuity_frames
                for j_local in range(n_s2_dets):
                    raw_cos = raw_cos_mat[i][j_local]
                    mot_val = float(mot_mat[i, j_local])
                    iou_val = float(iou_mat[i, j_local])
                    if cfg.use_vit:
                        app_val = max(0.0, raw_cos) if raw_cos is not None else 0.0
                        score = (
                            0.75 * app_val + 0.25 * mot_val
                            if (cfg.use_kalman and kind == "lost" and short_gap)
                            else app_val
                        )
                        feasible = bool(
                            motion_ok_mat[i, j_local]
                            and det_clear[j_local]
                            and raw_cos is not None
                            and raw_cos >= cfg.reid_threshold
                        )
                    else:
                        # Mode C (no ViT): only short-gap LOST recovery via Kalman gate + motion/IoU
                        score = 0.5 * mot_val + 0.5 * iou_val
                        feasible = bool(
                            kind == "lost"
                            and short_gap
                            and motion_ok_mat[i, j_local]
                            and (iou_val >= cfg.min_iou_gate or mot_val >= 0.50)
                        )
                    s2_score_mat[i, j_local] = score
                    if feasible:
                        s2_cost[i, j_local] = 1.0 - score

            r_ind, c_ind = linear_sum_assignment(s2_cost)
            for i, j_local in zip(r_ind.tolist(), c_ind.tolist()):
                if s2_cost[i, j_local] >= MAX_VALID_COST:
                    continue
                kind, tid, cand_obj, _, missed_gap = stage2_candidates[i]
                orig_j = post_s1_det_indices[j_local]
                det = dets[orig_j]
                obs = det.obs
                s2_matched_orig_det_indices.add(orig_j)

                rel, is_partial = self._estimate_occlusion_reliability(
                    cand_obj if kind == "lost" else _TrackRecord(
                        track_id=tid,
                        sam_obj_id=cand_obj.last_sam_obj_id,
                        state=TrackingState.EXITED,
                        kf=cand_obj.kf,
                        appearance=cand_obj.appearance,
                        box=cand_obj.last_box,
                        mask=None,
                        last_mask_area=cand_obj.last_mask_area,
                        confidence=None,
                        created_frame=cand_obj.created_frame,
                        last_seen_frame=cand_obj.last_seen_frame,
                    ),
                    det,
                )
                del rel

                if kind == "lost":
                    matched_lost_ids.add(tid)
                    track = self.lost_tracks.pop(tid)
                    short_gap = missed_gap <= cfg.continuity_frames
                    d2_val = d2_mat[i][j_local]
                    if cfg.use_kalman:
                        assert track.kf is not None
                        if short_gap and d2_val is not None and d2_val <= cfg.mahalanobis_gate:
                            noise_scale = (
                                self.kalman_config.partial_meas_noise_scale
                                if (cfg.adaptive_fusion and is_partial)
                                else 1.0
                            )
                            track.kf.update(step_frame, obs.box, noise_scale=noise_scale)
                        else:
                            track.kf.reset_state(step_frame, obs.box)
                    else:
                        track.velocity_xy = (0.0, 0.0)
                else:
                    ex = self.exited_gallery.pop(tid)
                    assert ex is not None
                    kf = ex.kf
                    if cfg.use_kalman:
                        if kf is None:
                            kf = PersonKalmanFilter(
                                obs.box,
                                config=self.kalman_config,
                                initial_frame=step_frame,
                            )
                        else:
                            kf.reset_state(step_frame, obs.box)
                    track = _TrackRecord(
                        track_id=tid,
                        sam_obj_id=int(obs.sam_obj_id),
                        state=TrackingState.REENTERED,
                        kf=kf,
                        appearance=ex.appearance,
                        box=obs.box,
                        mask=obs.mask,
                        last_mask_area=int(obs.mask_area),
                        confidence=float(obs.confidence),
                        created_frame=ex.created_frame,
                        last_seen_frame=step_frame,
                        age=max(1, step_frame - ex.created_frame + 1),
                    )

                if cfg.use_vit:
                    track.appearance.update(
                        det.feature,
                        confidence=obs.confidence,
                        mask_area=obs.mask_area,
                        max_overlap_iou=det.max_other_overlap,
                        is_partial=is_partial,
                        is_predicted_only=False,
                    )

                self._bind_sam_id(tid, int(obs.sam_obj_id))
                track.sam_obj_id = int(obs.sam_obj_id)
                track.box = obs.box
                track.mask = obs.mask
                track.last_mask_area = int(obs.mask_area)
                track.confidence = float(obs.confidence)
                track.missed = 0
                track.hits += 1
                track.occlusion_frames = 0
                track.border_exit_frames = 0
                track.last_seen_frame = step_frame
                track.state = TrackingState.REENTERED
                self.active_tracks[tid] = track

                emitted.append(
                    self._emit_visible_obs(
                        track,
                        obs,
                        occlusion_level="partial" if is_partial else "none",
                        similarity_score=raw_cos_mat[i][j_local],
                        second_best_similarity=det_second_best[j_local],
                        mask_iou_score=float(iou_mat[i, j_local]),
                        motion_score=(
                            float(mot_mat[i, j_local])
                            if (cfg.use_kalman and kind == "lost")
                            else None
                        ),
                        association_score=float(s2_score_mat[i, j_local]),
                        mahalanobis_d2=d2_mat[i][j_local],
                    )
                )

        # Advance missed counters for remaining unmatched LOST tracks
        for tid in lost_ids:
            if tid in matched_lost_ids:
                continue
            track = self.lost_tracks[tid]
            track.missed += 1
            if track.missed >= cfg.max_lost_frames:
                self.lost_tracks.pop(tid)
                self._archive_to_exited(track, step_frame, exited_at_border=False)

        # ---- Step 4: Unmatched Active Tracks (Border Exit / Complete Occlusion / LOST) ----
        visible_occluder_boxes = [
            obs.box
            for obs in emitted
            if obs.state
            in (TrackingState.NEW, TrackingState.TRACKED, TrackingState.REENTERED)
        ]

        unmatched_active_ids = [
            tid for tid in active_ids if tid not in matched_active_ids
        ]
        for tid in unmatched_active_ids:
            track = self.active_tracks[tid]
            pbox = pred_boxes[tid]

            # 4a. Border exit detection
            if self._is_border_exit(track, pbox, resolved_shape):
                track.border_exit_frames += 1
                if track.border_exit_frames >= cfg.exit_border_frames:
                    self.active_tracks.pop(tid)
                    self._archive_to_exited(track, step_frame, exited_at_border=True)
                    continue
            else:
                track.border_exit_frames = 0

            # 4b. Complete occlusion retention (Kalman prediction-only, NO visible mask)
            pred_c = _box_center(pbox)
            occluded_by_active = any(
                _box_iou(pbox, ob) >= min(0.15, cfg.occlusion_overlap_thresh)
                or _point_in_box(pred_c[0], pred_c[1], ob)
                for ob in visible_occluder_boxes
            )
            if (
                cfg.use_kalman
                and occluded_by_active
                and track.occlusion_frames < cfg.occlusion_patience
            ):
                assert track.kf is not None
                pred = track.kf.predict_only(step_frame, dt=dt_val)
                pred_box_occ = cxcywh_to_box(pred.state[:4], frame_shape=resolved_shape)
                track.state = TrackingState.OCCLUDED
                track.occlusion_frames += 1
                track.missed += 1
                track.box = pred_box_occ
                track.mask = None
                track.confidence = None
                emitted.append(
                    Sam31TrackObservation(
                        track_id=tid,
                        state=TrackingState.OCCLUDED,
                        box=pred_box_occ,
                        mask=None,
                        mask_area=0,
                        confidence=None,
                        sam_obj_id=track.sam_obj_id,
                        observation_source="kalman_prediction_only",
                        is_prediction_only=True,
                        occlusion_level="complete",
                        mahalanobis_d2=None,
                        age=track.age,
                        missed=track.missed,
                        is_tentative=False,
                    )
                )
                continue

            # 4c. Missed / unknown -> LOST -> EXITED
            track.missed += 1
            track.mask = None
            if track.missed >= cfg.max_lost_frames:
                self.active_tracks.pop(tid)
                self._archive_to_exited(track, step_frame, exited_at_border=False)
            elif track.missed >= cfg.lost_after:
                track.state = TrackingState.LOST
                self.active_tracks.pop(tid)
                self.lost_tracks[tid] = track
            else:
                track.box = pbox

        # ---- Step 5: Remaining Unmatched Detections -> Duplicate Suppression & Tentative ----
        remaining_dets: list[_PreparedDet] = []
        for orig_j in post_s1_det_indices:
            if orig_j in s2_matched_orig_det_indices:
                continue
            det = dets[orig_j]
            if any(
                _is_duplicate_detection(
                    det.obs.box,
                    det.obs.mask,
                    obs.box,
                    obs.mask,
                    cfg.dup_mask_iou_thresh,
                    cfg.dup_containment_thresh,
                    cfg.dup_box_iou_thresh,
                )
                for obs in emitted
                if not obs.is_prediction_only
            ):
                continue

            # Do not spawn a duplicate track on an observation whose sam_obj_id is still
            # actively owned by an unmatched active (including OCCLUDED) or newly-lost track,
            # unless both location and appearance clearly indicate a distinct person.
            owner_tid = self.sam_to_research_id.get(int(det.obs.sam_obj_id))
            if owner_tid is not None and owner_tid not in matched_active_ids:
                owner = self.active_tracks.get(owner_tid)
                if owner is None and owner_tid in self.lost_tracks:
                    lost_cand = self.lost_tracks[owner_tid]
                    if (step_frame - lost_cand.last_seen_frame) <= cfg.lost_after:
                        owner = lost_cand
                if owner is not None:
                    owner_pbox = pred_boxes.get(owner_tid, owner.box)
                    owner_iou = _box_iou(det.obs.box, owner_pbox)
                    owner_dist = _normalized_center_dist(owner_pbox, det.obs.box)
                    raw_cos_owner = (
                        owner.appearance.similarity(det.feature)
                        if (cfg.use_vit and det.feature is not None)
                        else None
                    )
                    clear_contradiction = (
                        owner_iou < cfg.min_iou_gate
                        and owner_dist > cfg.max_center_dist_norm
                        and (raw_cos_owner is not None and raw_cos_owner < 0.35)
                    )
                    if not clear_contradiction:
                        continue

            # Also suppress detections that closely overlap an OCCLUDED prediction-only track
            # unless appearance clearly identifies a distinct person.
            is_occ_dup = False
            for obs in emitted:
                if not obs.is_prediction_only:
                    continue
                if _box_iou(det.obs.box, obs.box) >= cfg.dup_box_iou_thresh:
                    occ_track = self.active_tracks.get(obs.track_id)
                    raw_cos_occ = (
                        occ_track.appearance.similarity(det.feature)
                        if (cfg.use_vit and occ_track is not None and det.feature is not None)
                        else None
                    )
                    if raw_cos_occ is None or raw_cos_occ >= cfg.acceptance_threshold:
                        is_occ_dup = True
                        break
            if is_occ_dup:
                continue

            remaining_dets.append(det)

        self._update_tentative_tracks(step_frame, remaining_dets, emitted)

        emitted.sort(key=lambda o: o.track_id)
        return emitted
