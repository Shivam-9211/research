"""Regression tests for empirical bugs discovered by Gate 2 Challenger probes."""

from __future__ import annotations

import sys
import types
from typing import Literal

import numpy as np
import pytest

from src.kalman_filter import KalmanConfig
from src.sam31_backend import Sam31Observation, preflight_sam31
from src.sam31_tracker import Sam31Tracker, Sam31TrackerConfig, TrackingState
from src.vit_features import EMBEDDING_DIM, ViTFeatureConfig


def _rect_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c > x1c and y2c > y1c:
        mask[y1c:y2c, x1c:x2c] = True
    return mask


def _unit_emb(dim: int, second_dim: int | None = None, ratio: float = 0.0) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[dim] = 1.0
    if second_dim is not None:
        vec[second_dim] = ratio
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def test_no_duplicate_track_spawned_when_same_sam_id_is_occluded_or_missed() -> None:
    """Reproduces duplicate NEW track + sam_obj_id theft when Stage-1 misses an active track.

    Observed on MOTSChallenge 0005 frames 100..109:
    1) When a person's lower body becomes occluded (box height drops sharply), Stage-1 can
       reject the detection, Step 4b marks the existing track OCCLUDED (prediction-only),
       and Step 5 spawns a duplicate NEW track on the exact same detection & sam_obj_id.
    2) In Mode B, a 2px-shifted narrow person with noisy appearance fails min_association_score,
       leaving the original track active (missed=1) while Step 5 spawns a second track on the
       same sam_obj_id, causing frame-by-frame ID ping-ponging.
    """
    h, w = 240, 320
    emb_p1 = _unit_emb(0)
    emb_p2 = _unit_emb(20)
    emb_noisy = _unit_emb(0, 1, 2.0)  # cosine ~ 0.447 with emb_p1

    # Scenario 1 (Mode E / D): sudden height shrinkage next to an adjacent track
    tracker_e = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    for t in range(3):
        box1 = (100 - t, 80, 118 - t, 150)  # area ~ 1260
        box2 = (105, 80, 145, 160)           # adjacent person overlapping predicted box
        m1 = _rect_mask(h, w, box1)
        m2 = _rect_mask(h, w, box2)
        tracker_e.step(
            t,
            [
                Sam31Observation(t, t / 14.0, 101, box1, m1, int(m1.sum()), 0.90),
                Sam31Observation(t, t / 14.0, 202, box2, m2, int(m2.sum()), 0.90),
            ],
            embeddings=[emb_p1, emb_p2],
            frame_shape=(h, w),
        )

    # Frame 3: person 1 legs occluded -> height collapses from 70px to 14px, slightly shifted
    box1_shrunk = (97, 80, 113, 94)
    box2_f3 = (105, 80, 145, 160)
    m1_shrunk = _rect_mask(h, w, box1_shrunk)
    m2_f3 = _rect_mask(h, w, box2_f3)
    out_e = tracker_e.step(
        3,
        [
            Sam31Observation(3, 3 / 14.0, 101, box1_shrunk, m1_shrunk, int(m1_shrunk.sum()), 0.90),
            Sam31Observation(3, 3 / 14.0, 202, box2_f3, m2_f3, int(m2_f3.sum()), 0.90),
        ],
        embeddings=[emb_p1, emb_p2],
        frame_shape=(h, w),
    )
    p1_rows = [o for o in out_e if o.sam_obj_id == 101]
    assert len(p1_rows) == 1, f"Duplicate tracks emitted for sam_obj_id=101: {p1_rows}"
    assert p1_rows[0].track_id == tracker_e.sam_to_research_id[101]
    assert tracker_e.total_assigned_ids == 2

    # Scenario 2 (Mode B): narrow person shifts 2px with noisy appearance
    tracker_b = Sam31Tracker(Sam31TrackerConfig(ablation_mode="B"))
    thin_box0 = (150, 80, 167, 158)  # 17px wide
    # Vertical stripes mask so 2px horizontal shift drops mask IoU to ~0.16 while Box IoU > 0.75
    m_thin0 = np.zeros((h, w), dtype=bool)
    m_thin0[80:158, 150:167:3] = True
    out_b0 = tracker_b.step(
        0,
        [Sam31Observation(0, 0.0, 101, thin_box0, m_thin0, int(m_thin0.sum()), 0.90)],
        embeddings=[emb_p1],
        frame_shape=(h, w),
    )
    orig_tid = out_b0[0].track_id

    thin_box1 = (148, 80, 165, 158)
    m_thin1 = np.zeros((h, w), dtype=bool)
    m_thin1[80:158, 148:165:3] = True
    out_b1 = tracker_b.step(
        1,
        [Sam31Observation(1, 0.1, 101, thin_box1, m_thin1, int(m_thin1.sum()), 0.90)],
        embeddings=[emb_noisy],
        frame_shape=(h, w),
    )
    assert len(out_b1) == 1
    assert out_b1[0].track_id == orig_tid
    assert tracker_b.total_assigned_ids == 1


def test_mode_e_adaptive_fusion_does_not_reject_feasible_partial_occlusion() -> None:
    """Reproduces Mode E rejecting a feasible partial-occlusion match due to exp(-0.5 * d2) collapse.

    Observed on MOTSChallenge 0005 frame 9 (sam_obj_id=2008):
    Under two-frame progressive leg occlusion (height 46 -> 34 -> 13), `area_ratio ~= 0.14`,
    `iou ~= 0.15 >= min_iou_gate`, `raw_cos ~= 0.75 >= acceptance_threshold`, and
    `d2 <= mahalanobis_gate` under inflated R. Yet shifting most weight to `w_motion`
    multiplied by `exp(-0.5 * d2) ~= 0.007` drags `base_score` below `eff_min_score`,
    causing Mode E to reject the match and spawn a brand-new ID 2!
    """
    h, w = 240, 320
    emb = _unit_emb(0)
    emb_partial = _unit_emb(0, 1, 0.88)  # cosine ~= 0.75 >= acceptance_threshold (0.70)

    tr_e = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))

    # Frames 0-7: steady baseline (19x46, area ~874) so Kalman P reaches steady state
    for t in range(8):
        box = (100 - t, 100, 119 - t, 146)
        m = _rect_mask(h, w, box)
        obs = Sam31Observation(t, t / 14.0, 55, box, m, int(m.sum()), 0.90)
        tr_e.step(t, [obs], embeddings=[emb], frame_shape=(h, w))

    # Frame 8: moderate leg occlusion (height 46 -> 34)
    box_mid = (92, 100, 110, 134)
    m_mid = _rect_mask(h, w, box_mid)
    out_mid = tr_e.step(
        8,
        [Sam31Observation(8, 8 / 14.0, 55, box_mid, m_mid, int(m_mid.sum()), 0.90)],
        embeddings=[emb_partial],
        frame_shape=(h, w),
    )
    assert len(out_mid) == 1 and out_mid[0].track_id == 1

    # Frame 9: deeper leg occlusion (height 34 -> 13, area=104 ~12% of baseline, IoU ~0.16)
    box_part = (91, 100, 107, 113)
    m_part = np.zeros((h, w), dtype=bool)
    m_part[100:113, 91:99] = True
    obs_part = Sam31Observation(9, 9 / 14.0, 55, box_part, m_part, int(m_part.sum()), 0.90)

    out_e = tr_e.step(9, [obs_part], embeddings=[emb_partial], frame_shape=(h, w))
    assert len(out_e) == 1, f"Mode E should not drop/split partially occluded track: {out_e}"
    assert out_e[0].track_id == 1
    assert out_e[0].state == TrackingState.TRACKED
    assert out_e[0].occlusion_level == "partial"


def test_preflight_detects_stringified_literal_without_sam31(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces preflight missing Literal['sam3'] under `from __future__ import annotations`."""
    fake_sam3 = types.ModuleType("sam3")
    fake_builder = types.ModuleType("sam3.model_builder")

    # Because this test file uses `from __future__ import annotations`, `ann` is a string!
    def build_sam3_predictor(
        version: Literal["sam3"] = "sam3",
        checkpoint_path: str | None = None,
    ) -> object:
        return object()

    fake_builder.build_sam3_predictor = build_sam3_predictor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_builder)

    report = preflight_sam31()
    assert report.sam3_installed is True
    assert report.sam31_supported is False
    assert report.ready_for_gpu_inference is False


def test_config_from_dict_ignores_none_overrides() -> None:
    """KalmanConfig and ViTFeatureConfig from_dict should ignore None values like Sam31TrackerConfig."""
    k_cfg = KalmanConfig.from_dict({"pos_process_std": None, "mahalanobis_gate": 9.49})
    assert k_cfg.pos_process_std == pytest.approx(KalmanConfig().pos_process_std)
    assert k_cfg.mahalanobis_gate == pytest.approx(9.49)

    v_cfg = ViTFeatureConfig.from_dict({"ema_alpha": None, "gallery_size": 4})
    assert v_cfg.ema_alpha == pytest.approx(ViTFeatureConfig().ema_alpha)
    assert v_cfg.gallery_size == 4
