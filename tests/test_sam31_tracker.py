"""CPU-only unit tests for src.sam31_tracker (no GPU, weights, or network required)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from src.kalman_filter import KalmanConfig
from src.sam31_backend import Sam31Observation
from src.sam31_tracker import (
    Sam31Tracker,
    Sam31TrackerConfig,
    Sam31TrackObservation,
    TrackingState,
)
from src.tracking_output import MultiFrameOutput
from src.video import VideoInfo
from src.vit_features import EMBEDDING_DIM, ViTFeatureConfig, ViTFeatureExtractor


FORBIDDEN_IMPORTS = {
    "src.multi_sam",
    "src.multi_tracker",
    "src.multi_association",
    "src.detector",
    "src.features",
    "src.segment",
    "src.native",
    "sam2",
    "ultralytics",
}


def _rect_mask(
    h: int,
    w: int,
    box: tuple[int, int, int, int],
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c > x1c and y2c > y1c:
        mask[y1c:y2c, x1c:x2c] = True
    return mask


def _make_obs(
    frame_idx: int,
    sam_obj_id: int,
    box: tuple[int, int, int, int],
    *,
    frame_shape: tuple[int, int] = (240, 320),
    confidence: float = 0.90,
    mask: np.ndarray | None = None,
    source: str = "sam31_propagate",
) -> Sam31Observation:
    h, w = frame_shape
    resolved_mask = mask if mask is not None else _rect_mask(h, w, box)
    return Sam31Observation(
        frame_index=frame_idx,
        timestamp=float(frame_idx) / 30.0,
        sam_obj_id=sam_obj_id,
        box=box,
        mask=resolved_mask,
        mask_area=int(np.count_nonzero(resolved_mask)),
        confidence=confidence,
        source=source,
    )


def _unit_emb(seed_dims: dict[int, float]) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    for k, v in seed_dims.items():
        vec[k] = float(v)
    norm = float(np.linalg.norm(vec))
    assert norm > 0.0
    return (vec / norm).astype(np.float32)


class _DummyViT(nn.Module):
    """Minimal deterministic ViT-like module for CPU batch extraction tests."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = nn.Linear(EMBEDDING_DIM, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        out = torch.zeros((b, EMBEDDING_DIM), dtype=torch.float32, device=x.device)
        out[:, 0] = x[:, 0].mean(dim=(1, 2)) + 1.0
        out[:, 1] = x[:, 1].mean(dim=(1, 2)) + 0.5
        out[:, 2] = x[:, 2].mean(dim=(1, 2)) + 0.25
        return self.heads(out)


def test_sam31_tracker_ast_import_isolation() -> None:
    source = Path("src/sam31_tracker.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        assert not any(
            mod == forbidden or mod.startswith(forbidden + ".")
            for forbidden in FORBIDDEN_IMPORTS
        ), f"Forbidden legacy import detected in src/sam31_tracker.py: {mod}"


def test_config_loading_and_ablation_mode_flags() -> None:
    yaml_path = Path("configs/sam31_vit_kalman.yaml")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    cfg_full = Sam31TrackerConfig.from_dict(raw)
    assert cfg_full.ablation_mode == "E"
    assert cfg_full.use_kalman is True
    assert cfg_full.use_vit is True
    assert cfg_full.adaptive_fusion is True
    assert cfg_full.w_iou == pytest.approx(0.40)
    assert cfg_full.w_app == pytest.approx(0.35)
    assert cfg_full.w_motion == pytest.approx(0.25)

    cfg_sub = Sam31TrackerConfig.from_dict(raw["tracker"])
    assert cfg_sub == cfg_full

    expected_flags = {
        "A": (False, False, False),
        "B": (False, True, False),
        "C": (True, False, False),
        "D": (True, True, False),
        "E": (True, True, True),
    }
    for mode, flags in expected_flags.items():
        c = Sam31TrackerConfig(ablation_mode=mode)
        assert (c.use_kalman, c.use_vit, c.adaptive_fusion) == flags

    with pytest.raises(ValueError):
        Sam31TrackerConfig(ablation_mode="Z")


def test_zero_person_init_and_tentative_confirmation() -> None:
    tracker = Sam31Tracker(
        Sam31TrackerConfig(
            ablation_mode="E",
            confirm_frames=2,
            confirm_high_conf=0.55,
            tentative_max_missed=2,
        )
    )

    # Frame 0: zero persons
    out0 = tracker.step(0, [], frame_shape=(240, 320))
    assert out0 == []
    assert tracker.total_assigned_ids == 0

    # Frame 1: low-confidence arrival (< confirm_high_conf) -> held as tentative
    low_obs1 = _make_obs(1, 10, (20, 40, 60, 140), confidence=0.40)
    single_fp = _make_obs(1, 11, (200, 40, 240, 140), confidence=0.35)
    out1 = tracker.step(1, [low_obs1, single_fp], frame_shape=(240, 320))
    assert out1 == []
    assert len(tracker.tentative_tracks) == 2

    # Frame 2: low_obs1 persists -> promoted on 2nd hit; single_fp vanishes
    low_obs2 = _make_obs(2, 10, (22, 40, 62, 140), confidence=0.42)
    out2 = tracker.step(2, [low_obs2], frame_shape=(240, 320))
    assert len(out2) == 1
    assert out2[0].track_id == 1
    assert out2[0].state == TrackingState.NEW
    assert out2[0].sam_obj_id == 10

    # Frame 3: single_fp stays missing -> pruned; high-confidence arrival confirms immediately
    high_obs = _make_obs(3, 12, (120, 40, 160, 140), confidence=0.88)
    low_obs3 = _make_obs(3, 10, (24, 40, 64, 140), confidence=0.80)
    out3 = tracker.step(3, [low_obs3, high_obs], frame_shape=(240, 320))
    assert len(out3) == 2
    by_id = {o.track_id: o for o in out3}
    assert by_id[1].state == TrackingState.TRACKED
    assert by_id[2].state == TrackingState.NEW
    assert len(tracker.tentative_tracks) == 0


def test_duplicate_mask_suppression() -> None:
    tracker = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    obs_main = _make_obs(0, 1, (50, 50, 100, 180), confidence=0.92)
    obs_dup = _make_obs(0, 2, (52, 52, 98, 178), confidence=0.68)

    out0 = tracker.step(0, [obs_main, obs_dup], frame_shape=(240, 320))
    assert len(out0) == 1
    assert out0[0].track_id == 1
    assert out0[0].sam_obj_id == 1

    # Frame 1: duplicate arrives after track 1 is already active
    obs1_main = _make_obs(1, 1, (52, 50, 102, 180), confidence=0.91)
    obs1_dup = _make_obs(1, 99, (53, 52, 100, 178), confidence=0.72)
    out1 = tracker.step(1, [obs1_main, obs1_dup], frame_shape=(240, 320))
    assert len(out1) == 1
    assert out1[0].track_id == 1
    assert tracker.total_assigned_ids == 1


def test_mode_b_c_d_e_step_and_vit_extractor_wiring() -> None:
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr[40:160, 40:90] = (20, 180, 40)
    bgr[40:160, 200:250] = (200, 30, 30)

    extractor = ViTFeatureExtractor(
        device="cpu",
        config=ViTFeatureConfig(crop_mode="direct_resize"),
        model=_DummyViT(),
    )

    obs0_a = _make_obs(0, 1, (40, 40, 90, 160), confidence=0.9)
    obs0_b = _make_obs(0, 2, (200, 40, 250, 160), confidence=0.9)
    obs1_a = _make_obs(1, 1, (44, 40, 94, 160), confidence=0.9)
    obs1_b = _make_obs(1, 2, (196, 40, 246, 160), confidence=0.9)

    for mode in ("B", "C", "D", "E"):
        tr = Sam31Tracker(
            Sam31TrackerConfig(ablation_mode=mode),
            vit_extractor=extractor,
        )
        out0 = tr.step(0, [obs0_a, obs0_b], bgr_frame=bgr)
        out1 = tr.step(1, [obs1_a, obs1_b], bgr_frame=bgr)
        assert len(out0) == 2 and len(out1) == 2
        assert {o.track_id for o in out1} == {1, 2}
        by_id = {o.track_id: o for o in out1}
        if mode == "B":
            assert by_id[1].mahalanobis_d2 is None
            assert by_id[1].motion_score is None
            assert by_id[1].similarity_score is not None
        elif mode == "C":
            assert by_id[1].similarity_score is None
            assert by_id[1].mahalanobis_d2 is not None
            assert by_id[1].motion_score is not None
        else:
            assert by_id[1].similarity_score is not None
            assert by_id[1].mahalanobis_d2 is not None
            assert by_id[1].motion_score is not None

    # Validate mismatched embeddings length raises ValueError
    tr_err = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    with pytest.raises(ValueError):
        tr_err.step(0, [obs0_a, obs0_b], embeddings=[_unit_emb({0: 1.0})])


def test_crossing_trajectories_preserve_separate_ids() -> None:
    tracker = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    emb1 = _unit_emb({0: 1.0, 1: 0.1})
    emb2 = _unit_emb({10: 1.0, 11: 0.1})

    # Person 1 moves right; Person 2 moves left (with vertical separation + crossing overlap)
    for t in range(10):
        x1 = 20 + t * 20
        x2 = 220 - t * 20
        box1 = (x1, 50, x1 + 40, 170)
        box2 = (x2, 55, x2 + 40, 175)
        obs1 = _make_obs(t, 1, box1, confidence=0.90)
        obs2 = _make_obs(t, 2, box2, confidence=0.90)
        out = tracker.step(t, [obs1, obs2], embeddings=[emb1, emb2])
        assert len(out) == 2
        if t == 0:
            id_map = {o.sam_obj_id: o.track_id for o in out}
            tid1, tid2 = id_map[1], id_map[2]
        else:
            by_tid = {o.track_id: o for o in out}
            assert set(by_tid.keys()) == {tid1, tid2}
            assert by_tid[tid1].box == box1
            assert by_tid[tid2].box == box2


def test_partial_occlusion_freezes_appearance_and_inflates_kalman_noise() -> None:
    emb_clean = _unit_emb({0: 1.0})
    emb_other = _unit_emb({20: 1.0})
    emb_contaminated = (0.65 * emb_clean + 0.76 * emb_other).astype(np.float32)
    emb_contaminated /= float(np.linalg.norm(emb_contaminated))

    tracker_e = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    tracker_d = Sam31Tracker(Sam31TrackerConfig(ablation_mode="D"))

    # Verify adaptive weight modulation shifts weight from IoU/App to Motion
    w_clean = tracker_e._compute_fusion_weights(1.0, has_appearance=True)
    w_part = tracker_e._compute_fusion_weights(0.4, has_appearance=True)
    assert sum(w_clean) == pytest.approx(1.0)
    assert sum(w_part) == pytest.approx(1.0)
    assert w_part[0] < w_clean[0]
    assert w_part[1] < w_clean[1]
    assert w_part[2] > w_clean[2]

    # Frames 0-2: clean unoccluded motion
    for t in range(3):
        b1 = (40 + t * 10, 50, 80 + t * 10, 170)
        obs1 = _make_obs(t, 1, b1, confidence=0.92)
        for tr in (tracker_e, tracker_d):
            tr.step(t, [obs1], embeddings=[emb_clean])

    anchor_before = tracker_e.active_tracks[1].appearance.anchor.copy()
    ema_before = tracker_e.active_tracks[1].appearance.ema.copy()
    updates_before = tracker_e.active_tracks[1].appearance.update_count
    cov_before_e = tracker_e.active_tracks[1].kf.covariance.copy()

    # Frame 3: partial occlusion — overlap with occluder + area shrinkage (~52%) + contaminated crop
    b1_partial = (72, 52, 98, 148)
    b_occluder = (80, 48, 130, 175)
    obs1_p = _make_obs(3, 1, b1_partial, confidence=0.45)
    obs_occ = _make_obs(3, 2, b_occluder, confidence=0.95)

    out_e = tracker_e.step(3, [obs1_p, obs_occ], embeddings=[emb_contaminated, emb_other])
    out_d = tracker_d.step(3, [obs1_p, obs_occ], embeddings=[emb_contaminated, emb_other])

    obs_e1 = next(o for o in out_e if o.track_id == 1)
    obs_d1 = next(o for o in out_d if o.track_id == 1)

    assert obs_e1.state == TrackingState.TRACKED
    assert obs_e1.occlusion_level == "partial"
    assert obs_e1.is_prediction_only is False
    assert obs_e1.observation_source == "sam31_visible"
    assert obs_e1.mask is not None and obs_e1.mask_area > 0

    # Appearance memory frozen in both (no contamination from emb_contaminated)
    np.testing.assert_allclose(tracker_e.active_tracks[1].appearance.anchor, anchor_before)
    np.testing.assert_allclose(tracker_e.active_tracks[1].appearance.ema, ema_before)
    assert tracker_e.active_tracks[1].appearance.update_count == updates_before

    # Mode E inflates R (partial_meas_noise_scale=4.0), so posterior variance stays larger than Mode D
    pos_var_e = float(np.trace(tracker_e.active_tracks[1].kf.covariance[:4, :4]))
    pos_var_d = float(np.trace(tracker_d.active_tracks[1].kf.covariance[:4, :4]))
    assert pos_var_e > pos_var_d
    assert cov_before_e.shape == (8, 8)
    assert obs_d1.state == TrackingState.TRACKED


def test_complete_occlusion_predict_only_and_reappearance_recovery() -> None:
    emb1 = _unit_emb({0: 1.0, 2: 0.2})
    emb_occ = _unit_emb({30: 1.0})

    tracker_e = Sam31Tracker(
        Sam31TrackerConfig(ablation_mode="E", occlusion_patience=10, reenter_min_missed=2)
    )
    tracker_b = Sam31Tracker(
        Sam31TrackerConfig(ablation_mode="B", lost_after=2, reenter_min_missed=2)
    )

    # Frames 0-3: person 1 walks right toward stationary person 2 (occluder)
    for t in range(4):
        b1 = (30 + t * 20, 50, 70 + t * 20, 170)
        b2 = (110, 45, 165, 175)
        obs1 = _make_obs(t, 1, b1, confidence=0.92)
        obs2 = _make_obs(t, 2, b2, confidence=0.95)
        tracker_e.step(t, [obs1, obs2], embeddings=[emb1, emb_occ])
        tracker_b.step(t, [obs1, obs2], embeddings=[emb1, emb_occ])

    tid1_e = tracker_e.sam_to_research_id[1]
    tid1_b = tracker_b.sam_to_research_id[1]

    cov_traces: list[float] = []
    # Frames 4-6: person 1 completely hidden behind person 2 (no SAM obs for person 1)
    for t in range(4, 7):
        b2 = (110, 45, 165, 175)
        obs2 = _make_obs(t, 2, b2, confidence=0.95)
        out_e = tracker_e.step(t, [obs2], embeddings=[emb_occ])
        out_b = tracker_b.step(t, [obs2], embeddings=[emb_occ])

        occ_obs = [o for o in out_e if o.track_id == tid1_e]
        assert len(occ_obs) == 1
        p1 = occ_obs[0]
        assert p1.state == TrackingState.OCCLUDED
        assert p1.is_prediction_only is True
        assert p1.observation_source == "kalman_prediction_only"
        assert p1.occlusion_level == "complete"
        assert p1.mask is None
        assert p1.mask_area == 0
        cov_traces.append(float(np.trace(tracker_e.active_tracks[tid1_e].kf.covariance[:4, :4])))

        # Mode B has no Kalman prediction-only path
        assert all(o.track_id != tid1_b for o in out_b)

    assert cov_traces[1] > cov_traces[0]
    assert cov_traces[2] > cov_traces[1]

    # Frame 7: person 1 emerges on the other side of the occluder -> REENTERED -> TRACKED
    b1_re = (170, 50, 210, 170)
    b2 = (110, 45, 165, 175)
    out7 = tracker_e.step(
        7,
        [_make_obs(7, 10, b1_re, confidence=0.90), _make_obs(7, 2, b2, confidence=0.95)],
        embeddings=[emb1, emb_occ],
    )
    by_id7 = {o.track_id: o for o in out7}
    assert tid1_e in by_id7
    assert by_id7[tid1_e].state == TrackingState.REENTERED
    assert by_id7[tid1_e].is_prediction_only is False
    assert by_id7[tid1_e].mask is not None

    out8 = tracker_e.step(
        8,
        [_make_obs(8, 10, (190, 50, 230, 170), confidence=0.90), _make_obs(8, 2, b2, confidence=0.95)],
        embeddings=[emb1, emb_occ],
    )
    by_id8 = {o.track_id: o for o in out8}
    assert by_id8[tid1_e].state == TrackingState.TRACKED


def test_stage2_long_gap_recovery_and_ambiguity_margin_rejection() -> None:
    cfg = Sam31TrackerConfig(
        ablation_mode="E",
        lost_after=2,
        continuity_frames=3,
        max_lost_frames=20,
        reid_threshold=0.75,
        ambiguity_margin=0.05,
        confirm_high_conf=0.55,
    )
    tracker = Sam31Tracker(cfg)

    emb_a = _unit_emb({0: 1.0, 1: 0.0})
    emb_b = _unit_emb({0: 0.99, 1: 0.14})  # cosine with emb_a ~ 0.99, very close
    emb_distinct = _unit_emb({20: 1.0})

    # Frame 0: two people appear far from borders
    tracker.step(
        0,
        [
            _make_obs(0, 1, (80, 60, 120, 180), confidence=0.9),
            _make_obs(0, 2, (180, 60, 220, 180), confidence=0.9),
        ],
        embeddings=[emb_a, emb_b],
    )
    # Frame 1-2: both disappear without occluder -> transition to LOST
    tracker.step(1, [], frame_shape=(240, 320))
    tracker.step(2, [], frame_shape=(240, 320))
    assert set(tracker.lost_tracks.keys()) == {1, 2}

    # Frames 3-6: gap exceeds continuity_frames=3 (missed > 3)
    for t in range(3, 7):
        tracker.step(t, [], frame_shape=(240, 320))

    # Frame 7: ambiguous detection matching both LOST tracks within ambiguity_margin=0.05
    # cosine(emb_query, emb_a) ~ 0.997, cosine(emb_query, emb_b) ~ 0.997 -> diff < 0.05 -> rejected!
    emb_ambig = _unit_emb({0: 0.995, 1: 0.07})
    out7 = tracker.step(
        7,
        [_make_obs(7, 50, (130, 60, 170, 180), confidence=0.9)],
        embeddings=[emb_ambig],
    )
    assert len(out7) == 1
    assert out7[0].track_id == 3  # allocated new ID instead of guessing between 1 and 2
    assert out7[0].state == TrackingState.NEW

    # Now verify unambiguous long-gap recovery with distinct track ID 4
    tracker2 = Sam31Tracker(cfg)
    tracker2.step(
        0,
        [_make_obs(0, 1, (80, 60, 120, 180), confidence=0.9)],
        embeddings=[emb_distinct],
    )
    for t in range(1, 7):
        tracker2.step(t, [], frame_shape=(240, 320))
    assert 1 in tracker2.lost_tracks

    # Reappears far away after > continuity_frames -> relaxed Mahalanobis gate recovers ID 1
    out_rec = tracker2.step(
        7,
        [_make_obs(7, 88, (220, 60, 260, 180), confidence=0.9)],
        embeddings=[emb_distinct],
    )
    assert len(out_rec) == 1
    assert out_rec[0].track_id == 1
    assert out_rec[0].state == TrackingState.REENTERED


def test_border_exit_and_exited_gallery_reentry() -> None:
    cfg = Sam31TrackerConfig(
        ablation_mode="E",
        exit_border_px=15,
        exit_border_frames=3,
        reid_threshold=0.75,
        confirm_high_conf=0.55,
    )
    tracker = Sam31Tracker(cfg)
    emb = _unit_emb({7: 1.0})

    # Person walks left toward left image border x=0
    for t, x1 in enumerate((40, 25, 10)):
        out = tracker.step(
            t,
            [_make_obs(t, 1, (x1, 60, x1 + 40, 180), confidence=0.9)],
            embeddings=[emb],
            frame_shape=(240, 320),
        )
        assert len(out) == 1

    # Frames 3-5: person disappears off left border -> archived as EXITED after 3 frames
    for t in range(3, 6):
        out = tracker.step(t, [], frame_shape=(240, 320))
        assert out == []

    assert 1 not in tracker.active_tracks
    assert 1 in tracker.exited_gallery
    ex_rec = tracker.get_track(1)
    assert ex_rec is not None
    assert ex_rec.exited_at_border is True

    # Frame 10: person re-enters scene with new SAM object ID -> recovered from ExitedTrackGallery
    out10 = tracker.step(
        10,
        [_make_obs(10, 42, (20, 65, 60, 185), confidence=0.9)],
        embeddings=[emb],
        frame_shape=(240, 320),
    )
    assert len(out10) == 1
    assert out10[0].track_id == 1
    assert out10[0].state == TrackingState.REENTERED
    assert tracker.sam_to_research_id[42] == 1
    assert tracker.research_to_sam_id[1] == 42


def test_sam_id_swap_overridden_by_vit_kalman_vs_mode_a() -> None:
    emb1 = _unit_emb({0: 1.0})
    emb2 = _unit_emb({15: 1.0})

    tracker_e = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E"))
    tracker_a = Sam31Tracker(Sam31TrackerConfig(ablation_mode="A"))

    # Frames 0-2: separated horizontal tracks with SAM IDs 101 and 102
    for t in range(3):
        obs1 = _make_obs(t, 101, (30 + t * 5, 50, 70 + t * 5, 170), confidence=0.9)
        obs2 = _make_obs(t, 102, (200 - t * 5, 50, 240 - t * 5, 170), confidence=0.9)
        tracker_e.step(t, [obs1, obs2], embeddings=[emb1, emb2])
        tracker_a.step(t, [obs1, obs2], embeddings=[emb1, emb2])

    # Frame 3: SAM natively swaps IDs 101 <-> 102 between the two spatial/appearance tracks!
    obs_left_swapped = _make_obs(3, 102, (45, 50, 85, 170), confidence=0.9)
    obs_right_swapped = _make_obs(3, 101, (185, 50, 225, 170), confidence=0.9)

    out_e = tracker_e.step(
        3,
        [obs_left_swapped, obs_right_swapped],
        embeddings=[emb1, emb2],
    )
    out_a = tracker_a.step(
        3,
        [obs_left_swapped, obs_right_swapped],
        embeddings=[emb1, emb2],
    )

    by_id_e = {o.track_id: o for o in out_e}
    # External tracker keeps research ID 1 on left box and research ID 2 on right box
    assert by_id_e[1].box == (45, 50, 85, 170)
    assert by_id_e[2].box == (185, 50, 225, 170)
    assert tracker_e.sam_to_research_id == {102: 1, 101: 2}
    assert tracker_e.research_to_sam_id == {1: 102, 2: 101}

    # Mode A follows native SAM IDs 1:1 (so its boxes swap with SAM IDs)
    by_id_a = {o.track_id: o for o in out_a}
    assert by_id_a[1].box == (185, 50, 225, 170)
    assert by_id_a[2].box == (45, 50, 85, 170)


def test_output_compatibility_with_multiframeoutput(tmp_path: Path) -> None:
    tracker = Sam31Tracker(Sam31TrackerConfig(ablation_mode="E", occlusion_patience=5))
    emb1 = _unit_emb({0: 1.0})
    emb2 = _unit_emb({25: 1.0})

    h, w = 120, 160
    info = VideoInfo(fps=30.0, width=w, height=h, frame_count=3)
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    with MultiFrameOutput(tmp_path, info, save_masks=True) as writer:
        # Frame 0: both visible
        o0 = tracker.step(
            0,
            [
                _make_obs(0, 1, (20, 20, 50, 100), frame_shape=(h, w)),
                _make_obs(0, 2, (40, 20, 75, 100), frame_shape=(h, w)),
            ],
            embeddings=[emb1, emb2],
            frame_shape=(h, w),
        )
        writer.write(0, blank, o0)

        # Frame 1: track 1 occluded by track 2 -> prediction-only box, mask is None
        o1 = tracker.step(
            1,
            [_make_obs(1, 2, (25, 20, 70, 100), frame_shape=(h, w))],
            embeddings=[emb2],
            frame_shape=(h, w),
        )
        writer.write(1, blank, o1)

    assert (tmp_path / "tracking.csv").is_file()
    assert (tmp_path / "tracking.json").is_file()
    assert (tmp_path / "masks" / "000000.png").is_file()
    assert (tmp_path / "masks" / "000001.png").is_file()
    assert any(obs.is_prediction_only and obs.mask is None for obs in o1)


def test_step5_active_sam_id_ownership_prevents_duplicate_spawn() -> None:
    """Even if Stage-1 rejects an observation (e.g. d2 > gate), Step 5 must not steal sam_obj_id."""
    tracker = Sam31Tracker(
        Sam31TrackerConfig(ablation_mode="E", mahalanobis_gate=4.0, occlusion_patience=5)
    )
    emb1 = _unit_emb({0: 1.0})
    emb2 = _unit_emb({20: 1.0})

    for t in range(3):
        tracker.step(
            t,
            [
                _make_obs(t, 101, (50, 50, 90, 170), confidence=0.90),
                _make_obs(t, 202, (60, 50, 120, 170), confidence=0.90),
            ],
            embeddings=[emb1, emb2],
            frame_shape=(240, 320),
        )

    # Force Stage-1 rejection via tight mahalanobis_gate=4.0 + huge box height drop
    out = tracker.step(
        3,
        [
            _make_obs(3, 101, (50, 50, 68, 70), confidence=0.90),
            _make_obs(3, 202, (60, 50, 120, 170), confidence=0.90),
        ],
        embeddings=[emb1, emb2],
        frame_shape=(240, 320),
    )
    rows_101 = [o for o in out if o.sam_obj_id == 101]
    assert len(rows_101) == 1
    assert tracker.total_assigned_ids == 2

