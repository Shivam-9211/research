"""Checkpoint-free unit and lifecycle tests for multi-person association and tracking."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.geometry import Box
from src.multi_association import (
    DetectionQuery,
    TrackQuery,
    _hungarian_numpy,
    associate_stage2,
    compute_pair_affinity,
    is_duplicate_detection,
    linear_assignment,
    mask_containment,
)
from src.multi_tracker import (
    Detection,
    MultiPersonTracker,
    MultiTrackerConfig,
    TrackingState,
)


FRAME_SHAPE = (240, 320)


def make_mask(box: Box, shape: tuple[int, int] = FRAME_SHAPE) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = box
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(shape[1], x2), min(shape[0], y2)
    if cx2 > cx1 and cy2 > cy1:
        mask[cy1:cy2, cx1:cx2] = True
    return mask


def make_unit_feature(seed: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def make_orthogonal_feature(index: int, dim: int = 32) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def make_det(
    box: Box,
    confidence: float = 0.9,
    feature: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> Detection:
    resolved_mask = mask if mask is not None else make_mask(box)
    return Detection(
        box=box,
        confidence=confidence,
        mask=resolved_mask,
        feature=feature,
    )


def test_default_yaml_and_partial_config_loading():
    raw = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    cfg = MultiTrackerConfig.from_dict(raw)
    assert cfg.acceptance_threshold == 0.75
    assert cfg.ambiguity_margin == 0.05
    assert cfg.lost_after == 3
    assert cfg.max_center_jump_fraction == 0.25
    assert cfg.continuity_frames == 5
    assert cfg.tentative_max_missed == 2
    assert cfg.max_lost_frames == 30
    assert cfg.sam_history_window == 20
    assert cfg.frame_cache_size == 4

    partial = MultiTrackerConfig.from_dict({"multi_person": {"confirm_frames": 4}})
    assert partial.confirm_frames == 4
    assert partial.reid_threshold == 0.78
    assert partial.tentative_max_missed == 2


def test_association_primitives_and_hungarian_fallback():
    cost = np.array(
        [
            [0.1, 0.9, 1e6],
            [0.8, 0.2, 1e6],
            [1e6, 1e6, 1e6],
        ],
        dtype=np.float64,
    )
    matches, unmatched_r, unmatched_c = linear_assignment(cost)
    assert matches == [(0, 0), (1, 1)]
    assert unmatched_r == [2]
    assert unmatched_c == [2]

    r_np, c_np = _hungarian_numpy(cost[:2, :2])
    assert list(zip(r_np.tolist(), c_np.tolist())) == [(0, 0), (1, 1)]

    # Rectangular transpose case (more rows than cols)
    rect = np.array([[0.9, 0.2], [0.1, 0.8], [0.5, 0.5]], dtype=np.float64)
    r_rect, c_rect = _hungarian_numpy(rect)
    assert len(r_rect) == 2
    assert set(zip(r_rect.tolist(), c_rect.tolist())) == {(1, 0), (0, 1)}

    outer = make_mask((20, 20, 80, 120))
    inner = make_mask((30, 30, 60, 80))
    assert mask_containment(inner, outer) == pytest.approx(1.0)
    assert is_duplicate_detection(
        (30, 30, 60, 80),
        inner,
        (20, 20, 80, 120),
        outer,
        dup_mask_iou_thresh=0.35,
        dup_containment_thresh=0.65,
        dup_box_iou_thresh=0.50,
    )

    # Motion gate rejects impossible jump when missed < continuity_frames
    f1 = make_orthogonal_feature(0)
    track = TrackQuery(
        track_id=1,
        pred_box=(10, 10, 40, 60),
        sam_mask=make_mask((10, 10, 40, 60)),
        ema_feature=f1,
        anchor_feature=f1,
        missed=0,
    )
    far_det = DetectionQuery(
        box=(260, 180, 290, 230),
        mask=make_mask((260, 180, 290, 230)),
        feature=f1,
    )
    aff = compute_pair_affinity(
        track,
        far_det,
        w_iou=0.45,
        w_app=0.35,
        w_motion=0.20,
        min_association_score=0.35,
        min_iou_gate=0.10,
        acceptance_threshold=0.75,
        motion_sigma=0.60,
        max_jump=100.0,
        continuity_frames=5,
    )
    assert not aff.feasible


def test_zero_person_initial_frame_then_later_arrival():
    tracker = MultiPersonTracker(frame_shape=FRAME_SHAPE)

    # Frame 0: empty scene -> 0 tracks emitted, SAM unseeded
    d0 = tracker.step(0, [])
    assert d0.emitted_tracks == []
    assert d0.to_register == []
    assert tracker.active_track_ids == []

    # Frame 1: low-confidence arrival (< confirm_high_conf) -> tentative only
    f1 = make_orthogonal_feature(1)
    d1 = tracker.step(1, [make_det((40, 40, 80, 120), confidence=0.40, feature=f1)])
    assert d1.emitted_tracks == []
    assert d1.to_register == []
    assert len(tracker.tentative_tracks) == 1

    # Frame 2: second consecutive detection confirms track_id=1 as NEW
    d2 = tracker.step(2, [make_det((42, 40, 82, 120), confidence=0.42, feature=f1)])
    assert [obs.track_id for obs in d2.emitted_tracks] == [1]
    assert d2.emitted_tracks[0].state == TrackingState.NEW
    assert len(d2.to_register) == 1 and d2.to_register[0][0] == 1
    assert len(tracker.tentative_tracks) == 0

    # Frame 3: transitions NEW -> TRACKED
    d3 = tracker.step(3, [make_det((44, 40, 84, 120), confidence=0.85, feature=f1)])
    assert d3.emitted_tracks[0].state == TrackingState.TRACKED


def test_tentative_track_expires_after_tentative_max_missed():
    tracker = MultiPersonTracker(
        {"multi_person": {"confirm_frames": 3, "confirm_high_conf": 0.9, "tentative_max_missed": 2}},
        frame_shape=FRAME_SHAPE,
    )
    tracker.step(0, [])
    f1 = make_orthogonal_feature(0)
    tracker.step(1, [make_det((20, 20, 60, 100), confidence=0.40, feature=f1)])
    assert len(tracker.tentative_tracks) == 1
    tracker.step(2, [])
    assert len(tracker.tentative_tracks) == 1  # missed=1 < 2
    tracker.step(3, [])
    assert len(tracker.tentative_tracks) == 0  # missed=2 -> pruned


def test_multiperson_initial_frame_and_new_arrival_duplicate_suppression():
    tracker = MultiPersonTracker(frame_shape=FRAME_SHAPE)
    f1 = make_orthogonal_feature(0)
    f2 = make_orthogonal_feature(1)
    f3 = make_orthogonal_feature(2)

    # Frame 0: 2 distinct people + 1 duplicate fragment of person 1
    b1 = (20, 40, 70, 160)
    b1_frag = (25, 45, 65, 100)  # contained inside b1
    b2 = (180, 50, 230, 170)
    d0 = tracker.step(
        0,
        [
            make_det(b1, confidence=0.92, feature=f1),
            make_det(b1_frag, confidence=0.60, feature=f1),
            make_det(b2, confidence=0.88, feature=f2),
        ],
    )
    assert [obs.track_id for obs in d0.emitted_tracks] == [1, 2]
    assert all(obs.state == TrackingState.NEW for obs in d0.emitted_tracks)
    assert [tid for tid, _ in d0.to_register] == [1, 2]

    # Frame 1: person 1 & 2 tracked + duplicate of person 2 + high-conf new person 3
    b3 = (100, 30, 140, 140)
    b2_dup = (182, 52, 228, 168)
    d1 = tracker.step(
        1,
        [
            make_det((22, 40, 72, 160), confidence=0.91, feature=f1),
            make_det(b2, confidence=0.89, feature=f2),
            make_det(b2_dup, confidence=0.65, feature=f2),
            make_det(b3, confidence=0.85, feature=f3),
        ],
        sam_masks={1: make_mask(b1), 2: make_mask(b2)},
    )
    states = {obs.track_id: obs.state for obs in d1.emitted_tracks}
    assert states == {1: TrackingState.TRACKED, 2: TrackingState.TRACKED, 3: TrackingState.NEW}
    assert [tid for tid, _ in d1.to_register] == [3]
    assert tracker.total_assigned_ids == 3


def test_crossing_persons_preserve_identities_with_hungarian():
    tracker = MultiPersonTracker(frame_shape=FRAME_SHAPE)
    f1 = make_orthogonal_feature(0)
    f2 = make_orthogonal_feature(1)

    # Person 1 moves left->right (y=30..130), Person 2 moves right->left (y=50..150)
    # At t=3 they cross around x=130..170 with significant box overlap.
    p1_xs = [50, 80, 110, 140, 170, 200, 230]
    p2_xs = [230, 200, 170, 140, 110, 80, 50]

    prev_m1 = None
    prev_m2 = None
    for t, (x1, x2) in enumerate(zip(p1_xs, p2_xs)):
        b1 = (x1, 30, x1 + 40, 130)
        b2 = (x2, 50, x2 + 40, 150)
        m1 = make_mask(b1)
        m2 = make_mask(b2)
        sam = {1: prev_m1, 2: prev_m2} if t > 0 else None
        directive = tracker.step(
            t,
            [
                make_det(b1, confidence=0.9, feature=f1, mask=m1),
                make_det(b2, confidence=0.9, feature=f2, mask=m2),
            ],
            sam_masks=sam,
        )
        by_id = {obs.track_id: obs for obs in directive.emitted_tracks}
        assert set(by_id.keys()) == {1, 2}
        assert by_id[1].box == b1
        assert by_id[2].box == b2
        prev_m1, prev_m2 = m1, m2


def test_partial_occlusion_freezes_ema_feature():
    tracker = MultiPersonTracker(frame_shape=FRAME_SHAPE)
    f1 = make_orthogonal_feature(0)
    f2 = make_orthogonal_feature(1)
    corrupted = make_orthogonal_feature(5)  # unrelated appearance during overlap

    b1 = (80, 40, 130, 160)
    b2_sep = (135, 40, 185, 160)
    tracker.step(0, [make_det(b1, feature=f1), make_det(b2_sep, feature=f2)])
    ema_before = tracker.active_tracks[1].ema_feature.copy()

    # Frame 1: Person 2 steps left and overlaps Person 1 heavily (box_iou > 0.20)
    b2_overlap = (95, 40, 145, 160)
    tracker.step(
        1,
        [
            make_det(b1, feature=corrupted),
            make_det(b2_overlap, feature=f2),
        ],
        sam_masks={1: make_mask(b1), 2: make_mask(b2_sep)},
    )
    np.testing.assert_allclose(tracker.active_tracks[1].ema_feature, ema_before)

    # Frame 2: Separated again -> EMA resumes updating toward new clean feature
    clean_shift = f1 * 0.9 + make_orthogonal_feature(3) * 0.1
    clean_shift /= np.linalg.norm(clean_shift)
    tracker.step(
        2,
        [
            make_det(b1, feature=clean_shift),
            make_det(b2_sep, feature=f2),
        ],
        sam_masks={1: make_mask(b1), 2: make_mask(b2_overlap)},
    )
    assert not np.allclose(tracker.active_tracks[1].ema_feature, ema_before)


def test_complete_occlusion_retention_and_recovery():
    tracker = MultiPersonTracker(frame_shape=FRAME_SHAPE)
    f1 = make_orthogonal_feature(0)
    f2 = make_orthogonal_feature(1)

    # Initialize both tracks moving toward crossing
    b1 = (130, 40, 180, 160)  # occluder (stationary foreground)
    b2_t0 = (90, 40, 140, 160)
    b2_t1 = (110, 40, 160, 160)
    tracker.step(0, [make_det(b1, feature=f1), make_det(b2_t0, feature=f2)])
    tracker.step(
        1,
        [make_det(b1, feature=f1), make_det(b2_t1, feature=f2)],
        sam_masks={1: make_mask(b1), 2: make_mask(b2_t0)},
    )
    ema2_before = tracker.active_tracks[2].ema_feature.copy()

    # Frames 2..6 (5 frames > lost_after=3): Track 2 completely occluded behind Track 1;
    # YOLO only detects Track 1, and SAM mask for Track 2 drifts/snaps onto Track 1.
    drifted_mask = make_mask(b1)
    for t in range(2, 7):
        d = tracker.step(
            t,
            [make_det(b1, feature=f1)],
            sam_masks={1: make_mask(b1), 2: drifted_mask},
        )
        by_id = {obs.track_id: obs for obs in d.emitted_tracks}
        assert by_id[1].state == TrackingState.TRACKED
        assert by_id[2].state == TrackingState.OCCLUDED
        # Drifted mask must be suppressed!
        assert by_id[2].mask is None
        assert by_id[2].mask_area == 0
        assert 2 in tracker.active_tracks
        assert 2 not in tracker.lost_tracks
        assert d.to_remove == []

    np.testing.assert_allclose(tracker.active_tracks[2].ema_feature, ema2_before)

    # Frame 7: Track 2 emerges to the right of Track 1 with shifted mask
    b2_reappear = (190, 40, 240, 160)
    m2_reappear = make_mask(b2_reappear)
    d7 = tracker.step(
        7,
        [
            make_det(b1, feature=f1),
            make_det(b2_reappear, feature=f2, mask=m2_reappear),
        ],
        sam_masks={1: make_mask(b1), 2: drifted_mask},
    )
    by_id7 = {obs.track_id: obs for obs in d7.emitted_tracks}
    assert by_id7[2].state == TrackingState.REENTERED
    assert any(tid == 2 for tid, _ in d7.to_reseed)

    # Frame 8: REENTERED transitions back to TRACKED
    d8 = tracker.step(
        8,
        [
            make_det(b1, feature=f1),
            make_det((200, 40, 250, 160), feature=f2),
        ],
        sam_masks={1: make_mask(b1), 2: m2_reappear},
    )
    assert {obs.track_id: obs.state for obs in d8.emitted_tracks}[2] == TrackingState.TRACKED


def test_missed_detections_sam_only_patience_and_lost_transition():
    tracker = MultiPersonTracker(
        {"lost_after": 3, "multi_person": {"sam_only_patience": 2}},
        frame_shape=FRAME_SHAPE,
    )
    f1 = make_orthogonal_feature(0)
    b1 = (100, 50, 150, 160)
    m1 = make_mask(b1)

    tracker.step(0, [make_det(b1, feature=f1, mask=m1)])

    # Frames 1 & 2: no YOLO detections, SAM mask valid -> kept within sam_only_patience=2
    for t in (1, 2):
        d = tracker.step(t, [], sam_masks={1: m1})
        assert len(d.emitted_tracks) == 1
        assert d.emitted_tracks[0].state == TrackingState.TRACKED
        assert d.emitted_tracks[0].confidence is None
        assert d.emitted_tracks[0].mask is not None

    # Frames 3 & 4: sam_only_patience exhausted, missed increments (1, 2 < lost_after=3)
    for t in (3, 4):
        d = tracker.step(t, [], sam_masks={1: m1})
        assert d.emitted_tracks == []
        assert 1 in tracker.active_tracks

    # Frame 5: missed == 3 >= lost_after -> transitions to LOST, NOT emitted, NOT removed
    d5 = tracker.step(5, [], sam_masks={1: m1})
    assert d5.emitted_tracks == []
    assert d5.to_remove == []
    assert 1 not in tracker.active_tracks
    assert 1 in tracker.lost_tracks
    assert tracker.lost_tracks[1].state == TrackingState.LOST


def test_border_exit_and_reentry_from_exited_and_lost():
    # --- Part A: Border exit -> EXITED + to_remove + ExitedTrackGallery -> Re-entry via to_register ---
    tracker = MultiPersonTracker(
        {
            "lost_after": 3,
            "multi_person": {
                "exit_border_px": 15,
                "exit_border_frames": 3,
                "sam_only_patience": 3,
                "reid_threshold": 0.78,
            },
        },
        frame_shape=FRAME_SHAPE,
    )
    f1 = make_orthogonal_feature(0)
    tracker.step(0, [make_det((40, 60, 80, 160), feature=f1)])
    tracker.step(
        1,
        [make_det((20, 60, 60, 160), feature=f1)],
        sam_masks={1: make_mask((40, 60, 80, 160))},
    )
    tracker.step(
        2,
        [make_det((2, 60, 42, 160), feature=f1)],
        sam_masks={1: make_mask((20, 60, 60, 160))},
    )
    # Track 1 has vx < 0 and x1 <= 15; now detections stop and SAM mask shrinks/empties
    d3 = tracker.step(3, [], sam_masks={1: make_mask((0, 60, 20, 160))})
    d4 = tracker.step(4, [], sam_masks={1: make_mask((0, 60, 10, 160))})
    assert d3.to_remove == [] and d4.to_remove == []

    d5 = tracker.step(5, [], sam_masks={1: np.zeros(FRAME_SHAPE, dtype=bool)})
    assert d5.to_remove == [1]
    assert d5.emitted_tracks == []
    assert 1 not in tracker.active_tracks
    assert 1 in tracker.exited_gallery
    assert tracker.exited_gallery.get(1).exited_at_border is True

    # Re-enter on frame 7 near the left border -> reactivated via to_register with track_id=1
    reenter_box = (8, 60, 48, 160)
    d7 = tracker.step(7, [make_det(reenter_box, feature=f1)], sam_masks={})
    assert len(d7.emitted_tracks) == 1
    assert d7.emitted_tracks[0].track_id == 1
    assert d7.emitted_tracks[0].state == TrackingState.REENTERED
    assert [tid for tid, _ in d7.to_register] == [1]
    assert d7.to_reseed == []
    assert 1 not in tracker.exited_gallery

    # Next matched frame transitions REENTERED -> TRACKED
    d8 = tracker.step(
        8,
        [make_det((20, 60, 60, 160), feature=f1)],
        sam_masks={1: make_mask(reenter_box)},
    )
    assert d8.emitted_tracks[0].state == TrackingState.TRACKED

    # --- Part B: Re-entry from LOST -> to_reseed, and max_lost_frames expiry -> EXITED ---
    tracker2 = MultiPersonTracker(
        {
            "lost_after": 2,
            "multi_person": {"sam_only_patience": 0, "max_lost_frames": 5},
        },
        frame_shape=FRAME_SHAPE,
    )
    f2 = make_orthogonal_feature(2)
    f3 = make_orthogonal_feature(3)
    tracker2.step(
        0,
        [
            make_det((80, 50, 120, 150), feature=f2),
            make_det((200, 50, 240, 150), feature=f3),
        ],
    )
    # Both tracks missing for 2 frames -> LOST
    tracker2.step(1, [], sam_masks={})
    d2_lost = tracker2.step(2, [], sam_masks={})
    assert sorted(tracker2.lost_tracks.keys()) == [1, 2]
    assert d2_lost.to_remove == []

    # Track 1 reappears on frame 3 -> Stage 2 re-ID from LOST schedules to_reseed (not to_register)
    d3_reid = tracker2.step(
        3,
        [make_det((85, 50, 125, 150), feature=f2)],
        sam_masks={},
    )
    assert len(d3_reid.emitted_tracks) == 1
    assert d3_reid.emitted_tracks[0].track_id == 1
    assert d3_reid.emitted_tracks[0].state == TrackingState.REENTERED
    assert [tid for tid, _ in d3_reid.to_reseed] == [1]
    assert d3_reid.to_register == []

    # Track 2 remains missing until frame 5 (missed == 5 == max_lost_frames) -> EXITED + to_remove
    tracker2.step(4, [make_det((85, 50, 125, 150), feature=f2)], sam_masks={1: make_mask((85, 50, 125, 150))})
    d5_exp = tracker2.step(5, [make_det((85, 50, 125, 150), feature=f2)], sam_masks={1: make_mask((85, 50, 125, 150))})
    assert d5_exp.to_remove == [2]
    assert 2 not in tracker2.lost_tracks
    assert 2 in tracker2.exited_gallery
    assert tracker2.exited_gallery.get(2).exited_at_border is False


def test_stage2_ambiguity_margin_blocks_ties_and_allows_single_candidate():
    base = make_orthogonal_feature(0)
    near_tie = base * 0.995 + make_orthogonal_feature(1) * 0.099
    near_tie /= np.linalg.norm(near_tie)

    c1 = TrackQuery(1, (50, 50, 90, 150), None, base, base, missed=10, is_exited=True)
    c2 = TrackQuery(2, (150, 50, 190, 150), None, near_tie, near_tie, missed=10, is_exited=True)
    det = DetectionQuery((60, 50, 100, 150), None, base)

    # Ambiguous tie between c1 (1.0) and c2 (~0.995) < margin 0.05 -> rejected
    res_tie = associate_stage2(
        [c1, c2],
        [det],
        reid_threshold=0.78,
        ambiguity_margin=0.05,
        motion_sigma=0.60,
        max_jump=100.0,
        continuity_frames=5,
    )
    assert res_tie.matches == []

    # Single feasible candidate -> second_best_cos is None -> passes margin automatically
    res_single = associate_stage2(
        [c1],
        [det],
        reid_threshold=0.78,
        ambiguity_margin=0.05,
        motion_sigma=0.60,
        max_jump=100.0,
        continuity_frames=5,
    )
    assert len(res_single.matches) == 1
    assert res_single.matches[0].second_best_cosine is None
