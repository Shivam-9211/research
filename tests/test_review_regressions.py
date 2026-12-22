"""Regression tests for bugs fixed and features added during the code review audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.main import main as cli_main
from src.metrics_multi import evaluate_multi
from src.mots_dataset import MOTSFrameGT, MOTSSequenceDataset, encode_coco_rle
from src.multi_association import (
    DetectionQuery,
    TrackQuery,
    compute_pair_affinity,
    is_duplicate_detection,
)
from src.multi_sam import FrameSource, MultiPersonSAMRunner
from src.multi_tracker import Detection, MultiPersonTracker, TrackingState
from src.tracking_output import (
    MULTI_CSV_COLUMNS,
    MultiFrameOutput,
    PreviewWindow,
    _format_fps,
    clean_run_directory,
)
from src.tune import run_tuning
from src.video import VideoInfo, open_video


def _rect(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m


def test_duplicate_detection_prefers_masks_over_box_overlap():
    # Two diagonally offset silhouettes whose bounding boxes overlap >= 0.50
    # while mask IoU < 0.35 and containment < 0.65 (seen in MOTSChallenge 0005/0002).
    h, w = 60, 60
    box_a = (10, 10, 40, 40)
    box_b = (14, 14, 44, 44)  # box_iou = 26*26 / (900 + 900 - 676) = 0.601

    mask_a = np.zeros((h, w), dtype=bool)
    mask_a[10:40, 10:20] = True  # left vertical bar (300 px)
    mask_a[10:15, 10:40] = True  # top horizontal bar

    mask_b = np.zeros((h, w), dtype=bool)
    mask_b[14:44, 34:44] = True  # right vertical bar (300 px)
    mask_b[39:44, 14:44] = True  # bottom horizontal bar

    # With both masks non-empty, distinct silhouettes are NOT duplicates
    assert not is_duplicate_detection(
        box_b, mask_b, box_a, mask_a,
        dup_mask_iou_thresh=0.35,
        dup_containment_thresh=0.65,
        dup_box_iou_thresh=0.50,
    )
    # Without masks, box_iou fallback treats them as duplicates
    assert is_duplicate_detection(
        box_b, None, box_a, None,
        dup_mask_iou_thresh=0.35,
        dup_containment_thresh=0.65,
        dup_box_iou_thresh=0.50,
    )


def test_pair_affinity_renormalizes_when_appearance_missing():
    h, w = 64, 64
    box = (10, 10, 30, 50)
    m = _rect(h, w, box)
    track = TrackQuery(track_id=1, pred_box=box, sam_mask=m, ema_feature=None, anchor_feature=None, missed=0)
    det = DetectionQuery(box=box, mask=m, feature=None, confidence=0.8)
    aff = compute_pair_affinity(
        track,
        det,
        w_iou=0.45,
        w_app=0.35,
        w_motion=0.20,
        min_association_score=0.35,
        min_iou_gate=0.10,
        acceptance_threshold=0.75,
        motion_sigma=0.60,
        max_jump=50.0,
        continuity_frames=5,
    )
    assert aff.raw_cosine is None
    assert aff.feasible is True
    assert aff.score == pytest.approx(1.0)


def test_tracker_velocity_dt_and_sam_only_overlap_guard():
    h, w = 100, 160
    tracker = MultiPersonTracker({"multi_person": {"sam_only_patience": 3}}, frame_shape=(h, w))
    feat_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b0 = (20, 20, 50, 80)
    tracker.step(0, [Detection(box=b0, confidence=0.9, mask=_rect(h, w, b0), feature=feat_a)])

    # Frame 1 & 2: SAM-only tracks moving +10 px/frame right
    b1 = (30, 20, 60, 80)
    b2 = (40, 20, 70, 80)
    tracker.step(1, [], sam_masks={1: _rect(h, w, b1)})
    tracker.step(2, [], sam_masks={1: _rect(h, w, b2)})

    # Frame 3: YOLO re-detects at +10 px from frame 2 -> inst_vx must be ~10.0 (not 10/3!)
    b3 = (50, 20, 80, 80)
    tracker.step(3, [Detection(box=b3, confidence=0.9, mask=_rect(h, w, b3), feature=feat_a)], sam_masks={1: _rect(h, w, b2)})
    assert tracker.active_tracks[1].vx == pytest.approx(7.0, abs=0.2)  # beta=0.7 * 10.0

    # Two tracks lose YOLO simultaneously while Track 2's SAM mask collapses onto Track 1
    tracker2 = MultiPersonTracker({"multi_person": {"sam_only_patience": 3}}, frame_shape=(h, w))
    feat_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ba = (10, 20, 40, 80)
    bb = (90, 20, 120, 80)
    tracker2.step(0, [
        Detection(box=ba, confidence=0.9, mask=_rect(h, w, ba), feature=feat_a),
        Detection(box=bb, confidence=0.9, mask=_rect(h, w, bb), feature=feat_b),
    ])
    d1 = tracker2.step(1, [], sam_masks={1: _rect(h, w, ba), 2: _rect(h, w, ba)})
    by_id = {obs.track_id: obs for obs in d1.emitted_tracks}
    assert by_id[1].state == TrackingState.TRACKED
    # Track 2 collided with Track 1's SAM-only mask, so it must NOT emit a duplicate mask;
    # because Track 2's predicted box (90..120) does not overlap Track 1 (10..40), it counts as missed.
    assert 2 not in by_id
    assert tracker2.active_tracks[2].missed == 1


def test_frame_source_fps_validation_and_video_fps_preservation(tmp_path):
    jpeg_dir = tmp_path / "jpegs"
    jpeg_dir.mkdir()
    cv2.imwrite(str(jpeg_dir / "000001.jpg"), np.zeros((32, 48, 3), dtype=np.uint8))

    for bad_fps in (0.0, -14.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            FrameSource(jpeg_dir, default_fps=bad_fps)

    # Image dir honors input_fps=14.0
    with FrameSource(jpeg_dir, default_fps=14.0) as src:
        assert src.info.fps == pytest.approx(14.0)

    # Video file ignores default_fps and preserves original container FPS
    vid = tmp_path / "src_10fps.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (48, 32))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((32, 48, 3), dtype=np.uint8))
    writer.release()

    with FrameSource(vid, default_fps=14.0) as src:
        assert src.info.fps == pytest.approx(10.0)


def test_runner_prune_memory_bounds_mask_inputs_and_preserves_cond_frames():
    from test_multi_smoke import FakeImagePredictor, FakeVideoPredictor

    h, w = 48, 64
    info = VideoInfo(fps=14.0, width=w, height=h, frame_count=None)
    cfg = {"multi_person": {"sam_history_window": 2, "frame_cache_size": 3}}
    vp = FakeVideoPredictor(image_size=16)
    ip = FakeImagePredictor(h, w)
    runner = MultiPersonSAMRunner(
        cfg,
        "cpu",
        video_info=info,
        detector=lambda _f: iter(()),
        features=lambda _r: None,
        video_predictor=vp,
        image_predictor=ip,
    )
    st = runner.inference_state
    st["output_dict_per_obj"][0] = {
        "cond_frame_outputs": {0: {"pred_masks": torch.zeros(1, 1, 2, 2)}},
        "non_cond_frame_outputs": {1: {}, 2: {}, 5: {}},
    }
    st["mask_inputs_per_obj"][0] = {0: torch.zeros(1), 1: torch.zeros(1), 5: torch.zeros(1)}
    st["point_inputs_per_obj"][0] = {0: {}, 1: {}, 5: {}}
    st["frames_tracked_per_obj"][0] = {0: {}, 1: {}, 5: {}}

    runner._prune_memory(frame_idx=5)  # cutoff = 3
    assert set(st["output_dict_per_obj"][0]["non_cond_frame_outputs"].keys()) == {5}
    assert set(st["mask_inputs_per_obj"][0].keys()) == {0, 5}
    assert set(st["point_inputs_per_obj"][0].keys()) == {0, 5}
    assert set(st["frames_tracked_per_obj"][0].keys()) == {0, 5}


def test_clean_run_directory_and_output_guards(tmp_path):
    run_dir = tmp_path / "reused"
    (run_dir / "masks").mkdir(parents=True)
    (run_dir / "masks" / "000029.png").write_bytes(b"stale")
    (run_dir / "evaluation.json").write_text("{}", encoding="utf-8")
    (run_dir / "unrelated_note.txt").write_text("keep me", encoding="utf-8")

    clean_run_directory(run_dir)
    assert not (run_dir / "masks").exists()
    assert not (run_dir / "evaluation.json").exists()
    assert (run_dir / "unrelated_note.txt").read_text(encoding="utf-8") == "keep me"

    assert _format_fps(0.0414) == "0.04"
    assert _format_fps(14.0) == "14.0"

    info = VideoInfo(fps=14.0, width=32, height=24, frame_count=1)
    from src.multi_tracker import TrackObservation

    with MultiFrameOutput(run_dir, info, save_masks=True) as writer:
        # Wrong mask shape rejected
        with pytest.raises(ValueError, match="Mask shape"):
            writer.write(
                0,
                np.zeros((24, 32, 3), dtype=np.uint8),
                [TrackObservation(1, TrackingState.NEW, (0, 0, 4, 4), np.ones((10, 10), dtype=bool), 100, 0.9)],
            )
        # track_id > 65535 rejected before uint16 overflow
        with pytest.raises(ValueError, match="16-bit PNG"):
            writer.write(
                0,
                np.zeros((24, 32, 3), dtype=np.uint8),
                [TrackObservation(70000, TrackingState.NEW, (0, 0, 4, 4), _rect(24, 32, (0, 0, 4, 4)), 16, 0.9)],
            )


def test_preview_window_and_cli_input_fps_and_stale_cleanup(tmp_path, monkeypatch):
    # Test PreviewWindow Q/Esc/cv2.error handling
    events = {"named": [], "resized": [], "destroyed": [], "shown": 0}
    key_seq = iter([ord("a"), ord("q")])

    monkeypatch.setattr(cv2, "namedWindow", lambda name, flag: events["named"].append((name, flag)))
    monkeypatch.setattr(cv2, "resizeWindow", lambda name, w, h: events["resized"].append((w, h)))
    monkeypatch.setattr(cv2, "imshow", lambda name, img: events.__setitem__("shown", events["shown"] + 1))
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: next(key_seq, 255))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda _n, _p: 1.0)
    monkeypatch.setattr(cv2, "destroyWindow", lambda name: events["destroyed"].append(name))

    pw = PreviewWindow("test_prev", 1920, 1080)
    assert pw.active is True
    assert events["named"][0][1] == cv2.WINDOW_NORMAL
    assert events["resized"][0] == (1280, 720)
    dummy = np.zeros((48, 64, 3), dtype=np.uint8)
    assert pw.show(dummy) is True
    assert pw.show(dummy) is False  # pressed 'q'
    assert len(events["destroyed"]) == 1

    # CLI test: --preview closes on Esc after frame 0, continues saving all 3 frames at --input-fps 14, cleans stale masks
    jpeg_dir = tmp_path / "seq0005"
    jpeg_dir.mkdir()
    for i in range(1, 4):
        cv2.imwrite(str(jpeg_dir / f"{i:06d}.jpg"), np.full((48, 64, 3), i * 30, dtype=np.uint8))

    out_dir = tmp_path / "out_preview"
    (out_dir / "masks").mkdir(parents=True)
    (out_dir / "masks" / "000099.png").write_bytes(b"stale")
    (out_dir / "evaluation.json").write_text("{}", encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("device: cpu\n", encoding="utf-8")

    class StubRunner:
        def __init__(self, config, device, *, video_info, sam_checkpoint=None, seekable_paths=None):
            self.tracker = MultiPersonTracker(config, frame_shape=(video_info.height, video_info.width))
            self.h, self.w = video_info.height, video_info.width

        def process_frame(self, frame_idx, bgr_frame):
            return self.tracker.step(
                frame_idx,
                [Detection(box=(8, 8, 28, 36), confidence=0.9, mask=_rect(self.h, self.w, (8, 8, 28, 36)))],
            )

    monkeypatch.setattr("src.main.MultiPersonSAMRunner", StubRunner)
    esc_keys = iter([27])
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: next(esc_keys, 255))

    cli_main([
        "track-multi",
        str(jpeg_dir),
        "--output", str(out_dir),
        "--config", str(cfg_path),
        "--device", "cpu",
        "--input-fps", "14",
        "--max-frames", "3",
        "--save-masks",
        "--preview",
    ])

    assert not (out_dir / "masks" / "000099.png").exists()
    assert not (out_dir / "evaluation.json").exists()
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["video_info"]["fps"] == pytest.approx(14.0)
    assert run_meta["input_fps_source"] == "cli_input_fps"
    assert run_meta["preview"] is True
    assert run_meta["frames_processed"] == 3
    with open_video(out_dir / "annotated.mp4") as (vinfo, frames):
        assert vinfo.fps == pytest.approx(14.0)
        assert sum(1 for _ in frames) == 3

    # Passing --input-fps on a video file must preserve the original video FPS
    vid_path = tmp_path / "orig_12fps.avi"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48))
    assert vw.isOpened()
    for i in range(2):
        vw.write(np.full((48, 64, 3), 20 + i * 20, dtype=np.uint8))
    vw.release()

    vid_out = tmp_path / "out_video_fps"
    cli_main([
        "track-multi",
        str(vid_path),
        "--output", str(vid_out),
        "--config", str(cfg_path),
        "--device", "cpu",
        "--input-fps", "14",
    ])
    vmeta = json.loads((vid_out / "run.json").read_text(encoding="utf-8"))
    assert vmeta["input_fps_source"] == "video_metadata"
    assert vmeta["video_info"]["fps"] == pytest.approx(12.0)


def test_evaluate_multi_skips_fully_ignored_gt_and_rejects_duplicates(tmp_path):
    h, w = 20, 20
    ign = _rect(h, w, (0, 0, 10, 10))
    gt_ignored = _rect(h, w, (2, 2, 8, 8))  # 100% inside ignore_mask
    gt_vis = _rect(h, w, (12, 12, 18, 18))
    gt_frames = [
        MOTSFrameGT(0, 1, None, {2001: gt_ignored, 2002: gt_vis}, {2001: (2, 2, 8, 8), 2002: (12, 12, 18, 18)}, ign)
    ]

    run_dir = tmp_path / "eval_ign"
    (run_dir / "masks").mkdir(parents=True)
    pm = np.zeros((h, w), dtype=np.uint16)
    pm[gt_vis] = 1
    ok, buf = cv2.imencode(".png", pm)
    assert ok
    (run_dir / "masks" / "000000.png").write_bytes(buf.tobytes())
    (run_dir / "tracking.csv").write_text(
        ",".join(MULTI_CSV_COLUMNS) + "\n"
        "0,0.0,1,0.9,0.9,,TRACKED,12,12,18,18,36,0.1,10.0,1.0,1.0,1.0\n",
        encoding="utf-8",
    )
    report = evaluate_multi(run_dir, gt_frames)
    assert report["tp"] == 1 and report["fn"] == 0 and report["detection_recall"] == pytest.approx(1.0)
    assert report["total_gt_tracks"] == 1

    dup_dir = tmp_path / "eval_dup"
    dup_dir.mkdir()
    (dup_dir / "tracking.csv").write_text(
        ",".join(MULTI_CSV_COLUMNS) + "\n"
        "0,0.0,1,0.9,0.9,,TRACKED,12,12,18,18,36,0.1,10.0,1.0,1.0,1.0\n"
        "0,0.0,1,0.8,0.8,,TRACKED,12,12,18,18,36,0.1,10.0,1.0,1.0,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate active prediction"):
        evaluate_multi(dup_dir, gt_frames)


def test_mots_dataset_accepts_jpeg_and_leakage_guards(tmp_path):
    root = tmp_path / "mots"
    (root / "train" / "images" / "0005").mkdir(parents=True)
    (root / "train" / "instances" / "0005").mkdir(parents=True)
    cv2.imwrite(str(root / "train" / "images" / "0005" / "000001.jpeg"), np.zeros((16, 16, 3), dtype=np.uint8))
    m = _rect(16, 16, (2, 2, 8, 8))
    png = np.zeros((16, 16), dtype=np.uint16)
    png[m] = 2001
    ok, buf = cv2.imencode(".png", png)
    assert ok
    (root / "train" / "instances" / "0005" / "000001.png").write_bytes(buf.tobytes())

    ds = MOTSSequenceDataset(root, "0005", source="png")
    assert len(ds) == 1
    assert ds[0].image_path is not None and ds[0].image_path.suffix == ".jpeg"

    # Leakage guard refuses held-out test sequence 0011 in tuning
    with pytest.raises(ValueError, match="held-out test sequence"):
        run_tuning(
            config_path=Path("configs/default.yaml"),
            mots_root=root,
            train_clips=[("0011", 0, 10)],
            val_seq="0009",
            val_start_frame=0,
            val_max_frames=10,
            top_k=1,
            device_req="cpu",
            output_dir=tmp_path / "tune_guard",
        )


def test_requirements_includes_scipy():
    reqs = Path("requirements.txt").read_text(encoding="utf-8")
    assert "scipy==" in reqs


def test_finetune_scan_windows_uses_actual_jpeg_stems(tmp_path):
    from src.finetune import _scan_sequence_windows

    root = tmp_path / "mots"
    seq_dir = root / "train" / "images" / "0005"
    inst_dir = root / "train" / "instances" / "0005"
    txt_dir = root / "train" / "instances_txt"
    seq_dir.mkdir(parents=True)
    inst_dir.mkdir(parents=True)
    txt_dir.mkdir(parents=True)

    h, w = 32, 32
    m = _rect(h, w, (4, 4, 24, 24))
    rle = encode_coco_rle(m)
    lines = []
    # Non-1-based stems starting at 000010
    for fnum in range(10, 15):
        cv2.imwrite(str(seq_dir / f"{fnum:06d}.jpg"), np.zeros((h, w, 3), dtype=np.uint8))
        png = np.zeros((h, w), dtype=np.uint16)
        png[m] = 2001
        ok, buf = cv2.imencode(".png", png)
        assert ok
        (inst_dir / f"{fnum:06d}.png").write_bytes(buf.tobytes())
        if fnum != 12:  # absent on frame 12 -> occlusion window
            lines.append(f"{fnum} 2001 2 {h} {w} {rle}")
    (txt_dir / "0005.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    wins = _scan_sequence_windows(root, "0005", window_len=4, max_windows=2, max_instances=2, stride=1, min_frame0_area=16)
    assert len(wins) >= 1
    assert wins[0].has_occlusion is True
    assert wins[0].instance_ids == (2001,)


def test_multi_output_reports_tracking_json_write_failure(tmp_path):
    info = VideoInfo(fps=10.0, width=32, height=24, frame_count=1)
    with pytest.raises(OSError):
        with MultiFrameOutput(tmp_path, info):
            (tmp_path / "tracking.json").mkdir()


def test_multi_evaluation_rejects_mismatched_mask_resolution():
    from src.metrics_multi import _mask_iou_cropped

    gt = np.ones((20, 20), dtype=bool)
    pred = np.ones((10, 10), dtype=bool)
    with pytest.raises(ValueError, match="resolution"):
        _mask_iou_cropped(gt, (0, 0, 20, 20), 400,
                          pred, (0, 0, 10, 10), 100)


def test_mots_png_rejects_8bit_instance_map(tmp_path):
    from src.mots_dataset import load_mots_png

    path = tmp_path / "invalid.png"
    assert cv2.imwrite(str(path), np.zeros((20, 20), dtype=np.uint8))
    with pytest.raises(ValueError, match="16-bit"):
        load_mots_png(path)
