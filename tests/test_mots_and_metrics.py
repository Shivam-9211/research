"""Tests for MOTSChallenge dataset loading, pure-Python COCO RLE decoding, and multi-person metrics."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluate import main as evaluate_main
from src.metrics_multi import evaluate_multi
from src.mots_dataset import (
    ALL_SEQS,
    TEST_SEQS,
    TRAIN_SEQS,
    VAL_SEQS,
    MOTSFrameGT,
    MOTSSequenceDataset,
    decode_coco_rle,
    encode_coco_rle,
    load_mots_ground_truth,
    load_mots_png,
)

MOTS_ROOT = Path("data/raw/MOTSChallenge")


def _write_16bit_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr.astype(np.uint16))
    assert ok
    path.write_bytes(buf.tobytes())


def _write_multi_run(
    run_dir: Path,
    frame_rows: list[dict],
    frame_times: dict[int, float] | None = None,
    masks_by_frame: dict[int, np.ndarray] | None = None,
    write_json: bool = True,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
    ]
    with (run_dir / "tracking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in frame_rows:
            t = int(row["frame_index"])
            pt = row.get("processing_time")
            if pt is None and frame_times is not None and t in frame_times:
                pt = frame_times[t]
            fps = (1.0 / pt) if (pt is not None and pt > 0) else None
            writer.writerow(
                {
                    "frame_index": t,
                    "timestamp": t / 10.0,
                    "track_id": row["track_id"],
                    "detection_confidence": row.get("confidence", 0.9),
                    "similarity_score": row.get("similarity_score", 0.95),
                    "second_best_similarity": row.get("second_best_similarity", ""),
                    "tracking_state": row.get("tracking_state", "TRACKED"),
                    "x1": row.get("x1", ""),
                    "y1": row.get("y1", ""),
                    "x2": row.get("x2", ""),
                    "y2": row.get("y2", ""),
                    "mask_area": row.get("mask_area", ""),
                    "processing_time": "" if pt is None else pt,
                    "processing_fps": "" if fps is None else fps,
                }
            )

    if write_json and frame_times is not None:
        frames_json = []
        for t in sorted(frame_times.keys()):
            pt = frame_times[t]
            tracks_t = [r for r in frame_rows if int(r["frame_index"]) == t]
            frames_json.append(
                {
                    "frame_index": t,
                    "timestamp": t / 10.0,
                    "processing_time": pt,
                    "processing_fps": (1.0 / pt) if pt > 0 else None,
                    "tracks": tracks_t,
                }
            )
        (run_dir / "tracking.json").write_text(
            json.dumps({"frames": frames_json}, indent=2), encoding="utf-8"
        )

    if masks_by_frame is not None:
        for t, mask_img in masks_by_frame.items():
            _write_16bit_png(run_dir / "masks" / f"{t:06d}.png", mask_img)


def test_rle_roundtrip_and_splits():
    assert TRAIN_SEQS == ("0005", "0002")
    assert VAL_SEQS == ("0009",)
    assert TEST_SEQS == ("0011",)
    assert ALL_SEQS == ("0002", "0005", "0009", "0011")

    empty = np.zeros((17, 23), dtype=bool)
    assert np.array_equal(decode_coco_rle(encode_coco_rle(empty), 17, 23), empty)

    full = np.ones((11, 13), dtype=bool)
    assert np.array_equal(decode_coco_rle(encode_coco_rle(full), 11, 13), full)

    rng = np.random.default_rng(42)
    pattern = rng.random((37, 53)) > 0.65
    pattern[0, 0] = True
    pattern[-1, -1] = True
    decoded = decode_coco_rle(encode_coco_rle(pattern), 37, 53)
    assert decoded.dtype == bool
    assert np.array_equal(decoded, pattern)


@pytest.mark.skipif(not MOTS_ROOT.is_dir(), reason="Local MOTSChallenge dataset not present")
def test_mots_rle_matches_png_exact_on_0005_and_splits():
    # Verify single frame 0005/000001.png pixel-for-pixel
    png_path = MOTS_ROOT / "train" / "instances" / "0005" / "000001.png"
    png_inst, png_ign = load_mots_png(png_path)
    assert set(png_inst.keys()) == {2001, 2002, 2117, 2125, 2150}
    assert png_ign.any()

    png_ds = MOTSSequenceDataset(MOTS_ROOT, "0005", start_frame=0, max_frames=10, source="png")
    rle_ds = MOTSSequenceDataset(MOTS_ROOT, "0005", start_frame=0, max_frames=10, source="rle")
    assert len(png_ds) == len(rle_ds) == 10
    assert png_ds.total_sequence_frames == 837

    for pf, rf in zip(png_ds, rle_ds):
        assert pf.frame_index == rf.frame_index
        assert pf.frame_num_1based == rf.frame_num_1based
        assert set(pf.instances.keys()) == set(rf.instances.keys())
        assert all(2000 <= k < 3000 for k in pf.instances)
        assert np.array_equal(pf.ignore_mask, rf.ignore_mask)
        for pid in pf.instances:
            assert np.array_equal(pf.instances[pid], rf.instances[pid])
            assert pf.boxes[pid] == rf.boxes[pid]

    # Verify start_frame offset and all 4 split sequences load cleanly
    clip = MOTSSequenceDataset(MOTS_ROOT, "0005", start_frame=100, max_frames=3, source="rle")
    assert [f.frame_index for f in clip] == [0, 1, 2]
    assert [f.frame_num_1based for f in clip] == [101, 102, 103]

    for seq in ALL_SEQS:
        ds = MOTSSequenceDataset(MOTS_ROOT, seq, start_frame=0, max_frames=2, source="png")
        assert len(ds) == 2
        assert ds[0].image_path is not None and ds[0].image_path.is_file()


def test_evaluate_multi_perfect_and_json_timing_with_empty_frame(tmp_path):
    h, w = 24, 24
    m1 = np.zeros((h, w), dtype=bool)
    m1[2:8, 2:8] = True
    m2 = np.zeros((h, w), dtype=bool)
    m2[12:20, 10:18] = True

    # Frame 0: empty (0 tracks), Frame 1: track 2001 + 2002, Frame 2: track 2001 + 2002
    gt_frames = [
        MOTSFrameGT(0, 1, None, {}, {}, np.zeros((h, w), dtype=bool)),
        MOTSFrameGT(1, 2, None, {2001: m1, 2002: m2}, {2001: (2, 2, 8, 8), 2002: (10, 12, 18, 20)}, np.zeros((h, w), dtype=bool)),
        MOTSFrameGT(2, 3, None, {2001: m1, 2002: m2}, {2001: (2, 2, 8, 8), 2002: (10, 12, 18, 20)}, np.zeros((h, w), dtype=bool)),
    ]

    pred_mask_12 = np.zeros((h, w), dtype=np.uint16)
    pred_mask_12[m1] = 1
    pred_mask_12[m2] = 2

    rows = [
        {"frame_index": 1, "track_id": 1, "tracking_state": "NEW", "x1": 2, "y1": 2, "x2": 8, "y2": 8, "mask_area": int(m1.sum())},
        {"frame_index": 1, "track_id": 2, "tracking_state": "NEW", "x1": 10, "y1": 12, "x2": 18, "y2": 20, "mask_area": int(m2.sum())},
        {"frame_index": 2, "track_id": 1, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 8, "y2": 8, "mask_area": int(m1.sum())},
        {"frame_index": 2, "track_id": 2, "tracking_state": "TRACKED", "x1": 10, "y1": 12, "x2": 18, "y2": 20, "mask_area": int(m2.sum())},
        # LOST, EXITED, and zero-area OCCLUDED rows must be ignored cleanly
        {"frame_index": 2, "track_id": 99, "tracking_state": "LOST", "x1": 0, "y1": 0, "x2": 5, "y2": 5, "mask_area": 0},
        {"frame_index": 2, "track_id": 98, "tracking_state": "EXITED", "x1": 0, "y1": 0, "x2": 5, "y2": 5, "mask_area": 0},
        {"frame_index": 2, "track_id": 97, "tracking_state": "OCCLUDED", "x1": 0, "y1": 0, "x2": 5, "y2": 5, "mask_area": 0},
    ]
    run_dir = tmp_path / "perfect_run"
    _write_multi_run(
        run_dir,
        rows,
        frame_times={0: 0.25, 1: 0.25, 2: 0.50},
        masks_by_frame={1: pred_mask_12, 2: pred_mask_12},
        write_json=True,
    )

    report = evaluate_multi(run_dir, gt_frames, iou_threshold=0.5)
    assert report["matching_mode"] == "mask_iou"
    assert report["mean_mask_iou"] == pytest.approx(1.0)
    assert report["mean_box_iou"] == pytest.approx(1.0)
    assert report["detection_precision"] == pytest.approx(1.0)
    assert report["detection_recall"] == pytest.approx(1.0)
    assert report["detection_f1"] == pytest.approx(1.0)
    assert report["idf1"] == pytest.approx(1.0)
    assert report["idp"] == pytest.approx(1.0)
    assert report["idr"] == pytest.approx(1.0)
    assert report["hota"] == pytest.approx(1.0)
    assert report["deta"] == pytest.approx(1.0)
    assert report["assa"] == pytest.approx(1.0)
    assert report["idsw"] == 0
    assert report["mean_new_person_delay_frames"] == pytest.approx(0.0)
    assert report["median_new_person_delay_frames"] == pytest.approx(0.0)
    assert report["undetected_new_persons"] == 0
    assert report["all_tracks_mean_delay_frames"] == pytest.approx(0.0)
    # 3 timed frames summing to 1.0s (including empty frame 0 from tracking.json)
    assert report["processing_fps"] == pytest.approx(3.0)
    assert report["mean_frame_time_s"] == pytest.approx(1.0 / 3.0)


def test_evaluate_multi_idsw_across_gaps_and_delay(tmp_path):
    h, w = 20, 20
    m_a = np.zeros((h, w), dtype=bool)
    m_a[2:8, 2:8] = True
    m_b = np.zeros((h, w), dtype=bool)
    m_b[10:16, 10:16] = True
    m_c = np.zeros((h, w), dtype=bool)
    m_c[2:8, 12:18] = True

    # Track 2001 starts at t=0: matched to pred 1 at t=0, FN at t=1, pred 2 at t=2, pred 1 at t=3 -> 2 IDSW
    # Track 2002 starts at t=1: matched to pred 3 at t=3 -> delay 2
    # Track 2003 starts at t=1: never matched -> undetected_new_persons=1
    gt_frames = [
        MOTSFrameGT(0, 1, None, {2001: m_a}, {2001: (2, 2, 8, 8)}, np.zeros((h, w), dtype=bool)),
        MOTSFrameGT(1, 2, None, {2001: m_a, 2002: m_b, 2003: m_c}, {2001: (2, 2, 8, 8), 2002: (10, 10, 16, 16), 2003: (12, 2, 18, 8)}, np.zeros((h, w), dtype=bool)),
        MOTSFrameGT(2, 3, None, {2001: m_a, 2002: m_b, 2003: m_c}, {2001: (2, 2, 8, 8), 2002: (10, 10, 16, 16), 2003: (12, 2, 18, 8)}, np.zeros((h, w), dtype=bool)),
        MOTSFrameGT(3, 4, None, {2001: m_a, 2002: m_b, 2003: m_c}, {2001: (2, 2, 8, 8), 2002: (10, 10, 16, 16), 2003: (12, 2, 18, 8)}, np.zeros((h, w), dtype=bool)),
    ]

    pm0 = np.zeros((h, w), dtype=np.uint16)
    pm0[m_a] = 1
    pm2 = np.zeros((h, w), dtype=np.uint16)
    pm2[m_a] = 2
    pm3 = np.zeros((h, w), dtype=np.uint16)
    pm3[m_a] = 1
    pm3[m_b] = 3

    rows = [
        {"frame_index": 0, "track_id": 1, "tracking_state": "NEW", "x1": 2, "y1": 2, "x2": 8, "y2": 8, "mask_area": int(m_a.sum()), "processing_time": 0.5},
        {"frame_index": 2, "track_id": 2, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 8, "y2": 8, "mask_area": int(m_a.sum()), "processing_time": 0.5},
        {"frame_index": 3, "track_id": 1, "tracking_state": "REENTERED", "x1": 2, "y1": 2, "x2": 8, "y2": 8, "mask_area": int(m_a.sum()), "processing_time": 0.5},
        {"frame_index": 3, "track_id": 3, "tracking_state": "NEW", "x1": 10, "y1": 10, "x2": 16, "y2": 16, "mask_area": int(m_b.sum()), "processing_time": 0.5},
    ]
    run_dir = tmp_path / "idsw_run"
    # Test CSV timing fallback (write_json=False) with duplicate frame_index=3 rows
    _write_multi_run(
        run_dir,
        rows,
        masks_by_frame={0: pm0, 2: pm2, 3: pm3},
        write_json=False,
    )

    report = evaluate_multi(run_dir, gt_frames, iou_threshold=0.5)
    assert report["idsw"] == 2
    assert report["tp"] == 4
    assert report["fp"] == 0
    assert report["fn"] == 6
    assert report["mean_new_person_delay_frames"] == pytest.approx(2.0)
    assert report["median_new_person_delay_frames"] == pytest.approx(2.0)
    assert report["undetected_new_persons"] == 1
    assert report["all_tracks_mean_delay_frames"] == pytest.approx(1.0)
    # 3 distinct frames in CSV (0, 2, 3) each 0.5s -> 1.5s total -> 2.0 FPS
    assert report["processing_fps"] == pytest.approx(2.0)
    assert report["mean_frame_time_s"] == pytest.approx(0.5)


def test_evaluate_multi_ignore_region_filtering_and_iou(tmp_path):
    h, w = 20, 20
    gt_mask = np.zeros((h, w), dtype=bool)
    gt_mask[2:6, 2:6] = True

    ign_mask = np.zeros((h, w), dtype=bool)
    ign_mask[10:18, 10:18] = True
    # Also overlap ignore right next to GT
    ign_mask[2:6, 6:8] = True

    gt_frames = [
        MOTSFrameGT(0, 1, None, {2001: gt_mask}, {2001: (2, 2, 6, 6)}, ign_mask),
    ]

    # Pred 1 covers GT + ignore region [2:6, 6:8] -> after excluding ~ignore, IoU == 1.0
    # Pred 2 is unmatched, 75% inside ignore_mask (> 0.50) -> filtered out (NOT FP)
    # Pred 3 is unmatched, 25% inside ignore_mask (<= 0.50) -> counted as FP
    pm = np.zeros((h, w), dtype=np.uint16)
    pm[2:6, 2:8] = 1
    pm[10:14, 8:16] = 2  # 4x8=32 px: x in [8..9] outside (8 px), x in [10..15] inside (24 px) -> 75% ignore
    pm[14:18, 4:12] = 3  # 4x8=32 px: x in [4..9] outside (24 px), x in [10..11] inside (8 px) -> 25% ignore

    rows = [
        {"frame_index": 0, "track_id": 1, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 8, "y2": 6, "mask_area": int((pm == 1).sum())},
        {"frame_index": 0, "track_id": 2, "tracking_state": "TRACKED", "x1": 8, "y1": 10, "x2": 16, "y2": 14, "mask_area": int((pm == 2).sum())},
        {"frame_index": 0, "track_id": 3, "tracking_state": "TRACKED", "x1": 4, "y1": 14, "x2": 12, "y2": 18, "mask_area": int((pm == 3).sum())},
    ]
    run_dir = tmp_path / "ignore_run"
    _write_multi_run(run_dir, rows, frame_times={0: 0.1}, masks_by_frame={0: pm})

    report = evaluate_multi(run_dir, gt_frames, iou_threshold=0.5)
    assert report["mean_mask_iou"] == pytest.approx(1.0)
    assert report["tp"] == 1
    assert report["fp"] == 1
    assert report["ignored_predictions"] == 1
    assert report["detection_precision"] == pytest.approx(0.5)
    assert report["detection_recall"] == pytest.approx(1.0)


def test_evaluate_multi_box_fallback_and_zero_denominators(tmp_path):
    h, w = 20, 20
    gt_mask = np.zeros((h, w), dtype=bool)
    gt_mask[2:10, 2:10] = True
    gt_frames = [
        MOTSFrameGT(0, 1, None, {2001: gt_mask}, {2001: (2, 2, 10, 10)}, np.zeros((h, w), dtype=bool)),
    ]

    # Box fallback (masks_by_frame=None)
    box_run = tmp_path / "box_run"
    _write_multi_run(
        box_run,
        [{"frame_index": 0, "track_id": 1, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 10, "y2": 10}],
        frame_times={0: 0.0},
        masks_by_frame=None,
    )
    box_report = evaluate_multi(box_run, gt_frames, iou_threshold=0.5)
    assert box_report["matching_mode"] == "box_iou_fallback"
    assert box_report["mean_mask_iou"] is None
    assert box_report["mean_box_iou"] == pytest.approx(1.0)
    assert box_report["detection_f1"] == pytest.approx(1.0)
    assert box_report["hota"] == pytest.approx(1.0)
    assert box_report["mean_new_person_delay_frames"] is None
    assert box_report["median_new_person_delay_frames"] is None
    assert box_report["processing_fps"] is None
    assert box_report["mean_frame_time_s"] is None

    # Empty GT and empty Pred -> zero denominators
    empty_run = tmp_path / "empty_run"
    _write_multi_run(empty_run, [], frame_times={}, masks_by_frame=None)
    empty_gt = [MOTSFrameGT(0, 1, None, {}, {}, np.zeros((h, w), dtype=bool))]
    empty_report = evaluate_multi(empty_run, empty_gt)
    assert empty_report["detection_precision"] == pytest.approx(1.0)
    assert empty_report["detection_recall"] == pytest.approx(1.0)
    assert empty_report["detection_f1"] == pytest.approx(1.0)
    assert empty_report["idf1"] == pytest.approx(1.0)
    assert empty_report["deta"] == pytest.approx(0.0)
    assert empty_report["assa"] == pytest.approx(0.0)
    assert empty_report["hota"] == pytest.approx(0.0)
    assert empty_report["mean_mask_iou"] is None
    assert empty_report["mean_box_iou"] is None

    # 0 GT, 1 Pred -> FP only
    fp_only_run = tmp_path / "fp_only_run"
    _write_multi_run(
        fp_only_run,
        [{"frame_index": 0, "track_id": 1, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 10, "y2": 10}],
        frame_times={0: 0.2},
    )
    fp_report = evaluate_multi(fp_only_run, empty_gt)
    assert fp_report["detection_precision"] == pytest.approx(0.0)
    assert fp_report["detection_recall"] == pytest.approx(1.0)
    assert fp_report["detection_f1"] == pytest.approx(0.0)
    assert fp_report["idf1"] == pytest.approx(0.0)
    assert fp_report["hota"] == pytest.approx(0.0)

    # 1 GT, 0 Pred -> FN only
    fn_only_run = tmp_path / "fn_only_run"
    _write_multi_run(fn_only_run, [], frame_times={0: 0.2})
    fn_report = evaluate_multi(fn_only_run, gt_frames)
    assert fn_report["detection_precision"] == pytest.approx(0.0)
    assert fn_report["detection_recall"] == pytest.approx(0.0)
    assert fn_report["detection_f1"] == pytest.approx(0.0)
    assert fn_report["idf1"] == pytest.approx(0.0)
    assert fn_report["hota"] == pytest.approx(0.0)


def test_evaluate_cli_multi_and_single_person_compatibility(tmp_path, capsys):
    # Synthetic MOTS instances_txt + --multi CLI
    h, w = 16, 16
    gt_mask = np.zeros((h, w), dtype=bool)
    gt_mask[2:10, 2:10] = True
    rle = encode_coco_rle(gt_mask)
    txt_path = tmp_path / "instances_txt" / "0005.txt"
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(f"1 2001 2 {h} {w} {rle}\n2 2001 2 {h} {w} {rle}\n", encoding="utf-8")

    pm = np.zeros((h, w), dtype=np.uint16)
    pm[gt_mask] = 1
    run_dir = tmp_path / "cli_multi_run"
    _write_multi_run(
        run_dir,
        [
            {"frame_index": 0, "track_id": 1, "tracking_state": "NEW", "x1": 2, "y1": 2, "x2": 10, "y2": 10, "mask_area": int(gt_mask.sum())},
            {"frame_index": 1, "track_id": 1, "tracking_state": "TRACKED", "x1": 2, "y1": 2, "x2": 10, "y2": 10, "mask_area": int(gt_mask.sum())},
        ],
        frame_times={0: 0.1, 1: 0.1},
        masks_by_frame={0: pm, 1: pm},
    )

    loaded = load_mots_ground_truth(txt_path, seq="0005", start_frame=0, max_frames=2, source="rle")
    assert len(loaded) == 2

    evaluate_main([str(run_dir), str(txt_path), "--multi", "--seq", "0005", "--start-frame", "0", "--max-frames", "2"])
    out_json = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert out_json["hota"] == pytest.approx(1.0)
    assert out_json["dataset_coverage"]["sequence"] == "0005"
    assert (run_dir / "evaluation.csv").is_file()
    capsys.readouterr()

    # Single-person CLI without --multi remains untouched
    single_run = tmp_path / "single_run"
    single_run.mkdir()
    (single_run / "tracking.csv").write_text(
        "frame_index,timestamp,track_id,detection_confidence,similarity_score,second_best_similarity,tracking_state,x1,y1,x2,y2,mask_area,processing_time,processing_fps\n"
        "0,0.0,1,0.9,0.95,,TRACKED,2,2,10,10,64,0.2,5.0\n",
        encoding="utf-8",
    )
    truth_csv = tmp_path / "single_truth.csv"
    truth_csv.write_text("frame_index,occlusion,x1,y1,x2,y2\n0,none,2,2,10,10\n", encoding="utf-8")
    evaluate_main([str(single_run), str(truth_csv)])
    single_json = json.loads((single_run / "evaluation.json").read_text(encoding="utf-8"))
    assert single_json["all"]["success_rate"] == pytest.approx(1.0)
    assert "by_occlusion" in single_json
