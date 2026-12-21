"""Black-box acceptance tests for multi-person tracking, evaluation, and backward compatibility."""

from __future__ import annotations

from collections import OrderedDict
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.evaluate import main as evaluate_main
from src.main import main as cli_main
from src.mots_dataset import (
    IGNORE_PIXEL_VALUE,
    MOTSSequenceDataset,
    encode_coco_rle,
    load_mots_ground_truth,
)
from src.tracking_output import MULTI_CSV_COLUMNS
from src.video import open_video

MOTS_ROOT = Path("data/raw/MOTSChallenge")

# Deterministic RGB/BGR signatures for synthetic persons (background is 0)
COLOR_A = (220, 30, 30)   # Blue-dominant -> feature [1, 0, 0, 0]
COLOR_B = (30, 220, 30)   # Green-dominant -> feature [0, 1, 0, 0]
COLOR_C = (30, 30, 220)   # Red-dominant -> feature [0, 0, 1, 0]

FEAT_A = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
FEAT_B = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
FEAT_C = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)


def _rect_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 > cx1 and cy2 > cy1:
        mask[cy1:cy2, cx1:cx2] = True
    return mask


class _MockSAM2VideoPredictor:
    """Checkpoint-free SAM2VideoPredictor double using shared backbone & scheduled masks."""

    def __init__(
        self,
        *,
        image_size: int = 32,
        masks_by_frame_and_id: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> None:
        self.image_size = image_size
        self.directly_add_no_mem_embed = True
        self.no_mem_embed = torch.zeros(1, 1, 8)
        self.masks_by_frame_and_id = masks_by_frame_and_id or {}
        self.add_calls: list[tuple[int, int]] = []
        self.remove_calls: list[int] = []
        self.propagate_calls: list[int] = []

    def _get_image_feature(self, inference_state: dict[str, Any], frame_idx: int, batch_size: int):
        _ = inference_state["images"][frame_idx]
        backbone_out = {
            "backbone_fpn": [
                torch.zeros(1, 8, 8, 8),
                torch.zeros(1, 8, 4, 4),
                torch.zeros(1, 8, 2, 2),
            ],
            "vision_pos_enc": [
                torch.zeros(1, 8, 8, 8),
                torch.zeros(1, 8, 4, 4),
                torch.zeros(1, 8, 2, 2),
            ],
        }
        inference_state["cached_features"][frame_idx] = (
            torch.zeros(1, 3, self.image_size, self.image_size),
            backbone_out,
        )
        return None, None, None, None, None

    def _prepare_backbone_features(self, backbone_out: dict[str, Any]):
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in backbone_out["backbone_fpn"]]
        vision_pos = [x.flatten(2).permute(2, 0, 1) for x in backbone_out["vision_pos_enc"]]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in backbone_out["vision_pos_enc"]]
        return backbone_out, vision_feats, vision_pos, feat_sizes

    def propagate_in_video(
        self,
        inference_state: dict[str, Any],
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
    ):
        assert max_frame_num_to_track == 0
        t = int(start_frame_idx)
        self.propagate_calls.append(t)
        if t not in inference_state["cached_features"]:
            self._get_image_feature(inference_state, t, batch_size=1)
        obj_ids = list(inference_state["obj_ids"])
        h = int(inference_state["video_height"])
        w = int(inference_state["video_width"])
        masks = []
        for oid in obj_ids:
            idx = inference_state["obj_id_to_idx"][oid]
            inference_state["output_dict_per_obj"][idx]["non_cond_frame_outputs"][t] = {
                "pred_masks": torch.zeros(1, 1, 4, 4)
            }
            arr = self.masks_by_frame_and_id.get((t, int(oid)))
            if arr is None:
                arr = np.zeros((h, w), dtype=bool)
            logits = torch.where(torch.from_numpy(arr), torch.tensor(2.0), torch.tensor(-2.0))
            masks.append(logits[None, :, :])
        yield t, obj_ids, torch.stack(masks, dim=0)

    def add_new_mask(
        self, inference_state: dict[str, Any], frame_idx: int, obj_id: int, mask: np.ndarray
    ) -> None:
        self.add_calls.append((int(frame_idx), int(obj_id)))
        if obj_id not in inference_state["obj_id_to_idx"]:
            idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = idx
            inference_state["obj_idx_to_id"][idx] = obj_id
            inference_state["obj_ids"].append(obj_id)
            inference_state["output_dict_per_obj"][idx] = {
                "cond_frame_outputs": {frame_idx: {"pred_masks": torch.zeros(1, 1, 4, 4)}},
                "non_cond_frame_outputs": {},
            }
        else:
            idx = inference_state["obj_id_to_idx"][obj_id]
            inference_state["output_dict_per_obj"][idx]["non_cond_frame_outputs"][frame_idx] = {
                "pred_masks": torch.zeros(1, 1, 4, 4)
            }

    def remove_object(
        self,
        inference_state: dict[str, Any],
        obj_id: int,
        strict: bool = False,
        need_output: bool = True,
    ):
        self.remove_calls.append(int(obj_id))
        if obj_id not in inference_state["obj_id_to_idx"]:
            return inference_state["obj_ids"], []
        if len(inference_state["obj_id_to_idx"]) == 1:
            inference_state["obj_id_to_idx"].clear()
            inference_state["obj_idx_to_id"].clear()
            inference_state["obj_ids"].clear()
            inference_state["output_dict_per_obj"].clear()
            inference_state["cached_features"].clear()
            return [], []
        rem = [oid for oid in inference_state["obj_ids"] if oid != obj_id]
        old_out = inference_state["output_dict_per_obj"]
        old_map = dict(inference_state["obj_id_to_idx"])
        inference_state["obj_id_to_idx"] = OrderedDict((oid, i) for i, oid in enumerate(rem))
        inference_state["obj_idx_to_id"] = OrderedDict((i, oid) for i, oid in enumerate(rem))
        inference_state["obj_ids"] = rem
        inference_state["output_dict_per_obj"] = {
            i: old_out[old_map[oid]] for i, oid in enumerate(rem)
        }
        return rem, []


class _MockSAM2ImagePredictor:
    """Checkpoint-free SAM2ImagePredictor double verifying shared Hiera features."""

    def __init__(self, sam_model: Any, height: int, width: int) -> None:
        self.model = sam_model
        self.height = height
        self.width = width
        self._bb_feat_sizes = [(8, 8), (4, 4), (2, 2)]
        self._features = None
        self._orig_hw = None
        self._is_image_set = False
        self._is_batch = False

    def predict(self, box=None, multimask_output: bool = False):
        assert self._is_image_set is True
        assert self._features is not None
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        mask = np.zeros((1, self.height, self.width), dtype=bool)
        mask[
            0,
            max(0, y1) : min(self.height, y2 + 1),
            max(0, x1) : min(self.width, x2 + 1),
        ] = True
        return mask, np.array([0.95], dtype=np.float32), np.zeros((1, 16, 16), dtype=np.float32)


def _color_feature_extractor(region: np.ndarray) -> np.ndarray | None:
    if region.size == 0:
        return None
    fg = region[region.sum(axis=2) > 0]
    if fg.size == 0:
        return None
    mean_bgr = fg.mean(axis=0)
    dom = int(np.argmax(mean_bgr))
    if dom == 0:
        return FEAT_A.copy()
    if dom == 1:
        return FEAT_B.copy()
    return FEAT_C.copy()


def _build_synthetic_scenario(h: int = 120, w: int = 200):
    """Build a 15-frame synthetic multi-person clip covering all lifecycle events:
    - Frame 0: 0 persons
    - Frame 1: multi-person entry (A=2001, B=2002)
    - Frame 2: both tracked moving toward each other
    - Frame 3: crossing + partial occlusion (A & B overlap)
    - Frames 4-5: complete occlusion of B behind A (B undetected, SAM mask drifts onto A)
    - Frame 6: crossing completes, B re-emerges
    - Frame 7: missed detection for A (SAM-only propagation retains A with confidence=None)
    - Frame 8: A reaches right border
    - Frame 9: A exits border (shrinking), C=2003 enters
    - Frame 10: A exits (empty at border -> EXITED & removed from SAM), B & C tracked
    - Frames 11-12: B missed detection -> LOST (retained in SAM, not emitted)
    - Frame 13: A re-enters from ExitedTrackGallery & B recovers from LOST
    - Frame 14: A, B, C all tracked
    """
    gt_boxes_by_frame: list[dict[int, tuple[int, int, int, int]]] = [
        {},  # 0: 0-person frame
        {2001: (30, 20, 60, 75), 2002: (140, 35, 170, 90)},  # 1: multi-person init
        {2001: (45, 20, 75, 75), 2002: (125, 35, 155, 90)},  # 2: moving
        {2001: (70, 20, 100, 75), 2002: (95, 35, 125, 90)},  # 3: crossing / partial occlusion
        {2001: (85, 25, 115, 80), 2002: (88, 30, 118, 85)},  # 4: complete occlusion of B
        {2001: (80, 25, 110, 80), 2002: (82, 30, 112, 85)},  # 5: complete occlusion continues
        {2001: (110, 20, 140, 75), 2002: (65, 35, 95, 90)},  # 6: B emerges
        {2001: (130, 20, 160, 75), 2002: (55, 35, 85, 90)},  # 7: A missed by detector
        {2001: (170, 20, 198, 75), 2002: (45, 35, 75, 90)},  # 8: A near right border
        {2002: (35, 35, 65, 90), 2003: (90, 50, 120, 105)},  # 9: A exiting, C enters
        {2002: (35, 35, 65, 90), 2003: (95, 50, 125, 105)},  # 10: A exited, B & C tracked
        {2002: (40, 35, 70, 90), 2003: (100, 50, 130, 105)},  # 11: B missed
        {2002: (42, 35, 72, 90), 2003: (102, 50, 132, 105)},  # 12: B missed -> LOST
        {2001: (145, 20, 175, 75), 2002: (45, 35, 75, 90), 2003: (105, 50, 135, 105)},  # 13: re-entry
        {2001: (135, 20, 165, 75), 2002: (50, 35, 80, 90), 2003: (110, 50, 140, 105)},  # 14: all tracked
    ]

    det_schedule: dict[int, list[tuple[tuple[int, int, int, int], float]]] = {
        0: [],
        1: [((30, 20, 60, 75), 0.92), ((140, 35, 170, 90), 0.90)],
        2: [((45, 20, 75, 75), 0.91), ((125, 35, 155, 90), 0.89)],
        3: [((70, 20, 100, 75), 0.90), ((95, 35, 125, 90), 0.88)],
        4: [((85, 25, 115, 80), 0.93)],  # B completely occluded -> not detected
        5: [((80, 25, 110, 80), 0.93)],  # B still occluded
        6: [((110, 20, 140, 75), 0.91), ((65, 35, 95, 90), 0.89)],
        7: [((55, 35, 85, 90), 0.90)],  # A missed by detector
        8: [((170, 20, 198, 75), 0.91), ((45, 35, 75, 90), 0.89)],
        9: [((35, 35, 65, 90), 0.90), ((90, 50, 120, 105), 0.88)],  # A exits, C enters
        10: [((35, 35, 65, 90), 0.90), ((95, 50, 125, 105), 0.89)],
        11: [((100, 50, 130, 105), 0.90)],  # B missed
        12: [((102, 50, 132, 105), 0.90)],  # B missed -> LOST
        13: [((145, 20, 175, 75), 0.92), ((45, 35, 75, 90), 0.90), ((105, 50, 135, 105), 0.91)],
        14: [((135, 20, 165, 75), 0.91), ((50, 35, 80, 90), 0.90), ((110, 50, 140, 105), 0.91)],
    }

    # Pre-populate SAM propagation masks keyed by (frame_idx, track_id)
    # Track 1 = A (2001), Track 2 = B (2002), Track 3 = C (2003)
    sam_masks: dict[tuple[int, int], np.ndarray] = {}
    for t in range(2, 9):
        sam_masks[(t, 1)] = _rect_mask(h, w, gt_boxes_by_frame[t][2001])
    sam_masks[(9, 1)] = _rect_mask(h, w, (190, 20, 200, 75))  # shrinking at right border
    sam_masks[(14, 1)] = _rect_mask(h, w, gt_boxes_by_frame[14][2001])

    sam_masks[(2, 2)] = _rect_mask(h, w, gt_boxes_by_frame[2][2002])
    sam_masks[(3, 2)] = _rect_mask(h, w, gt_boxes_by_frame[3][2002])
    # During complete occlusion (4-6), SAM mask for B drifts onto occluder A
    sam_masks[(4, 2)] = _rect_mask(h, w, gt_boxes_by_frame[4][2001])
    sam_masks[(5, 2)] = _rect_mask(h, w, gt_boxes_by_frame[5][2001])
    sam_masks[(6, 2)] = _rect_mask(h, w, gt_boxes_by_frame[6][2001])
    for t in (7, 8, 9, 10, 14):
        sam_masks[(t, 2)] = _rect_mask(h, w, gt_boxes_by_frame[t][2002])
    for t in (10, 11, 12, 13, 14):
        sam_masks[(t, 3)] = _rect_mask(h, w, gt_boxes_by_frame[t][2003])

    # Render frames with distinct person colors
    frames_bgr: list[np.ndarray] = []
    color_map = {2001: COLOR_A, 2002: COLOR_B, 2003: COLOR_C}
    for t, gt_boxes in enumerate(gt_boxes_by_frame):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Draw B first on frames 4-5 so A occludes B in pixel space too
        draw_order = [2002, 2001, 2003] if t in (4, 5) else [2001, 2002, 2003]
        for gid in draw_order:
            if gid in gt_boxes:
                x1, y1, x2, y2 = gt_boxes[gid]
                img[y1:y2, x1:x2] = color_map[gid]
        frames_bgr.append(img)

    return frames_bgr, gt_boxes_by_frame, det_schedule, sam_masks


def _write_synthetic_mots_clip(
    root: Path,
    seq: str,
    frames_bgr: list[np.ndarray],
    gt_boxes_by_frame: list[dict[int, tuple[int, int, int, int]]],
    ignore_box: tuple[int, int, int, int],
) -> tuple[Path, Path]:
    h, w = frames_bgr[0].shape[:2]
    images_dir = root / "images" / seq
    instances_dir = root / "instances" / seq
    txt_dir = root / "instances_txt"
    images_dir.mkdir(parents=True, exist_ok=True)
    instances_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    ign_mask = _rect_mask(h, w, ignore_box)
    ign_rle = encode_coco_rle(ign_mask)

    txt_lines: list[str] = []
    for t, (frame, gt_boxes) in enumerate(zip(frames_bgr, gt_boxes_by_frame)):
        frame_num = t + 1
        cv2.imwrite(str(images_dir / f"{frame_num:06d}.jpg"), frame)

        png_canvas = np.zeros((h, w), dtype=np.uint16)
        png_canvas[ign_mask] = IGNORE_PIXEL_VALUE
        # On frames 4-5, 2001 (A) is in front and occludes 2002 (B)
        png_order = [2002, 2001, 2003] if t in (4, 5) else sorted(gt_boxes.keys())
        for gid in png_order:
            if gid not in gt_boxes:
                continue
            box = gt_boxes[gid]
            mask = _rect_mask(h, w, box)
            png_canvas[mask] = np.uint16(gid)
            txt_lines.append(f"{frame_num} {gid} 2 {h} {w} {encode_coco_rle(mask)}")
        txt_lines.append(f"{frame_num} {IGNORE_PIXEL_VALUE} 10 {h} {w} {ign_rle}")

        ok, buf = cv2.imencode(".png", png_canvas)
        assert ok
        (instances_dir / f"{frame_num:06d}.png").write_bytes(buf.tobytes())

    txt_path = txt_dir / f"{seq}.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return images_dir, txt_path


def test_acceptance_end_to_end_track_multi_and_evaluate_multi(tmp_path, monkeypatch, capsys):
    h, w = 120, 200
    frames_bgr, gt_boxes_by_frame, det_schedule, sam_masks = _build_synthetic_scenario(h, w)
    images_dir, txt_path = _write_synthetic_mots_clip(
        tmp_path / "mots_synth",
        "0001",
        frames_bgr,
        gt_boxes_by_frame,
        ignore_box=(0, 0, 12, 12),
    )

    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "yolo_weights": "unused.pt",
                "yolo_confidence": 0.25,
                "yolo_image_size": 640,
                "sam_config": "unused.yaml",
                "sam_checkpoint": "unused.pt",
                "acceptance_threshold": 0.75,
                "ambiguity_margin": 0.05,
                "lost_after": 2,
                "max_center_jump_fraction": 0.35,
                "continuity_frames": 5,
                "multi_person": {
                    "min_mask_area": 16,
                    "confirm_frames": 2,
                    "confirm_high_conf": 0.55,
                    "sam_only_patience": 2,
                    "occlusion_patience": 5,
                    "max_lost_frames": 4,
                    "exit_border_px": 15,
                    "exit_border_frames": 2,
                    "reid_threshold": 0.78,
                    "reenter_min_missed": 2,
                    "sam_history_window": 10,
                    "frame_cache_size": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    dummy_ckpt = tmp_path / "dummy_sam2.pt"
    dummy_ckpt.write_bytes(b"mock")

    frame_cursor = {"idx": -1}
    mock_video_pred = _MockSAM2VideoPredictor(masks_by_frame_and_id=sam_masks)

    class _FakeDetector:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, _frame: np.ndarray):
            frame_cursor["idx"] += 1
            return iter(det_schedule[frame_cursor["idx"]])

    class _FakeFeatures:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, region: np.ndarray):
            return _color_feature_extractor(region)

    monkeypatch.setattr("src.multi_sam.PersonDetector", _FakeDetector)
    monkeypatch.setattr("src.multi_sam.Features", _FakeFeatures)
    monkeypatch.setattr(
        "sam2.build_sam.build_sam2_video_predictor",
        lambda *_args, **_kwargs: mock_video_pred,
    )
    monkeypatch.setattr(
        "sam2.sam2_image_predictor.SAM2ImagePredictor",
        lambda model: _MockSAM2ImagePredictor(model, h, w),
    )

    run_dir = tmp_path / "run_multi"
    cli_main(
        [
            "track-multi",
            str(images_dir),
            "--output",
            str(run_dir),
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--sam-checkpoint",
            str(dummy_ckpt),
            "--start-frame",
            "0",
            "--max-frames",
            str(len(frames_bgr)),
            "--save-masks",
        ]
    )

    # Verify all generated tracking artifacts
    assert (run_dir / "annotated.mp4").is_file()
    assert (run_dir / "tracking.csv").is_file()
    assert (run_dir / "tracking.json").is_file()
    assert (run_dir / "tracking.png").is_file()
    assert (run_dir / "run.json").is_file()

    with open_video(run_dir / "annotated.mp4") as (info, out_frames):
        decoded = list(out_frames)
        assert info.width == w and info.height == h
        assert len(decoded) == len(frames_bgr)

    assert (run_dir / "tracking.png").stat().st_size > 0
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["mode"] == "track-multi"
    assert run_meta["frames_processed"] == len(frames_bgr)
    assert run_meta["total_assigned_ids"] == 3

    # Verify tracking.csv schema & observed states across lifecycle events
    with (run_dir / "tracking.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
        header = list(csv_rows[0].keys()) if csv_rows else []
    assert header == MULTI_CSV_COLUMNS
    df_csv = pd.read_csv(run_dir / "tracking.csv")
    assert 0 not in set(df_csv["frame_index"].tolist())  # Frame 0 had 0 persons
    observed_states = set(df_csv["tracking_state"].tolist())
    assert {"NEW", "TRACKED", "OCCLUDED", "REENTERED"}.issubset(observed_states)

    # Verify missed detection SAM-only frame 7 emitted ID 1 with confidence=None
    tjson = json.loads((run_dir / "tracking.json").read_text(encoding="utf-8"))
    assert len(tjson["frames"]) == len(frames_bgr)
    assert tjson["frames"][0]["tracks"] == []
    f7_tracks = {tr["track_id"]: tr for tr in tjson["frames"][7]["tracks"]}
    assert 1 in f7_tracks and f7_tracks[1]["detection_confidence"] is None

    # Verify complete occlusion frames 4 & 5 suppressed drifted mask for ID 2
    for occ_f in (4, 5):
        occ_tracks = {tr["track_id"]: tr for tr in tjson["frames"][occ_f]["tracks"]}
        assert occ_tracks[2]["tracking_state"] == "OCCLUDED"
        assert occ_tracks[2]["mask_area"] == 0

    # Verify exit removed ID 1 from SAM and re-entry preserved original IDs 1 & 2
    assert 1 in mock_video_pred.remove_calls
    f13_tracks = {tr["track_id"]: tr for tr in tjson["frames"][13]["tracks"]}
    assert f13_tracks[1]["tracking_state"] == "REENTERED"
    assert f13_tracks[2]["tracking_state"] == "REENTERED"
    assert f13_tracks[3]["tracking_state"] == "TRACKED"

    # Verify 16-bit PNG masks exist for every frame and match emitted track_ids
    mask_files = sorted((run_dir / "masks").glob("*.png"))
    assert len(mask_files) == len(frames_bgr)
    raw_f1 = cv2.imdecode(
        np.frombuffer((run_dir / "masks" / "000001.png").read_bytes(), dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert raw_f1.dtype == np.uint16
    assert {1, 2}.issubset(set(np.unique(raw_f1).tolist()))

    # Run black-box multi-person evaluation CLI against MOTS instances_txt
    evaluate_main(
        [
            str(run_dir),
            str(txt_path),
            "--multi",
            "--seq",
            "0001",
            "--start-frame",
            "0",
            "--max-frames",
            str(len(frames_bgr)),
            "--iou-threshold",
            "0.5",
        ]
    )
    capsys.readouterr()

    eval_csv_path = run_dir / "evaluation.csv"
    eval_json_path = run_dir / "evaluation.json"
    assert eval_csv_path.is_file()
    assert eval_json_path.is_file()

    eval_df = pd.read_csv(eval_csv_path)
    assert len(eval_df) == len(frames_bgr)

    report = json.loads(eval_json_path.read_text(encoding="utf-8"))
    required_keys = {
        "matching_mode",
        "mean_mask_iou",
        "mean_box_iou",
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "idf1",
        "idp",
        "idr",
        "hota",
        "deta",
        "assa",
        "idsw",
        "mean_new_person_delay_frames",
        "median_new_person_delay_frames",
        "undetected_new_persons",
        "all_tracks_mean_delay_frames",
        "processing_fps",
        "mean_frame_time_s",
        "dataset_coverage",
    }
    assert required_keys.issubset(report.keys())
    assert report["matching_mode"] == "mask_iou"
    assert 0.5 <= report["mean_mask_iou"] <= 1.0
    assert 0.5 <= report["detection_precision"] <= 1.0
    assert 0.5 <= report["detection_recall"] <= 1.0
    assert 0.5 <= report["idf1"] <= 1.0
    assert 0.5 <= report["hota"] <= 1.0
    assert report["idsw"] == 0
    assert report["undetected_new_persons"] == 0
    assert report["mean_new_person_delay_frames"] == pytest.approx(0.0)
    assert report["processing_fps"] is not None and report["processing_fps"] > 0
    assert report["dataset_coverage"]["sequence"] == "0001"
    assert report["dataset_coverage"]["num_frames"] == len(frames_bgr)


def test_acceptance_track_multi_accepts_video_file_input(tmp_path, monkeypatch):
    h, w = 80, 120
    video_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    for t in range(4):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[15:55, 20 + t * 5 : 45 + t * 5] = COLOR_A
        writer.write(frame)
    writer.release()

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("device: cpu\nsam_config: unused\nsam_checkpoint: unused\nyolo_weights: unused\nyolo_confidence: 0.25\nyolo_image_size: 640\n", encoding="utf-8")
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"mock")

    idx_box = {"t": -1}
    sam_masks = {(t, 1): _rect_mask(h, w, (20 + t * 5, 15, 45 + t * 5, 55)) for t in range(1, 4)}
    mock_video_pred = _MockSAM2VideoPredictor(masks_by_frame_and_id=sam_masks)

    class _Det:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, _frame):
            idx_box["t"] += 1
            t = idx_box["t"]
            return iter([((20 + t * 5, 15, 45 + t * 5, 55), 0.90)])

    class _Feat:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, region):
            return _color_feature_extractor(region)

    monkeypatch.setattr("src.multi_sam.PersonDetector", _Det)
    monkeypatch.setattr("src.multi_sam.Features", _Feat)
    monkeypatch.setattr("sam2.build_sam.build_sam2_video_predictor", lambda *a, **k: mock_video_pred)
    monkeypatch.setattr("sam2.sam2_image_predictor.SAM2ImagePredictor", lambda m: _MockSAM2ImagePredictor(m, h, w))

    out_dir = tmp_path / "video_run"
    cli_main([
        "track-multi",
        str(video_path),
        "--output",
        str(out_dir),
        "--config",
        str(cfg_path),
        "--sam-checkpoint",
        str(dummy_ckpt),
        "--save-masks",
    ])
    assert (out_dir / "annotated.mp4").is_file()
    assert (out_dir / "tracking.csv").is_file()
    assert (out_dir / "tracking.json").is_file()
    assert (out_dir / "tracking.png").is_file()
    assert len(list((out_dir / "masks").glob("*.png"))) == 4


@pytest.mark.parametrize("baseline", ["A", "B", "C"])
def test_acceptance_single_person_cli_compatibility(tmp_path, monkeypatch, capsys, baseline):
    h, w = 48, 64
    video_path = tmp_path / "single.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    assert writer.isOpened()
    for t in range(3):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[10:34, 12 + t * 2 : 32 + t * 2] = COLOR_A
        writer.write(frame)
    writer.release()

    # Verify inspect CLI
    cli_main(["inspect", str(video_path), "--verify"])
    inspect_meta = json.loads(capsys.readouterr().out)
    assert inspect_meta["width"] == w and inspect_meta["height"] == h
    assert inspect_meta["decoded_frames"] == 3

    init_mask_path = tmp_path / "init_mask.png"
    init_mask = np.zeros((h, w), dtype=np.uint8)
    init_mask[10:34, 12:32] = 255
    cv2.imwrite(str(init_mask_path), init_mask)

    cfg_path = tmp_path / "single_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "device": "cpu",
                "yolo_weights": "unused.pt",
                "yolo_confidence": 0.25,
                "yolo_image_size": 640,
                "sam_config": "unused.yaml",
                "sam_checkpoint": "unused.pt",
                "acceptance_threshold": 0.75,
                "ambiguity_margin": 0.05,
                "lost_after": 3,
                "max_center_jump_fraction": 0.25,
                "continuity_frames": 5,
            }
        ),
        encoding="utf-8",
    )

    step_idx = {"t": 0}

    class _SingleDet:
        def __init__(self, *_a, **_k):
            pass

        def __call__(self, _frame):
            step_idx["t"] += 1
            t = step_idx["t"]
            return iter([((12 + t * 2, 10, 32 + t * 2, 34), 0.90)])

    class _SingleFeat:
        def __init__(self, *_a, **_k):
            pass

        def __call__(self, _region):
            return FEAT_A.copy()

    class _SingleSeg:
        def __init__(self, *_a, **_k):
            pass

        def set_frame(self, _frame):
            pass

        def box(self, b):
            return _rect_mask(h, w, b)

    class _SingleNativeVideoPredictor:
        def init_state(self, *_a, **_k):
            return {}

        def add_new_mask(self, *_a, **_k):
            pass

        def propagate_in_video(self, _state, start_frame_idx=0):
            for t in range(3):
                m = _rect_mask(h, w, (12 + t * 2, 10, 32 + t * 2, 34))
                logits = torch.where(torch.from_numpy(m), torch.tensor(2.0), torch.tensor(-2.0))
                yield t, [1], logits[None, None, :, :]

    monkeypatch.setattr("src.main.PersonDetector", _SingleDet)
    monkeypatch.setattr("src.main.Features", _SingleFeat)
    monkeypatch.setattr("src.main.Segmenter", _SingleSeg)
    monkeypatch.setattr("sam2.build_sam.build_sam2_video_predictor", lambda *a, **k: _SingleNativeVideoPredictor())

    out_dir = tmp_path / f"single_out_{baseline}"
    cli_main(
        [
            "track",
            str(video_path),
            "--baseline",
            baseline,
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--device",
            "cpu",
            "--init-mask",
            str(init_mask_path),
            "--save-masks",
        ]
    )

    assert (out_dir / "annotated.mp4").is_file()
    assert (out_dir / "tracking.csv").is_file()
    assert (out_dir / "tracking.png").is_file()
    assert (out_dir / "run.json").is_file()

    # Single-person evaluate CLI without --multi
    truth_csv = tmp_path / f"truth_{baseline}.csv"
    truth_csv.write_text(
        "frame_index,occlusion,x1,y1,x2,y2\n"
        "0,none,12,10,32,34\n"
        "1,none,14,10,34,34\n"
        "2,none,16,10,36,34\n",
        encoding="utf-8",
    )
    evaluate_main([str(out_dir), str(truth_csv)])
    capsys.readouterr()

    eval_json = json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert "all" in eval_json and "by_occlusion" in eval_json
    assert eval_json["all"]["success_rate"] == pytest.approx(1.0)
    assert (out_dir / "evaluation.csv").is_file()


@pytest.mark.skipif(not MOTS_ROOT.is_dir(), reason="Local MOTSChallenge dataset not present")
def test_acceptance_mots_0005_readonly_and_eval_cli(tmp_path, capsys):
    png_ds = MOTSSequenceDataset(MOTS_ROOT, "0005", start_frame=0, max_frames=15, source="png")
    rle_ds = MOTSSequenceDataset(MOTS_ROOT, "0005", start_frame=0, max_frames=15, source="rle")
    assert png_ds.total_sequence_frames == 837
    assert len(png_ds) == len(rle_ds) == 15

    saw_ignore = False
    for pf, rf in zip(png_ds, rle_ds):
        assert pf.frame_index == rf.frame_index
        assert pf.frame_num_1based == rf.frame_num_1based
        assert pf.image_path is not None and pf.image_path.is_file()
        assert pf.ignore_mask.shape == (480, 640)
        assert pf.ignore_mask.dtype == bool
        if pf.ignore_mask.any():
            saw_ignore = True
        assert np.array_equal(pf.ignore_mask, rf.ignore_mask)
        # Only class 2 pedestrian IDs [2000, 3000) are loaded
        assert set(pf.instances.keys()) == set(rf.instances.keys())
        assert all(2000 <= pid < 3000 for pid in pf.instances)
        for pid in pf.instances:
            assert np.array_equal(pf.instances[pid], rf.instances[pid])
            assert pf.boxes[pid] == rf.boxes[pid]
    assert saw_ignore

    # Also verify load_mots_ground_truth from instances_txt/0005.txt and evaluate --multi read-only
    txt_path = MOTS_ROOT / "train" / "instances_txt" / "0005.txt"
    loaded_txt = load_mots_ground_truth(txt_path, seq="0005", start_frame=0, max_frames=5, source="rle")
    assert len(loaded_txt) == 5

    # Build an oracle multi-person run in tmp_path (never touching data/raw/MOTSChallenge/)
    oracle_dir = tmp_path / "oracle_0005"
    oracle_dir.mkdir(parents=True)
    (oracle_dir / "masks").mkdir()
    json_frames = []
    with (oracle_dir / "tracking.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(MULTI_CSV_COLUMNS)
        for frame_gt in loaded_txt:
            t = frame_gt.frame_index
            canvas = np.zeros((480, 640), dtype=np.uint16)
            tracks_t = []
            for pid, mask in sorted(frame_gt.instances.items()):
                local_id = pid - 2000
                canvas[mask] = np.uint16(local_id)
                x1, y1, x2, y2 = frame_gt.boxes[pid]
                area = int(np.count_nonzero(mask))
                writer.writerow([t, t / 10.0, local_id, 0.99, 1.0, "", "TRACKED", x1, y1, x2, y2, area, 0.1, 10.0, 1.0, 1.0, 1.0])
                tracks_t.append({"track_id": local_id, "tracking_state": "TRACKED", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "mask_area": area})
            ok, buf = cv2.imencode(".png", canvas)
            assert ok
            (oracle_dir / "masks" / f"{t:06d}.png").write_bytes(buf.tobytes())
            json_frames.append({"frame_index": t, "timestamp": t / 10.0, "processing_time": 0.1, "processing_fps": 10.0, "tracks": tracks_t})
    (oracle_dir / "tracking.json").write_text(json.dumps({"frames": json_frames}, indent=2), encoding="utf-8")

    evaluate_main([str(oracle_dir), str(txt_path), "--multi", "--seq", "0005", "--start-frame", "0", "--max-frames", "5"])
    capsys.readouterr()

    report = json.loads((oracle_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert report["mean_mask_iou"] == pytest.approx(1.0)
    assert report["hota"] == pytest.approx(1.0)
    assert report["idf1"] == pytest.approx(1.0)
    assert report["idsw"] == 0
    assert report["dataset_coverage"]["sequence"] == "0005"
    assert report["dataset_coverage"]["num_frames"] == 5
