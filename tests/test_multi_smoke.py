from collections import OrderedDict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.main import main
from src.multi_sam import FrameSource, MultiPersonSAMRunner, StreamingFrameStore
from src.multi_tracker import MultiPersonTracker, TrackObservation, TrackingState
from src.tracking_output import (
    MULTI_CSV_COLUMNS,
    MultiFrameOutput,
    plot_multi_tracking,
)
from src.video import VideoInfo, open_video


class FakeVideoPredictor:
    """Checkpoint-free mock mimicking SAM2VideoPredictor state and contracts."""

    def __init__(self, image_size: int = 32, *, wipe_cached_on_reset: bool = False):
        self.image_size = image_size
        self.directly_add_no_mem_embed = True
        self.no_mem_embed = torch.zeros(1, 1, 8)
        self.wipe_cached_on_reset = wipe_cached_on_reset
        self.feature_calls: list[int] = []
        self.add_calls: list[tuple[int, int]] = []
        self.remove_calls: list[int] = []
        self.propagate_calls: list[int] = []
        self.reset_calls = 0
        self.masks_by_frame_and_id: dict[tuple[int, int], np.ndarray] = {}

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        self.feature_calls.append(frame_idx)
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

    def _prepare_backbone_features(self, backbone_out):
        vision_feats = [
            x.flatten(2).permute(2, 0, 1) for x in backbone_out["backbone_fpn"]
        ]
        vision_pos = [
            x.flatten(2).permute(2, 0, 1) for x in backbone_out["vision_pos_enc"]
        ]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in backbone_out["vision_pos_enc"]]
        return backbone_out, vision_feats, vision_pos, feat_sizes

    def propagate_in_video(
        self, inference_state, start_frame_idx=None, max_frame_num_to_track=None
    ):
        assert max_frame_num_to_track == 0
        t = int(start_frame_idx)
        self.propagate_calls.append(t)
        if t not in inference_state["cached_features"]:
            self._get_image_feature(inference_state, t, batch_size=1)
        obj_ids = list(inference_state["obj_ids"])
        h = inference_state["video_height"]
        w = inference_state["video_width"]
        masks = []
        for oid in obj_ids:
            idx = inference_state["obj_id_to_idx"][oid]
            inference_state["output_dict_per_obj"][idx]["non_cond_frame_outputs"][t] = {
                "pred_masks": torch.zeros(1, 1, 4, 4)
            }
            arr = self.masks_by_frame_and_id.get((t, oid))
            if arr is None:
                arr = np.zeros((h, w), dtype=bool)
            t_mask = torch.where(
                torch.from_numpy(arr),
                torch.tensor(2.0),
                torch.tensor(-2.0),
            )[None, :, :]
            masks.append(t_mask)
        yield t, obj_ids, torch.stack(masks, dim=0)

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask):
        self.add_calls.append((frame_idx, int(obj_id)))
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
            inference_state["output_dict_per_obj"][idx]["non_cond_frame_outputs"][
                frame_idx
            ] = {"pred_masks": torch.zeros(1, 1, 4, 4)}

    def remove_object(self, inference_state, obj_id, strict=False, need_output=True):
        self.remove_calls.append(int(obj_id))
        if obj_id not in inference_state["obj_id_to_idx"]:
            return inference_state["obj_ids"], []
        if len(inference_state["obj_id_to_idx"]) == 1:
            self.reset_calls += 1
            inference_state["obj_id_to_idx"].clear()
            inference_state["obj_idx_to_id"].clear()
            inference_state["obj_ids"].clear()
            inference_state["output_dict_per_obj"].clear()
            if self.wipe_cached_on_reset:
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


class FakeImagePredictor:
    """Mock SAM2ImagePredictor verifying shared feature injection without Hiera calls."""

    def __init__(self, height: int, width: int):
        self.height = height
        self.width = width
        self._bb_feat_sizes = [(8, 8), (4, 4), (2, 2)]
        self._features = None
        self._orig_hw = None
        self._is_image_set = False
        self._is_batch = False
        self.predict_boxes: list[tuple[float, float, float, float]] = []

    def predict(self, box=None, multimask_output=False):
        assert self._is_image_set is True
        assert self._features is not None
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        self.predict_boxes.append((x1, y1, x2, y2))
        mask = np.zeros((1, self.height, self.width), dtype=bool)
        mask[0, max(0, y1) : min(self.height, y2 + 1), max(0, x1) : min(self.width, x2 + 1)] = True
        return mask, np.array([0.95]), np.zeros((1, 16, 16), dtype=np.float32)


def _make_rect_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m


def test_streaming_frame_store_lru_dynamic_len_and_non_seekable_error(tmp_path):
    with pytest.raises(ValueError):
        StreamingFrameStore(image_size=32, frame_cache_size=1)

    store = StreamingFrameStore(image_size=32, frame_cache_size=3, known_frame_count=None)
    state = store.build_inference_state(48, 64, "cpu")
    assert state["num_frames"] == 0

    for t in range(5):
        frame = np.full((48, 64, 3), t * 20, dtype=np.uint8)
        tensor = store.push_frame(t, frame, inference_state=state)
        assert tensor.shape == (3, 32, 32)
        assert tensor.dtype == torch.float32
        assert state["num_frames"] == t + 1

    # Only the 3 most recent frames remain in LRU cache
    assert store.cached_indices() == [2, 3, 4]
    _ = store[2]  # touch 2 so 3 becomes LRU
    store.push_frame(5, np.zeros((48, 64, 3), dtype=np.uint8), inference_state=state)
    assert store.cached_indices() == [4, 2, 5]

    with pytest.raises(IndexError):
        _ = store[0]

    # Seekable JPEG paths allow transparent reload of evicted past frame
    img_dir = tmp_path / "jpegs"
    img_dir.mkdir()
    paths = []
    for i in range(4):
        p = img_dir / f"{i + 1:06d}.jpg"
        cv2.imwrite(str(p), np.full((48, 64, 3), i * 30, dtype=np.uint8))
        paths.append(p)
    seek_store = StreamingFrameStore(
        image_size=32, frame_cache_size=2, known_frame_count=4, seekable_paths=paths
    )
    for i in range(4):
        seek_store.push_frame(i, cv2.imread(str(paths[i])))
    assert seek_store.cached_indices() == [2, 3]
    reloaded = seek_store[0]
    assert reloaded.shape == (3, 32, 32)
    assert seek_store.cached_indices() == [3, 0]


def test_frame_source_jpeg_dir_and_video_slicing(tmp_path):
    jpeg_dir = tmp_path / "seq"
    jpeg_dir.mkdir()
    for i in range(1, 7):
        img = np.full((48, 64, 3), i * 10, dtype=np.uint8)
        cv2.imwrite(str(jpeg_dir / f"{i:06d}.jpg"), img)

    with FrameSource(jpeg_dir, start_frame=2, max_frames=3, default_fps=25.0) as src:
        assert src.info == VideoInfo(fps=25.0, width=64, height=48, frame_count=3)
        items = list(src)
    assert [idx for idx, _, _ in items] == [0, 1, 2]
    assert items[0][1] == pytest.approx(0.0)
    assert items[2][1] == pytest.approx(2 / 25.0)

    avi_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
    writer.release()

    with FrameSource(avi_path, start_frame=1, max_frames=2) as src:
        assert src.info.width == 64 and src.info.height == 48
        assert src.info.frame_count == 2
        v_items = list(src)
    assert [idx for idx, _, _ in v_items] == [0, 1]


def test_runner_zero_init_arrival_exit_reentry_and_feature_sharing():
    h, w = 100, 120
    info = VideoInfo(fps=10.0, width=w, height=h, frame_count=None)
    config = {
        "acceptance_threshold": 0.75,
        "ambiguity_margin": 0.05,
        "lost_after": 2,
        "max_center_jump_fraction": 0.5,
        "continuity_frames": 5,
        "multi_person": {
            "confirm_frames": 1,
            "confirm_high_conf": 0.5,
            "sam_only_patience": 1,
            "exit_border_px": 15,
            "exit_border_frames": 2,
            "max_lost_frames": 3,
            "sam_history_window": 2,
            "frame_cache_size": 3,
            "reid_threshold": 0.78,
        },
    }

    vec_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    # Frame schedule:
    # 0: 0 detections (0-person start)
    # 1: person A enters at (40, 20, 60, 80)
    # 2: person A + new person B at (80, 20, 100, 80) (two boxes -> single backbone pass!)
    # 3: person A moves toward right border (106, 20, 120, 80), B missing
    # 4-5: person A disappears near right border -> exits; B becomes LOST then EXITED by frame 6 -> resets SAM!
    # 7: person A re-enters at (50, 20, 70, 80) -> REENTERED with original ID 1
    det_schedule = {
        0: [],
        1: [((40, 20, 60, 80), 0.90)],
        2: [((45, 20, 65, 80), 0.90), ((80, 20, 100, 80), 0.85)],
        3: [((106, 20, 120, 80), 0.90)],
        4: [],
        5: [],
        6: [],
        7: [((50, 20, 70, 80), 0.92)],
    }

    current_frame = {"idx": 0}

    def fake_detector(_frame):
        return iter(det_schedule[current_frame["idx"]])

    def fake_features(region):
        # Identify A vs B deterministically using encoded pixel value
        val = int(region[region > 0].mean()) if np.any(region > 0) else 0
        return vec_a if val < 150 else vec_b

    video_pred = FakeVideoPredictor(image_size=32, wipe_cached_on_reset=True)
    # Pre-populate SAM propagation masks for active frames
    video_pred.masks_by_frame_and_id[(2, 1)] = _make_rect_mask(h, w, (45, 20, 65, 80))
    video_pred.masks_by_frame_and_id[(3, 1)] = _make_rect_mask(h, w, (106, 20, 120, 80))
    video_pred.masks_by_frame_and_id[(3, 2)] = _make_rect_mask(h, w, (80, 20, 100, 80))
    video_pred.masks_by_frame_and_id[(4, 1)] = _make_rect_mask(h, w, (112, 20, 120, 80))

    image_pred = FakeImagePredictor(h, w)
    runner = MultiPersonSAMRunner(
        config,
        "cpu",
        video_info=info,
        detector=fake_detector,
        features=fake_features,
        video_predictor=video_pred,
        image_predictor=image_pred,
    )

    directives = {}
    for t in range(8):
        current_frame["idx"] = t
        frame = np.full((h, w, 3), 100, dtype=np.uint8)
        frame[:, 78:102] = 200  # distinct intensity for person B
        d = runner.process_frame(t, frame)
        directives[t] = d

        # Cached features cleared for keys < t
        assert all(k >= t for k in runner.inference_state["cached_features"])
        # Non-cond history bounded by sam_history_window=2
        for obj_out in runner.inference_state["output_dict_per_obj"].values():
            assert all(k >= t - 2 for k in obj_out["non_cond_frame_outputs"])

    # Frame 0 had 0 detections -> no backbone or SAM propagation calls
    assert directives[0].emitted_tracks == []
    assert 0 not in video_pred.propagate_calls

    # Frame 1 registered person A as track_id=1
    assert [obs.track_id for obs in directives[1].emitted_tracks] == [1]
    assert directives[1].emitted_tracks[0].state == TrackingState.NEW
    assert (1, 1) in video_pred.add_calls

    # Frame 2 had 2 detections -> only ONE backbone feature extraction for frame 2!
    assert video_pred.feature_calls.count(2) == 1
    assert sorted(obs.track_id for obs in directives[2].emitted_tracks) == [1, 2]

    # Removing the last remaining object reset SAM state while preserving/restoring cached_features
    assert len(video_pred.remove_calls) >= 2
    assert video_pred.reset_calls >= 1

    # Frame 7 re-entry keeps original track_id=1
    reentered = [
        obs for obs in directives[7].emitted_tracks if obs.state == TrackingState.REENTERED
    ]
    assert len(reentered) == 1
    assert reentered[0].track_id == 1


def test_remove_before_register_and_cached_features_restored():
    h, w = 80, 100
    info = VideoInfo(fps=10.0, width=w, height=h, frame_count=3)
    config = {
        "acceptance_threshold": 0.75,
        "ambiguity_margin": 0.05,
        "lost_after": 1,
        "max_center_jump_fraction": 0.25,
        "continuity_frames": 2,
        "multi_person": {
            "confirm_frames": 1,
            "confirm_high_conf": 0.5,
            "sam_only_patience": 0,
            "max_lost_frames": 1,
        },
    }
    video_pred = FakeVideoPredictor(image_size=32, wipe_cached_on_reset=True)
    image_pred = FakeImagePredictor(h, w)

    order_log: list[str] = []
    orig_remove = video_pred.remove_object
    orig_add = video_pred.add_new_mask

    def spy_remove(state, obj_id, **kwargs):
        order_log.append(f"remove:{obj_id}")
        return orig_remove(state, obj_id, **kwargs)

    def spy_add(state, frame_idx, obj_id, mask):
        order_log.append(f"add:{obj_id}")
        assert frame_idx in state["cached_features"]
        return orig_add(state, frame_idx, obj_id, mask)

    video_pred.remove_object = spy_remove
    video_pred.add_new_mask = spy_add

    vec_a = np.array([1.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0], dtype=np.float32)
    sched = {0: [((10, 10, 30, 50), 0.9)], 1: [((60, 10, 80, 50), 0.9)]}
    cur = {"t": 0}

    runner = MultiPersonSAMRunner(
        config,
        "cpu",
        video_info=info,
        detector=lambda _f: iter(sched[cur["t"]]),
        features=lambda reg: vec_a if reg.mean() < 120 else vec_b,
        video_predictor=video_pred,
        image_predictor=image_pred,
    )

    frame0 = np.full((h, w, 3), 80, dtype=np.uint8)
    runner.process_frame(0, frame0)

    cur["t"] = 1
    frame1 = np.full((h, w, 3), 180, dtype=np.uint8)
    runner.process_frame(1, frame1)

    # Track 1 must be removed before Track 2 is added on frame 1
    assert order_log == ["add:1", "remove:1", "add:2"]
    assert 1 in runner.inference_state["cached_features"]


def test_multi_frame_output_artifacts_confidence_none_and_overlap_masks(tmp_path):
    h, w = 48, 64
    info = VideoInfo(fps=10.0, width=w, height=h, frame_count=3)
    m1 = _make_rect_mask(h, w, (4, 6, 24, 30))
    m2 = _make_rect_mask(h, w, (16, 10, 40, 34))

    with MultiFrameOutput(tmp_path, info, save_masks=True) as writer:
        # Frame 0: 0 tracks
        writer.write(0, np.zeros((h, w, 3), dtype=np.uint8), [], processing_time=0.25, total_ids=0)
        # Frame 1: Track 1 (conf=None, SAM-only) + Track 2 (conf=0.9, overlapping)
        writer.write(
            1,
            np.full((h, w, 3), 40, dtype=np.uint8),
            [
                TrackObservation(
                    track_id=1,
                    state=TrackingState.TRACKED,
                    box=(4, 6, 24, 30),
                    mask=m1,
                    mask_area=int(np.count_nonzero(m1)),
                    confidence=None,
                ),
                TrackObservation(
                    track_id=2,
                    state=TrackingState.NEW,
                    box=(16, 10, 40, 34),
                    mask=m2,
                    mask_area=int(np.count_nonzero(m2)),
                    confidence=0.90,
                    association_score=0.88,
                ),
            ],
            processing_time=0.5,
            total_ids=2,
        )
        # Frame 2: OCCLUDED track with mask=None and confidence=None
        writer.write(
            2,
            np.full((h, w, 3), 20, dtype=np.uint8),
            [
                TrackObservation(
                    track_id=1,
                    state=TrackingState.OCCLUDED,
                    box=(6, 6, 26, 30),
                    mask=None,
                    mask_area=0,
                    confidence=None,
                )
            ],
            processing_time=0.2,
            total_ids=2,
        )

    plot_multi_tracking(tmp_path)

    # Verify video
    with open_video(tmp_path / "annotated.mp4") as (_, frames):
        assert sum(1 for _ in frames) == 3

    # Verify CSV schema and empty-frame handling
    with (tmp_path / "tracking.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == MULTI_CSV_COLUMNS
    assert len(rows) == 4  # header + 2 rows on frame 1 + 1 row on frame 2 (0 rows on frame 0)

    # Verify JSON includes 0-track frame 0
    payload = json.loads((tmp_path / "tracking.json").read_text(encoding="utf-8"))
    assert len(payload["frames"]) == 3
    assert payload["frames"][0]["tracks"] == []
    assert payload["frames"][1]["tracks"][0]["detection_confidence"] is None

    # Verify 16-bit PNG mask & highest-confidence overlap resolution
    mask1_path = tmp_path / "masks" / "000001.png"
    assert mask1_path.is_file()
    raw = cv2.imdecode(np.frombuffer(mask1_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16
    assert raw[15, 20] == 2  # overlap pixel goes to higher-confidence Track 2
    assert raw[8, 6] == 1    # non-overlapping Track 1 pixel
    assert raw[0, 0] == 0    # background

    assert (tmp_path / "tracking.png").stat().st_size > 0


def test_cli_track_multi_with_mocked_runner(tmp_path, monkeypatch):
    jpeg_dir = tmp_path / "images"
    jpeg_dir.mkdir()
    for i in range(1, 4):
        cv2.imwrite(str(jpeg_dir / f"{i:06d}.jpg"), np.full((48, 64, 3), i * 30, dtype=np.uint8))

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("device: cpu\n", encoding="utf-8")
    out_dir = tmp_path / "out_run"

    class StubRunner:
        def __init__(self, config, device, *, video_info, sam_checkpoint=None, seekable_paths=None):
            self.tracker = MultiPersonTracker(config, frame_shape=(video_info.height, video_info.width))
            self.h = video_info.height
            self.w = video_info.width

        def process_frame(self, frame_idx, bgr_frame):
            mask = _make_rect_mask(self.h, self.w, (10, 10, 30, 40))
            from src.multi_tracker import Detection

            return self.tracker.step(
                frame_idx,
                [Detection(box=(10, 10, 30, 40), confidence=0.85, mask=mask)],
            )

    monkeypatch.setattr("src.main.MultiPersonSAMRunner", StubRunner)
    main(
        [
            "track-multi",
            str(jpeg_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--start-frame",
            "0",
            "--max-frames",
            "2",
            "--save-masks",
        ]
    )

    assert (out_dir / "annotated.mp4").is_file()
    assert (out_dir / "tracking.csv").is_file()
    assert (out_dir / "tracking.json").is_file()
    assert (out_dir / "tracking.png").is_file()
    assert (out_dir / "run.json").is_file()
    assert (out_dir / "masks" / "000000.png").is_file()
    assert (out_dir / "masks" / "000001.png").is_file()
    assert not (out_dir / "masks" / "000002.png").exists()
