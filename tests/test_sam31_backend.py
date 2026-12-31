"""CPU-runnable unit tests for src.sam31_backend (no GPU, weights, or network required)."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pytest
import yaml

from src.sam31_backend import (
    Sam31Config,
    Sam31FrameSource,
    Sam31Observation,
    Sam31ObservationCache,
    Sam31PreflightReport,
    Sam31UnavailableError,
    Sam31VideoBackend,
    _inspect_sam3_package,
    decode_sam31_outputs,
    preflight_sam31,
)


def test_preflight_revision_prefers_installed_git_commit(monkeypatch):
    import importlib.metadata

    sam3 = types.ModuleType("sam3")
    sam3.__version__ = "0.1.0"
    builder_module = types.ModuleType("sam3.model_builder")
    builder_module.build_sam3_predictor = lambda version="sam3.1": None
    git_install = types.SimpleNamespace(
        version="0.1.0", read_text=lambda name: '{"vcs_info":{"commit_id":"pinned-revision"}}',
    )
    monkeypatch.setitem(sys.modules, "sam3", sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", builder_module)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: git_install)
    assert _inspect_sam3_package() == (True, "pinned-revision", True)

FORBIDDEN_IMPORTS = {
    "src.multi_sam",
    "src.detector",
    "src.features",
    "src.segment",
    "src.native",
    "sam2",
    "ultralytics",
}


def _make_jpeg_sequence(root: Path, count: int, h: int = 40, w: int = 60) -> Path:
    seq_dir = root / "jpeg_seq"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        frame = np.full((h, w, 3), fill_value=(i * 20) % 255, dtype=np.uint8)
        frame[2:8, 2:10] = (10 + i, 50 + i, 200 - i)
        ok, buf = cv2.imencode(".jpg", frame)
        assert ok
        (seq_dir / f"{i + 1:06d}.jpg").write_bytes(buf.tobytes())
    return seq_dir


def _make_mp4_video(
    root: Path, count: int, h: int = 32, w: int = 48, fps: float = 20.0
) -> Path:
    video_path = root / "clip.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    assert writer.isOpened()
    try:
        for i in range(count):
            frame = np.full((h, w, 3), fill_value=(i * 30) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return video_path


class FakeSam31Predictor:
    """Deterministic in-memory mock implementing the SAM 3.1 request/stream contract."""

    def __init__(
        self,
        frame_outputs: dict[int, dict[str, Any]],
        *,
        fail_on_frame: int | None = None,
        skip_prompt_frame_in_stream: bool = False,
    ) -> None:
        self.frame_outputs = frame_outputs
        self.fail_on_frame = fail_on_frame
        self.skip_prompt_frame_in_stream = skip_prompt_frame_in_stream
        self.requests: list[dict[str, Any]] = []
        self.stream_requests: list[dict[str, Any]] = []
        self.staged_file_counts: list[int] = []
        self.closed_sessions: list[str] = []
        self.removed_objects: list[int] = []

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(req)
        rtype = req["type"]
        if rtype == "start_session":
            rp = Path(req["resource_path"])
            if rp.is_dir():
                self.staged_file_counts.append(len(list(rp.glob("*.jpg"))))
            return {"session_id": "sess-001"}
        if rtype == "add_prompt":
            f_idx = int(req["frame_index"])
            return {"frame_index": f_idx, "outputs": self.frame_outputs[f_idx]}
        if rtype == "remove_object":
            self.removed_objects.append(int(req["obj_id"]))
            return {"ok": True}
        if rtype == "close_session":
            self.closed_sessions.append(str(req["session_id"]))
            return {"ok": True}
        raise ValueError(f"Unknown request type: {rtype}")

    def handle_stream_request(self, req: dict[str, Any]):
        self.stream_requests.append(req)
        assert req["propagation_direction"] == "forward"
        start = int(req["start_frame_index"])
        max_num = int(req["max_frame_num_to_track"])
        first = start + (1 if self.skip_prompt_frame_in_stream else 0)
        for f_idx in range(first, start + max_num):
            if self.fail_on_frame is not None and f_idx == self.fail_on_frame:
                raise RuntimeError(f"Simulated predictor failure at frame {f_idx}")
            if f_idx in self.frame_outputs:
                yield {"frame_index": f_idx, "outputs": self.frame_outputs[f_idx]}


def test_import_isolation_ast() -> None:
    backend_path = Path("src/sam31_backend.py")
    tree = ast.parse(backend_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 1 and mod:
                imported.add(f"src.{mod}")
            elif mod:
                imported.add(mod)
    for name in imported:
        for forbidden in FORBIDDEN_IMPORTS:
            assert not (
                name == forbidden or name.startswith(forbidden + ".")
            ), f"Forbidden import found in sam31_backend.py: {name}"


def test_sam31_config_and_yaml_loading() -> None:
    yaml_cfg = yaml.safe_load(Path("configs/sam31_vit_kalman.yaml").read_text(encoding="utf-8"))
    cfg = Sam31Config.from_dict(yaml_cfg)
    assert cfg.version == "sam3.1"
    assert cfg.text_prompt == "person"
    assert cfg.min_score == pytest.approx(0.25)
    assert cfg.min_mask_area == 16

    with pytest.raises(Sam31UnavailableError):
        Sam31Config.from_dict({"sam31": {"version": "sam2"}})
    with pytest.raises(Sam31UnavailableError):
        Sam31Config.from_dict({"sam31": {"version": "sam3"}})


def test_no_fallback_on_missing_prerequisites_and_bad_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real local CPU host without sam3/CUDA must raise Sam31UnavailableError.
    with pytest.raises(Sam31UnavailableError) as exc_info:
        Sam31VideoBackend({"sam31": {"checkpoint_path": "nonexistent.pt"}})
    msg = str(exc_info.value)
    assert "requirements-sam31.txt" in msg
    assert "sam31_setup.md" in msg
    assert "sam31_colab_setup.ipynb" in msg

    # Mocked sam3 where build_sam3_predictor lacks 'version' parameter -> must raise.
    fake_sam3 = types.ModuleType("sam3")
    fake_builder_mod = types.ModuleType("sam3.model_builder")

    def legacy_builder(checkpoint_path: str) -> Any:  # no 'version' param
        return object()

    fake_builder_mod.build_sam3_predictor = legacy_builder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_builder_mod)

    report = preflight_sam31()
    assert report.sam3_installed is True
    assert report.sam31_supported is False
    assert report.ready_for_gpu_inference is False

    # Stringified annotation (as with `from __future__ import annotations`) rejecting 'sam3.1'
    def stringified_no_sam31(version: "Literal['sam3']" = "sam3") -> Any:
        return object()

    fake_builder_mod.build_sam3_predictor = stringified_no_sam31  # type: ignore[attr-defined]
    report2 = preflight_sam31()
    assert report2.sam3_installed is True
    assert report2.sam31_supported is False

    # Stringified annotation including 'sam3.1'
    def stringified_with_sam31(version: "Literal['sam3', 'sam3.1']" = "sam3.1") -> Any:
        return object()

    fake_builder_mod.build_sam3_predictor = stringified_with_sam31  # type: ignore[attr-defined]
    report3 = preflight_sam31()
    assert report3.sam3_installed is True
    assert report3.sam31_supported is True


def test_preflight_secret_safety_checksum_and_ready_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = tmp_path / "sam3.1_multiplex.pt"
    ckpt.write_bytes(b"mock-sam31-weights")
    expected_sha = hashlib.sha256(b"mock-sam31-weights").hexdigest()

    secret = "hf_super_secret_token_value_987654"
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)

    report = preflight_sam31(
        {"sam31": {"checkpoint_path": str(ckpt)}},
        compute_checksum=True,
    )
    assert isinstance(report, Sam31PreflightReport)
    assert report.checkpoint_exists is True
    assert report.checkpoint_sha256 == expected_sha
    assert report.hf_token_configured is True

    captured = capsys.readouterr()
    serialized = json.dumps(asdict(report))
    assert secret not in serialized
    assert secret not in captured.out
    assert secret not in captured.err

    # Now mock full ready environment (Python 3.12, Torch 2.7, CUDA 12.6, sam3.1).
    monkeypatch.setattr(sys, "version_info", (3, 12, 4, "final", 0))
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.7.0+cu126"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.6")  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        get_device_name=lambda idx: "NVIDIA L4",
        mem_get_info=lambda idx: (20 * 1024**3, 24 * 1024**3),
        is_bf16_supported=lambda: True,
        get_device_capability=lambda idx: (8, 9),
    )

    fake_sam3 = types.ModuleType("sam3")
    fake_sam3.__version__ = "0.1.0+abc123"  # type: ignore[attr-defined]
    fake_builder_mod = types.ModuleType("sam3.model_builder")
    captured_calls: list[dict[str, Any]] = []

    class DummyPredictor:
        def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
            return {}

        def handle_stream_request(self, req: dict[str, Any]):
            return iter([])

    def build_sam3_predictor(
        version: Literal["sam3", "sam3.1"] = "sam3.1",
        checkpoint_path: str | None = None,
        gpus_to_use: list[int] | None = None,
    ) -> DummyPredictor:
        captured_calls.append(
            {
                "version": version,
                "checkpoint_path": checkpoint_path,
                "gpus_to_use": gpus_to_use,
            }
        )
        return DummyPredictor()

    fake_builder_mod.build_sam3_predictor = build_sam3_predictor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_builder_mod)

    ready_report = preflight_sam31({"sam31": {"checkpoint_path": str(ckpt)}}, device="cuda:0")
    assert ready_report.ready_for_gpu_inference is True
    assert ready_report.missing_prerequisites == []
    assert ready_report.gpu_name == "NVIDIA L4"
    assert ready_report.vram_total_mb == 24 * 1024
    assert ready_report.bf16_supported is True
    assert ready_report.sam31_supported is True

    backend = Sam31VideoBackend({"sam31": {"checkpoint_path": str(ckpt)}}, device="cuda:0")
    assert isinstance(backend.predictor, DummyPredictor)
    assert captured_calls == [
        {
            "version": "sam3.1",
            "checkpoint_path": str(ckpt),
            "gpus_to_use": [0],
        }
    ]


def test_sam31_frame_source_jpeg_and_mp4_slicing(tmp_path: Path) -> None:
    jpeg_dir = _make_jpeg_sequence(tmp_path, count=6, h=40, w=60)
    with Sam31FrameSource(jpeg_dir, start_frame=2, max_frames=3, default_fps=25.0) as src:
        assert len(src) == 3
        assert len(src.frame_paths) == 3
        assert src.fps == pytest.approx(25.0)
        assert src.frame_shape == (40, 60)
        assert src.info.frame_count == 3
        items = list(src)
        assert [idx for idx, _, _ in items] == [0, 1, 2]
        assert [round(ts, 4) for _, ts, _ in items] == [0.0, 0.04, 0.08]
        assert np.array_equal(src.read_frame(0), items[0][2])
        assert np.array_equal(src.read_frame(2), items[2][2])
        with pytest.raises(IndexError):
            src.read_frame(3)

    mp4_path = _make_mp4_video(tmp_path, count=6, h=32, w=48, fps=20.0)
    with Sam31FrameSource(mp4_path, start_frame=2, max_frames=3) as vsrc:
        assert len(vsrc) == 3
        assert vsrc.fps == pytest.approx(20.0)
        assert vsrc.frame_shape == (32, 48)
        v_items = list(vsrc)
        assert [idx for idx, _, _ in v_items] == [0, 1, 2]
        assert [round(ts, 4) for _, ts, _ in v_items] == [0.0, 0.05, 0.1]
        assert vsrc.read_frame(1).shape == (32, 48, 3)


def test_decode_sam31_outputs_validation_and_dedup() -> None:
    h, w = 100, 200
    m1 = np.zeros((h, w), dtype=bool)
    m1[10:60, 20:80] = True  # area = 3000
    m2_dup = np.zeros((h, w), dtype=bool)
    m2_dup[15:55, 25:75] = True  # contained inside m1 (containment = 1.0)
    m3_tiny = np.zeros((h, w), dtype=bool)
    m3_tiny[0:2, 0:2] = True  # area = 4 < 16
    m4_low = np.zeros((h, w), dtype=bool)
    m4_low[60:90, 100:150] = True  # low score
    m5_nan = np.zeros((h, w), dtype=bool)
    m5_nan[60:90, 100:150] = True  # NaN score
    m6_valid_pixel_box = np.zeros((h, w), dtype=bool)
    m6_valid_pixel_box[20:70, 120:170] = True  # area = 2500, invalid box -> mask_box fallback

    # Normalized boxes for m1..m5, invalid negative-w box for m6 (tested separately for pixel scale too)
    outputs = {
        "out_binary_masks": np.stack([m1, m2_dup, m3_tiny, m4_low, m5_nan, m6_valid_pixel_box]),
        "out_boxes_xywh": np.array(
            [
                [0.10, 0.10, 0.30, 0.50],  # normalized -> (20, 10, 80, 60)
                [0.125, 0.15, 0.25, 0.40],
                [0.0, 0.0, 0.01, 0.02],
                [0.50, 0.60, 0.25, 0.30],
                [0.50, 0.60, 0.25, 0.30],
                [-10.0, -5.0, 0.0, 0.0],  # invalid -> falls back to mask_box(m6)
            ],
            dtype=np.float32,
        ),
        "out_probs": np.array([0.92, 0.75, 0.99, 0.10, float("nan"), 0.85], dtype=np.float32),
        "out_obj_ids": np.array([1, 2, 3, 4, 5, 6], dtype=np.int64),
    }

    obs = decode_sam31_outputs(outputs, frame_idx=0, timestamp=0.0, frame_shape=(h, w))
    assert [o.sam_obj_id for o in obs] == [1, 6]
    assert obs[0].box == (20, 10, 80, 60)
    assert obs[1].box == (120, 20, 170, 70)

    # Pixel-scale box clipping test
    pixel_outputs = {
        "out_binary_masks": np.stack([m6_valid_pixel_box]),
        "out_boxes_xywh": np.array([[115.0, 15.0, 120.0, 60.0]], dtype=np.float32),
        "out_probs": np.array([0.88], dtype=np.float32),
        "out_obj_ids": np.array([11], dtype=np.int64),
    }
    pix_obs = decode_sam31_outputs(pixel_outputs, frame_idx=1, timestamp=0.05, frame_shape=(h, w))
    assert len(pix_obs) == 1
    assert pix_obs[0].box == (115, 15, 200, 75)

    # Missing key raises Sam31UnavailableError
    with pytest.raises(Sam31UnavailableError):
        decode_sam31_outputs({"out_binary_masks": np.zeros((0, h, w))}, 0, 0.0, (h, w))


def test_video_session_slicing_forward_rediscovery_and_cleanup(tmp_path: Path) -> None:
    jpeg_dir = _make_jpeg_sequence(tmp_path, count=6, h=40, w=60)
    m_p1 = np.zeros((40, 60), dtype=bool)
    m_p1[5:25, 5:20] = True
    m_p1_dup = np.zeros((40, 60), dtype=bool)
    m_p1_dup[6:24, 6:19] = True  # duplicate spawned by rediscovery
    m_p2_new = np.zeros((40, 60), dtype=bool)
    m_p2_new[10:35, 35:55] = True  # new arrival at clip frame 2

    frame_outputs = {
        0: {
            "out_binary_masks": np.stack([m_p1]),
            "out_boxes_xywh": np.array([[5.0, 5.0, 15.0, 20.0]]),
            "out_probs": np.array([0.90]),
            "out_obj_ids": np.array([1]),
        },
        1: {
            "out_binary_masks": np.stack([m_p1]),
            "out_boxes_xywh": np.array([[5.0, 5.0, 15.0, 20.0]]),
            "out_probs": np.array([0.89]),
            "out_obj_ids": np.array([1]),
        },
        2: {
            "out_binary_masks": np.stack([m_p1, m_p1_dup, m_p2_new]),
            "out_boxes_xywh": np.array(
                [[5.0, 5.0, 15.0, 20.0], [6.0, 6.0, 13.0, 18.0], [35.0, 10.0, 20.0, 25.0]]
            ),
            "out_probs": np.array([0.91, 0.96, 0.88]),  # dup 99 has higher conf than active 1
            "out_obj_ids": np.array([1, 99, 2]),
        },
        3: {
            "out_binary_masks": np.stack([m_p1, m_p1_dup, m_p2_new]),
            "out_boxes_xywh": np.array(
                [[5.0, 5.0, 15.0, 20.0], [6.0, 6.0, 13.0, 18.0], [35.0, 10.0, 20.0, 25.0]]
            ),
            "out_probs": np.array([0.90, 0.84, 0.87]),
            "out_obj_ids": np.array([1, 99, 2]),
        },
    }

    predictor = FakeSam31Predictor(frame_outputs)
    backend = Sam31VideoBackend(
        {"sam31": {"rediscovery_interval": 2, "text_prompt": "person"}},
        predictor=predictor,
    )
    results = list(backend.run_video_session(jpeg_dir, fps=10.0, start_frame=2, max_frames=4))
    assert [f_idx for f_idx, _, _ in results] == [0, 1, 2, 3]
    assert predictor.staged_file_counts == [4]
    assert predictor.closed_sessions == ["sess-001"]
    assert 99 in predictor.removed_objects

    # Verify staged temp directory was cleaned up
    start_reqs = [r for r in predictor.requests if r["type"] == "start_session"]
    assert not Path(start_reqs[0]["resource_path"]).exists()

    # Frame 2 & 3 should keep active ID 1 and newly arrived ID 2, suppressing duplicate ID 99
    assert [o.sam_obj_id for o in results[2][2]] == [1, 2]
    assert [o.sam_obj_id for o in results[3][2]] == [1, 2]

    # Verify add_prompt targeted frame_index=0 and 2 with "person", forward-only
    prompts = [r for r in predictor.requests if r["type"] == "add_prompt"]
    assert [(p["frame_index"], p["text"]) for p in prompts] == [(0, "person"), (2, "person")]
    assert all(sr["propagation_direction"] == "forward" for sr in predictor.stream_requests)

    # Exception mid-stream must still call close_session and clean staged temp dir
    failing_predictor = FakeSam31Predictor(frame_outputs, fail_on_frame=2)
    failing_backend = Sam31VideoBackend({"sam31": {"rediscovery_interval": 0}}, predictor=failing_predictor)
    with pytest.raises(RuntimeError, match="Simulated predictor failure"):
        list(failing_backend.run_video_session(jpeg_dir, start_frame=1, max_frames=4))
    assert failing_predictor.closed_sessions == ["sess-001"]
    staged_fail = Path(failing_predictor.requests[0]["resource_path"])
    assert not staged_fail.exists()

    # MP4 slicing test with skip_prompt_frame_in_stream=True
    mp4_path = _make_mp4_video(tmp_path, count=5, h=40, w=60, fps=10.0)
    mp4_pred = FakeSam31Predictor(frame_outputs, skip_prompt_frame_in_stream=True)
    mp4_backend = Sam31VideoBackend({"sam31": {}}, predictor=mp4_pred)
    mp4_res = list(mp4_backend.run_video_session(mp4_path, start_frame=1, max_frames=2))
    assert [f_idx for f_idx, _, _ in mp4_res] == [0, 1]
    assert mp4_pred.closed_sessions == ["sess-001"]


def test_observation_cache_roundtrip(tmp_path: Path) -> None:
    m1 = np.zeros((20, 30), dtype=bool)
    m1[2:12, 4:14] = True
    obs0 = Sam31Observation(
        frame_index=0,
        timestamp=0.0,
        sam_obj_id=7,
        box=(4, 2, 14, 12),
        mask=m1,
        mask_area=int(m1.sum()),
        confidence=0.93,
        source="sam31_prompt",
    )
    obs_by_frame = {0: [obs0], 1: []}
    cache_path = Sam31ObservationCache.save(
        tmp_path / "cache" / "seq0005.npz",
        obs_by_frame,
        metadata={"seq": "0005", "version": "sam3.1"},
    )
    assert cache_path.is_file()
    loaded_obs, loaded_meta = Sam31ObservationCache.load(cache_path)
    assert loaded_meta == {"seq": "0005", "version": "sam3.1"}
    assert list(loaded_obs.keys()) == [0, 1]
    assert loaded_obs[1] == []
    assert len(loaded_obs[0]) == 1
    restored = loaded_obs[0][0]
    assert restored.sam_obj_id == 7
    assert restored.box == (4, 2, 14, 12)
    assert restored.confidence == pytest.approx(0.93)
    assert np.array_equal(restored.mask, m1)
