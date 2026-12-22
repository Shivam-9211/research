"""CPU-runnable integration tests for SAM 3.1 + ViT-B/16 + Kalman CLI, outputs, and metrics."""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
import pytest

from src.evaluate import main as evaluate_main
from src.main import main as cli_main
from src.metrics_multi import _load_prediction_rows, evaluate_multi
from src.mots_dataset import MOTSFrameGT, encode_coco_rle
from src.sam31_backend import (
    Sam31Observation,
    Sam31ObservationCache,
    preflight_sam31,
)
from src.sam31_tracker import Sam31TrackObservation, TrackingState
from src.tracking_output import (
    MULTI_CSV_COLUMNS,
    SAM31_CSV_COLUMNS,
    MultiFrameOutput,
)
from src.video import VideoInfo, open_video
from src.vit_features import EMBEDDING_DIM

FORBIDDEN_IMPORTS = {
    "ultralytics",
    "sam2",
    "src.detector",
    "src.features",
    "src.segment",
    "src.native",
    "src.multi_sam",
}

NEW_RESEARCH_MODULES = (
    "src/sam31_backend.py",
    "src/vit_features.py",
    "src/kalman_filter.py",
    "src/sam31_tracker.py",
)


def _rect_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c > x1c and y2c > y1c:
        mask[y1c:y2c, x1c:x2c] = True
    return mask


class _ColorViTExtractor:
    """Offline 768-D appearance extractor keyed by dominant BGR color in crop."""

    def __init__(self, device: str = "cpu", config: Any = None, **_kwargs: Any) -> None:
        self.device = device
        self.config = config

    def extract_batch(
        self,
        bgr_frame: np.ndarray,
        items: list[tuple[tuple[int, int, int, int], np.ndarray | None]],
    ) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = []
        for box, mask in items:
            x1, y1, x2, y2 = box
            crop_bgr = bgr_frame[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                out.append(None)
                continue
            if mask is not None:
                m_crop = mask[y1:y2, x1:x2]
                fg = crop_bgr[m_crop]
            else:
                fg = crop_bgr.reshape(-1, 3)
            if fg.size == 0:
                out.append(None)
                continue
            mean_bgr = fg.mean(axis=0)
            dom = int(np.argmax(mean_bgr))
            vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            vec[dom * 100] = 1.0
            out.append(vec)
        return out


def _build_occlusion_clip(tmp_path: Path) -> tuple[Path, Path, dict[int, list[Sam31Observation]], list[dict[int, tuple[int, int, int, int]]]]:
    """Build an 8-frame synthetic clip with partial & complete occlusion + reappearance."""
    h, w = 120, 200
    images_dir = tmp_path / "images" / "0005"
    txt_dir = tmp_path / "instances_txt"
    images_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    # Person 1 (Blue, GT 2001, SAM 11) walks right behind stationary Person 2 (Red, GT 2002, SAM 22).
    # Frames 0-2: separated -> visible
    # Frame 3: partial overlap (IoU >= 0.20)
    # Frames 4-5: Person 1 completely occluded behind Person 2 (absent from GT & SAM)
    # Frames 6-7: Person 1 reappears on the right with a NEW SAM ID 99
    gt_boxes_by_frame: list[dict[int, tuple[int, int, int, int]]] = [
        {2001: (20, 25, 50, 95), 2002: (95, 25, 130, 95)},
        {2001: (40, 25, 70, 95), 2002: (95, 25, 130, 95)},
        {2001: (60, 25, 90, 95), 2002: (95, 25, 130, 95)},
        {2001: (80, 25, 110, 95), 2002: (95, 25, 130, 95)},
        {2002: (95, 25, 130, 95)},
        {2002: (95, 25, 130, 95)},
        {2001: (140, 25, 170, 95), 2002: (95, 25, 130, 95)},
        {2001: (160, 25, 190, 95), 2002: (95, 25, 130, 95)},
    ]

    sam_id_map = {
        0: {2001: 11, 2002: 22},
        1: {2001: 11, 2002: 22},
        2: {2001: 11, 2002: 22},
        3: {2001: 11, 2002: 22},
        4: {2002: 22},
        5: {2002: 22},
        6: {2001: 99, 2002: 22},  # SAM swapped/assigned new ID 99 after occlusion
        7: {2001: 99, 2002: 22},
    }

    color_map = {2001: (220, 30, 30), 2002: (30, 30, 220)}
    obs_by_frame: dict[int, list[Sam31Observation]] = {}
    rle_lines: list[str] = []

    for t, gt_map in enumerate(gt_boxes_by_frame):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for gid in sorted(gt_map):
            x1, y1, x2, y2 = gt_map[gid]
            frame[y1:y2, x1:x2] = color_map[gid]
        cv2.imwrite(str(images_dir / f"{t + 1:06d}.jpg"), frame)

        obs_list: list[Sam31Observation] = []
        for gid in sorted(gt_map):
            box = gt_map[gid]
            mask = _rect_mask(h, w, box)
            rle_lines.append(f"{t + 1} {gid} 2 {h} {w} {encode_coco_rle(mask)}")
            obs_list.append(
                Sam31Observation(
                    frame_index=t,
                    timestamp=t / 10.0,
                    sam_obj_id=sam_id_map[t][gid],
                    box=box,
                    mask=mask,
                    mask_area=int(np.count_nonzero(mask)),
                    confidence=0.92,
                    source="sam31_prompt" if t == 0 else "sam31_propagate",
                )
            )
        obs_by_frame[t] = obs_list

    txt_path = txt_dir / "0005.txt"
    txt_path.write_text("\n".join(rle_lines) + "\n", encoding="utf-8")
    return images_dir, txt_path, obs_by_frame, gt_boxes_by_frame


def test_ast_and_runtime_import_isolation_across_all_new_modules() -> None:
    for rel_path in NEW_RESEARCH_MODULES:
        tree = ast.parse(Path(rel_path).read_text(encoding="utf-8"))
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
        for mod in imported:
            for forbidden in FORBIDDEN_IMPORTS:
                assert not (
                    mod == forbidden or mod.startswith(forbidden + ".")
                ), f"Forbidden import {mod!r} found in {rel_path}"

    # Runtime isolation in a clean subprocess
    probe = (
        "import sys; "
        "import src.sam31_backend, src.vit_features, src.kalman_filter, src.sam31_tracker; "
        "bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in "
        + repr(sorted(FORBIDDEN_IMPORTS))
        + ")]; "
        "assert not bad, f'Forbidden runtime imports: {bad}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_preflight_sam31_cli_not_ready_and_mocked_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "hf_test_secret_never_print_12345"
    monkeypatch.setenv("HF_TOKEN", secret)

    # Local CPU host lacks sam3/CUDA -> exits 2 with JSON report + remediation
    with pytest.raises(SystemExit) as exc_missing:
        cli_main(["preflight-sam31", "--config", "configs/sam31_vit_kalman.yaml"])
    assert exc_missing.value.code == 2
    captured = capsys.readouterr()
    report_missing = json.loads(captured.out)
    assert report_missing["ready_for_gpu_inference"] is False
    assert report_missing["hf_token_configured"] is True
    assert len(report_missing.get("missing_prerequisites", [])) >= 1
    assert "requirements-sam31.txt" in captured.err
    assert secret not in captured.out
    assert secret not in captured.err

    # Mock ready environment -> exits 0 with checksum
    ckpt = tmp_path / "sam3.1_multiplex.pt"
    ckpt.write_bytes(b"sam31-weights")
    cfg_path = tmp_path / "sam31_ready.yaml"
    cfg_path.write_text(
        f"sam31:\n  version: sam3.1\n  checkpoint_path: {ckpt.as_posix()}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "version_info", (3, 12, 6, "final", 0))
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.7.0+cu126"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.6")  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        get_device_name=lambda _i: "NVIDIA A100",
        mem_get_info=lambda _i: (30 * 1024**3, 40 * 1024**3),
        is_bf16_supported=lambda: True,
        get_device_capability=lambda _i: (8, 0),
    )
    fake_sam3 = types.ModuleType("sam3")
    fake_sam3.__version__ = "0.1.0"  # type: ignore[attr-defined]
    fake_builder = types.ModuleType("sam3.model_builder")

    def build_sam3_predictor(
        version: Literal["sam3", "sam3.1"] = "sam3.1",
        checkpoint_path: str | None = None,
    ) -> Any:
        return object()

    fake_builder.build_sam3_predictor = build_sam3_predictor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_builder)

    cli_main(["preflight-sam31", "--config", str(cfg_path), "--device", "cuda:0", "--checksum"])
    captured_ok = capsys.readouterr()
    report_ok = json.loads(captured_ok.out)
    assert report_ok["ready_for_gpu_inference"] is True
    assert report_ok["checkpoint_sha256"] is not None
    assert secret not in captured_ok.out


def test_multiframeoutput_sam31_schema_and_prediction_only_isolation(tmp_path: Path) -> None:
    h, w = 48, 64
    info = VideoInfo(fps=10.0, width=w, height=h, frame_count=1)
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    vis_mask = _rect_mask(h, w, (4, 4, 20, 30))

    # Even if a caller passed a mask on a prediction-only track, writer must ignore it
    # and never paint pixels into annotated.mp4 or masks/000000.png.
    pred_obs = Sam31TrackObservation(
        track_id=2,
        state=TrackingState.OCCLUDED,
        box=(30, 8, 50, 36),
        mask=None,
        mask_area=0,
        confidence=None,
        sam_obj_id=22,
        observation_source="kalman_prediction_only",
        is_prediction_only=True,
        occlusion_level="complete",
        mahalanobis_d2=None,
    )
    vis_obs = Sam31TrackObservation(
        track_id=1,
        state=TrackingState.TRACKED,
        box=(4, 4, 20, 30),
        mask=vis_mask,
        mask_area=int(vis_mask.sum()),
        confidence=0.91,
        similarity_score=0.95,
        mask_iou_score=0.88,
        motion_score=0.92,
        association_score=0.91,
        sam_obj_id=11,
        observation_source="sam31_visible",
        is_prediction_only=False,
        occlusion_level="none",
        mahalanobis_d2=0.16,
    )

    with MultiFrameOutput(tmp_path, info, save_masks=True, schema_mode="sam31") as writer:
        writer.write(0, frame, [vis_obs, pred_obs], processing_time=0.1, total_ids=2)

    with (tmp_path / "tracking.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == SAM31_CSV_COLUMNS
    assert len(SAM31_CSV_COLUMNS) == len(MULTI_CSV_COLUMNS) + 5
    by_tid = {int(r["track_id"]): r for r in rows}
    assert by_tid[2]["is_prediction_only"] == "True"
    assert by_tid[2]["observation_source"] == "kalman_prediction_only"
    assert by_tid[2]["mask_area"] == "0"

    tjson = json.loads((tmp_path / "tracking.json").read_text(encoding="utf-8"))
    assert tjson["schema_version"] == "2.0-sam31"
    j_by_tid = {tr["track_id"]: tr for tr in tjson["frames"][0]["tracks"]}
    assert j_by_tid[2]["is_prediction_only"] is True
    assert j_by_tid[2]["sam_obj_id"] == 22
    assert j_by_tid[1]["mahalanobis_d2"] == pytest.approx(0.16)

    mask_png = cv2.imdecode(
        np.frombuffer((tmp_path / "masks" / "000000.png").read_bytes(), dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert set(np.unique(mask_png).tolist()) == {0, 1}  # Track 2 never painted


def test_track_sam31_from_cache_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images_dir, _, obs_by_frame, _ = _build_occlusion_clip(tmp_path)
    cache_path = Sam31ObservationCache.save(
        tmp_path / "sam_cache.npz",
        obs_by_frame,
        metadata={"checkpoint_sha256": "deadbeef"},
    )

    def _forbid_backend(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Sam31VideoBackend must NOT be instantiated with --from-sam-cache")

    monkeypatch.setattr("src.main.Sam31VideoBackend", _forbid_backend)
    monkeypatch.setattr("src.main.ViTFeatureExtractor", _ColorViTExtractor)

    out_dir = tmp_path / "run_cached"
    cli_main(
        [
            "track-sam31",
            str(images_dir),
            "--output",
            str(out_dir),
            "--config",
            "configs/sam31_vit_kalman.yaml",
            "--device",
            "cpu",
            "--ablation",
            "E",
            "--input-fps",
            "10.0",
            "--save-masks",
            "--from-sam-cache",
            str(cache_path),
        ]
    )

    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["mode"] == "track-sam31"
    assert run_meta["backend"] == "sam3.1"
    assert run_meta["text_prompt"] == "person"
    assert run_meta["ablation_mode"] == "E"
    assert run_meta["inference_mode"] == "offline_forward_causal_clip"
    assert run_meta["observation_source"] == "sam31_cache"
    assert run_meta["frames_processed"] == 8
    assert run_meta["checkpoint_sha256"] == "deadbeef"
    assert "stage_timings_s" in run_meta

    with (out_dir / "tracking.csv").open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == SAM31_CSV_COLUMNS

    df = pd.read_csv(out_dir / "tracking.csv")
    pred_only_df = df[df["is_prediction_only"] == True]  # noqa: E712
    assert not pred_only_df.empty
    assert set(pred_only_df["frame_index"].tolist()).issubset({4, 5})
    assert (pred_only_df["mask_area"] == 0).all()

    tjson = json.loads((out_dir / "tracking.json").read_text(encoding="utf-8"))
    assert tjson["schema_version"] == "2.0-sam31"
    assert len(tjson["frames"]) == 8

    # Complete occlusion frame 4 must NOT contain prediction-only track pixels in masks/000004.png
    for occ_f in pred_only_df["frame_index"].unique():
        occ_ids = set(
            pred_only_df[pred_only_df["frame_index"] == occ_f]["track_id"].astype(int).tolist()
        )
        m_png = cv2.imdecode(
            np.frombuffer((out_dir / "masks" / f"{int(occ_f):06d}.png").read_bytes(), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert occ_ids.isdisjoint(set(np.unique(m_png).tolist()))

    with open_video(out_dir / "annotated.mp4") as (_, decoded):
        assert sum(1 for _ in decoded) == 8
    assert (out_dir / "tracking.png").stat().st_size > 0


def test_track_sam31_live_mocked_backend_and_no_fallback_on_missing_prereqs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    images_dir, _, obs_by_frame, _ = _build_occlusion_clip(tmp_path)

    # 1. Missing prerequisites on local host -> fail fast, ZERO legacy fallback
    def _forbid_legacy(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Legacy YOLO/SAM2/ResNet fallback must NEVER be called")

    monkeypatch.setattr("src.main.PersonDetector", _forbid_legacy)
    monkeypatch.setattr("src.main.Features", _forbid_legacy)
    monkeypatch.setattr("src.main.Segmenter", _forbid_legacy)
    monkeypatch.setattr("src.main.MultiPersonSAMRunner", _forbid_legacy)

    with pytest.raises(SystemExit) as exc_fail:
        cli_main(
            [
                "track-sam31",
                str(images_dir),
                "--output",
                str(tmp_path / "fail_out"),
                "--config",
                "configs/sam31_vit_kalman.yaml",
                "--max-frames",
                "2",
            ]
        )
    assert exc_fail.value.code != 0
    err_txt = capsys.readouterr().err
    assert "requirements-sam31.txt" in err_txt

    # 2. Live mocked Sam31VideoBackend + --save-sam-cache
    class _StubBackend:
        def __init__(self, config: dict[str, Any], device: str = "auto") -> None:
            self.config = config
            self.device = device

        def run_video_session(
            self,
            resource_path: Path,
            *,
            fps: float = 30.0,
            start_frame: int = 0,
            max_frames: int | None = None,
            frame_shape: tuple[int, int] | None = None,
        ):
            for f_idx in sorted(obs_by_frame):
                yield f_idx, f_idx / fps, obs_by_frame[f_idx]

    monkeypatch.setattr("src.main.Sam31VideoBackend", _StubBackend)
    monkeypatch.setattr("src.main.ViTFeatureExtractor", _ColorViTExtractor)

    live_dir = tmp_path / "run_live"
    saved_cache = tmp_path / "saved_live_cache.npz"
    cli_main(
        [
            "track-sam31",
            str(images_dir),
            "--output",
            str(live_dir),
            "--config",
            "configs/sam31_vit_kalman.yaml",
            "--device",
            "cpu",
            "--input-fps",
            "10.0",
            "--save-masks",
            "--save-sam-cache",
            str(saved_cache),
        ]
    )
    assert saved_cache.is_file()
    loaded_obs, _ = Sam31ObservationCache.load(saved_cache)
    assert len(loaded_obs) == 8
    live_meta = json.loads((live_dir / "run.json").read_text(encoding="utf-8"))
    assert live_meta["observation_source"] == "sam31_live"
    assert live_meta["frames_processed"] == 8


def test_ablate_sam31_and_occlusion_metrics_proxy_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    images_dir, txt_path, obs_by_frame, _ = _build_occlusion_clip(tmp_path)
    cache_path = Sam31ObservationCache.save(tmp_path / "ablate_cache.npz", obs_by_frame)

    monkeypatch.setattr("src.main.Sam31VideoBackend", lambda *a, **k: (_ for _ in ()).throw(AssertionError("No backend")))
    monkeypatch.setattr("src.main.ViTFeatureExtractor", _ColorViTExtractor)

    ablate_dir = tmp_path / "ablate_out"
    cli_main(
        [
            "ablate-sam31",
            str(images_dir),
            "--output",
            str(ablate_dir),
            "--config",
            "configs/sam31_vit_kalman.yaml",
            "--device",
            "cpu",
            "--from-sam-cache",
            str(cache_path),
            "--modes",
            "A",
            "B",
            "C",
            "D",
            "E",
            "--input-fps",
            "10.0",
            "--ground-truth",
            str(txt_path),
            "--seq",
            "0005",
            "--source",
            "rle",
            "--iou-threshold",
            "0.5",
        ]
    )

    assert (ablate_dir / "ablation_summary.json").is_file()
    assert (ablate_dir / "ablation_summary.csv").is_file()
    summary = json.loads((ablate_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    assert summary["modes"] == ["A", "B", "C", "D", "E"]
    by_mode = {row["ablation_mode"]: row for row in summary["results"]}
    assert set(by_mode.keys()) == {"A", "B", "C", "D", "E"}

    # Mode A uses native SAM IDs (which switched 11->99 after occlusion -> reappearance_idsw >= 1),
    # while Mode E recovers the original research ID via ViT + Kalman!
    occ_a = by_mode["A"]["evaluation"]["occlusion_metrics"]
    occ_e = by_mode["E"]["evaluation"]["occlusion_metrics"]
    assert occ_e["occlusion_protocol"] == "proxy"
    assert occ_e["confirmed_complete_occlusion_events"] == 1
    assert occ_e["recovered_identity_events"] == 1
    assert occ_e["identity_recovery_rate"] == pytest.approx(1.0)
    assert occ_e["reappearance_idsw"] == 0
    assert occ_e["false_visible_detections_during_complete_occlusion"] == 0
    assert occ_e["duration_bins"]["1-3"]["events"] == 1
    assert occ_e["partial_occlusion_frames"] >= 2
    assert occ_e["partial_occlusion_recall"] == pytest.approx(1.0)
    assert occ_e["prediction_only_rows"] >= 1

    assert occ_a["reappearance_idsw"] == 1
    assert occ_a["recovered_identity_events"] == 0
    assert any(fc["type"] == "reappearance_idsw" for fc in occ_a["failure_cases"])

    # Verify _load_prediction_rows skips is_prediction_only rows across formats,
    # and verify prediction_only rows do NOT inflate TP/FP in HOTA/IDF1/Recall.
    mode_e_dir = ablate_dir / "mode_E"
    loaded_visible = _load_prediction_rows(mode_e_dir)
    assert all(not r["is_prediction_only"] for rows in loaded_visible.values() for r in rows)
    loaded_all = _load_prediction_rows(mode_e_dir, include_prediction_only=True)
    assert any(r["is_prediction_only"] for rows in loaded_all.values() for r in rows)

    # Explicit --occlusion-manifest CLI test
    manifest_csv = tmp_path / "occ_manifest.csv"
    manifest_csv.write_text(
        "frame_index,gt_id,occlusion_state\n"
        "3,2001,partial\n"
        "3,2002,partial\n"
        "4,2001,complete\n"
        "5,2001,complete\n",
        encoding="utf-8",
    )
    evaluate_main(
        [
            str(mode_e_dir),
            str(txt_path),
            "--multi",
            "--seq",
            "0005",
            "--source",
            "rle",
            "--occlusion-manifest",
            str(manifest_csv),
        ]
    )
    capsys.readouterr()
    manifest_eval = json.loads((mode_e_dir / "evaluation.json").read_text(encoding="utf-8"))
    occ_m = manifest_eval["occlusion_metrics"]
    assert occ_m["occlusion_protocol"] == "explicit_manifest"
    assert occ_m["confirmed_complete_occlusion_events"] == 1
    assert occ_m["recovered_identity_events"] == 1
    assert occ_m["false_visible_detections_during_complete_occlusion"] == 0

    # Verify a false visible detection during complete occlusion IS flagged & penalized
    bad_run = tmp_path / "bad_visible_occ"
    bad_run.mkdir()
    (bad_run / "tracking.csv").write_text(
        ",".join(SAM31_CSV_COLUMNS)
        + "\n"
        + "0,0.0,1,0.9,0.9,,TRACKED,20,25,50,95,2100,0.1,10.0,1.0,1.0,1.0,11,sam31_visible,False,none,0.1\n"
        + "4,0.4,1,0.8,0.8,,TRACKED,90,25,120,95,2100,0.1,10.0,0.5,0.5,0.5,11,sam31_visible,False,none,0.2\n"
        + "6,0.6,1,0.9,0.9,,REENTERED,140,25,170,95,2100,0.1,10.0,1.0,1.0,1.0,11,sam31_visible,False,none,0.1\n",
        encoding="utf-8",
    )
    gt_dummy = [
        MOTSFrameGT(
            t,
            t + 1,
            None,
            {},
            {gid: box for gid, box in gm.items()},
            np.zeros((120, 200), dtype=bool),
        )
        for t, gm in enumerate(
            [
                {2001: (20, 25, 50, 95)},
                {2001: (40, 25, 70, 95)},
                {2001: (60, 25, 90, 95)},
                {2001: (80, 25, 110, 95)},
                {},
                {},
                {2001: (140, 25, 170, 95)},
                {2001: (160, 25, 190, 95)},
            ]
        )
    ]
    bad_rep = evaluate_multi(bad_run, gt_dummy, occlusion_manifest=manifest_csv)
    assert bad_rep["occlusion_metrics"]["false_visible_detections_during_complete_occlusion"] == 1
    assert any(
        fc["type"] == "false_visible_during_complete_occlusion"
        for fc in bad_rep["occlusion_metrics"]["failure_cases"]
    )


@pytest.mark.gpu_smoke
def test_real_sam31_gpu_smoke_opt_in() -> None:
    report = preflight_sam31()
    if not report.ready_for_gpu_inference:
        pytest.skip(
            f"Real SAM 3.1 GPU smoke skipped on this host: {report.missing_prerequisites}"
        )
    assert report.sam31_supported is True
