
"""Inspect videos and run reproducible single-target baseline experiments."""

import argparse
from contextlib import closing
import copy
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import yaml

from .detector import PersonDetector
from .features import Features
from .geometry import crop, mask_box
from .kalman_filter import KalmanConfig
from .multi_sam import FrameSource, MultiPersonSAMRunner
from .sam31_backend import (
    SETUP_REMEDIATION_MSG,
    Sam31Config,
    Sam31FrameSource,
    Sam31Observation,
    Sam31ObservationCache,
    Sam31UnavailableError,
    Sam31VideoBackend,
    preflight_sam31,
)
from .sam31_tracker import Sam31Tracker, Sam31TrackerConfig
from .segment import Segmenter
from .selection import save_selection, select
from .tracking_output import (
    FrameOutput,
    MultiFrameOutput,
    PreviewWindow,
    clean_run_directory,
    plot_multi_tracking,
    plot_tracking,
)
from .tracker import Candidate, Tracker
from .video import open_video
from .vit_features import ViTFeatureConfig, ViTFeatureExtractor


def prompt(value: str) -> tuple[int, int, int]:
    try:
        x, y, label = map(int, value.split(","))
        if label in (0, 1):
            return x, y, label
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected X,Y,LABEL with label 1 or 0")


def observations(frames, reference, box, config, device, segmenter, features):
    """Analyze every frame after initialization, using one image embedding per frame."""
    detector = PersonDetector(config["yolo_weights"], device,
                              config["yolo_confidence"], config["yolo_image_size"])
    tracker = Tracker(
        reference, box, config["acceptance_threshold"], config["ambiguity_margin"],
        config["lost_after"], config["max_jump"], config["continuity_frames"]
    )
    for index, frame in enumerate(frames, 1):
        start = perf_counter()
        detections = list(detector(frame))
        if segmenter is not None and detections:
            segmenter.set_frame(frame)
        candidates = []
        for detection_box, confidence in detections:
            mask = segmenter.box(detection_box) if segmenter is not None else None
            region_box = mask_box(mask) if mask is not None else detection_box
            if region_box is None:
                continue
            vector = features(crop(frame, region_box, mask))
            if vector is not None:
                candidates.append(Candidate(region_box, vector, confidence, mask))
        observation = tracker.update(candidates)
        target = observation.candidate
        yield index, frame, dict(
            state=observation.state, best=observation.best, second=observation.second,
            box=target.box if target else None, mask=target.mask if target else None,
            confidence=target.confidence if target else None, elapsed=perf_counter() - start
        )


def run(args, info, frames) -> None:
    import torch

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = args.device or config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    if not (-1 <= config["acceptance_threshold"] <= 1
            and 0 <= config["ambiguity_margin"] <= 2
            and config["lost_after"] >= 1 and config["continuity_frames"] >= 0
            and 0 <= config["max_center_jump_fraction"] <= 1):
        raise ValueError("Invalid tracking thresholds in configuration")
    config["max_jump"] = config["max_center_jump_fraction"] * math.hypot(info.width, info.height)
    torch.manual_seed(0)
    np.random.seed(0)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
    first = next(frames)
    if args.init_mask is None or args.baseline == "B":
        segmenter = Segmenter(config["sam_config"], Path(config["sam_checkpoint"]), device)
    else:
        segmenter = None
    if args.init_mask is None:
        mask = select(first, segmenter, args.point)
    else:
        from .evaluate import read_mask

        mask = read_mask(args.init_mask)
        if mask.shape != first.shape[:2] or not mask.any():
            raise ValueError("Initial mask must match the frame resolution and contain foreground")
    box = mask_box(mask)
    output = args.output
    if args.baseline == "C":
        from .native import propagate

        del segmenter
        config["scratch_directory"] = str(output.resolve())
        rows = propagate(first, frames, mask, config, device)
    else:
        features = Features(device)
        reference = features(crop(first, box, mask if args.baseline == "B" else None))
        if reference is None:
            raise ValueError("Initial crop produced no valid appearance feature")
        rows = observations(frames, reference, box, config, device,
                            segmenter if args.baseline == "B" else None, features)

    output.mkdir(parents=True, exist_ok=False)
    save_selection(output, first, mask)
    if args.baseline != "C":
        np.save(output / "reference.npy", reference)
    (output / "run.json").write_text(json.dumps({
        "video": str(args.video), "baseline": args.baseline, "device": device,
        "video_info": asdict(info), "duration": info.duration, "config": config,
        "cli_points": args.point, "initial_mask": str(args.init_mask) if args.init_mask else None
    }, indent=2), encoding="utf-8")
    with closing(rows), FrameOutput(output, info, args.save_masks) as writer:
        writer.write(0, first, state="TRACKED", box=box, mask=mask)
        for index, frame, row in rows:
            writer.write(index, frame, **row)
    plot_tracking(output)


def _resolve_device(requested: str | None, config: dict) -> str:
    import torch

    device = requested or config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    return device


def run_multi(args) -> None:
    import torch

    loaded_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if loaded_cfg is None:
        config: dict = {}
    elif isinstance(loaded_cfg, dict):
        config = loaded_cfg
    else:
        raise ValueError(f"Expected YAML mapping in config {args.config}")

    if not math.isfinite(args.input_fps) or args.input_fps <= 0:
        raise ValueError(f"--input-fps must be finite and > 0, got {args.input_fps}")

    device = _resolve_device(args.device, config)
    torch.manual_seed(0)
    np.random.seed(0)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    clean_run_directory(output)
    processed_frames = 0
    input_fps_source = "cli_input_fps" if args.input_path.is_dir() else "video_metadata"

    with FrameSource(
        args.input_path,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        default_fps=args.input_fps,
    ) as source:
        info = source.info
        runner = MultiPersonSAMRunner(
            config,
            device,
            video_info=info,
            sam_checkpoint=args.sam_checkpoint,
            seekable_paths=source.frame_paths,
        )
        preview = (
            PreviewWindow(
                "Multi-Person Tracking Preview (Q/Esc to close)",
                info.width,
                info.height,
            )
            if args.preview
            else None
        )
        try:
            with MultiFrameOutput(output, info, args.save_masks) as writer:
                for frame_idx, timestamp, bgr_frame in source:
                    start = perf_counter()
                    directive = runner.process_frame(frame_idx, bgr_frame)
                    elapsed = perf_counter() - start
                    annotated = writer.write(
                        frame_idx,
                        bgr_frame,
                        directive.emitted_tracks,
                        timestamp=timestamp,
                        processing_time=elapsed,
                        total_ids=runner.tracker.total_assigned_ids,
                    )
                    if preview is not None and preview.active:
                        preview.show(annotated)
                    processed_frames += 1
        finally:
            if preview is not None:
                preview.close()

        (output / "run.json").write_text(
            json.dumps(
                {
                    "input_path": str(args.input_path),
                    "mode": "track-multi",
                    "device": device,
                    "start_frame": args.start_frame,
                    "max_frames": args.max_frames,
                    "input_fps_source": input_fps_source,
                    "preview": bool(args.preview),
                    "sam_checkpoint": (
                        str(args.sam_checkpoint)
                        if args.sam_checkpoint is not None
                        else config.get("sam_checkpoint")
                    ),
                    "video_info": {**asdict(info), "duration": info.duration},
                    "frames_processed": processed_frames,
                    "total_assigned_ids": runner.tracker.total_assigned_ids,
                    "config": config,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    plot_multi_tracking(output)


def _load_yaml_dict(config_path: Path) -> dict[str, Any]:
    loaded_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if loaded_cfg is None:
        return {}
    if isinstance(loaded_cfg, dict):
        return copy.deepcopy(loaded_cfg)
    raise ValueError(f"Expected YAML mapping in config {config_path}")


def _apply_sam31_overrides(
    config: dict[str, Any],
    *,
    sam_checkpoint: Path | None = None,
    ablation_mode: str | None = None,
) -> dict[str, Any]:
    effective = copy.deepcopy(config)
    if sam_checkpoint is not None:
        sam31_sec = effective.get("sam31")
        if not isinstance(sam31_sec, dict):
            sam31_sec = {}
            effective["sam31"] = sam31_sec
        sam31_sec["checkpoint_path"] = str(sam_checkpoint)
    if ablation_mode is not None:
        tracker_sec = effective.get("tracker")
        if not isinstance(tracker_sec, dict):
            tracker_sec = {}
            effective["tracker"] = tracker_sec
        tracker_sec["ablation_mode"] = ablation_mode
        ablation_sec = effective.get("ablation")
        if not isinstance(ablation_sec, dict):
            ablation_sec = {}
            effective["ablation"] = ablation_sec
        ablation_sec["default_mode"] = ablation_mode
    return effective


def _checkpoint_sha256_if_exists(checkpoint_path: str | Path | None) -> str | None:
    if checkpoint_path is None:
        return None
    path = Path(checkpoint_path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_sam31_device(
    requested: str | None,
    config: dict[str, Any],
    *,
    using_cache: bool,
) -> str:
    import torch

    device = requested or str(config.get("device", "auto"))
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        if using_cache:
            raise ValueError("CUDA requested but unavailable in this PyTorch installation")
        # Let Sam31VideoBackend / preflight raise Sam31UnavailableError cleanly.
        return device
    return device


def _run_sam31_on_source(
    *,
    source: Sam31FrameSource,
    input_path: Path,
    output: Path,
    effective_cfg: dict[str, Any],
    device: str,
    start_frame: int,
    max_frames: int | None,
    save_masks: bool,
    preview_enabled: bool,
    obs_by_frame: dict[int, list[Sam31Observation]] | None,
    cache_metadata: dict[str, Any] | None,
    from_cache_path: Path | None,
    save_cache_path: Path | None,
    vit_extractor: ViTFeatureExtractor | None,
) -> tuple[dict[str, Any], dict[int, list[Sam31Observation]] | None]:
    import torch

    sam31_cfg = Sam31Config.from_dict(effective_cfg)
    vit_cfg = ViTFeatureConfig.from_dict(effective_cfg.get("vit"))
    kalman_cfg = KalmanConfig.from_dict(effective_cfg.get("kalman"))
    tracker_cfg = Sam31TrackerConfig.from_dict(effective_cfg)

    output.mkdir(parents=True, exist_ok=True)
    clean_run_directory(output)

    info = source.info
    input_fps_source = "cli_input_fps" if input_path.is_dir() else "video_metadata"

    local_vit = vit_extractor
    if tracker_cfg.use_vit and local_vit is None:
        local_vit = ViTFeatureExtractor(device=device, config=vit_cfg)
    elif not tracker_cfg.use_vit:
        local_vit = None

    tracker = Sam31Tracker(
        tracker_cfg,
        kalman_config=kalman_cfg,
        vit_extractor=local_vit,
        vit_config=vit_cfg,
    )

    cuda_active = device.startswith("cuda") and bool(torch.cuda.is_available())
    if cuda_active:
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    t_total0 = perf_counter()
    sam_stage_s = 0.0
    tracking_stage_s = 0.0
    write_stage_s = 0.0
    processed_frames = 0
    collected_obs: dict[int, list[Sam31Observation]] | None = None

    if obs_by_frame is not None:
        observation_source_mode = "sam31_cache"
        checkpoint_sha256 = (
            cache_metadata.get("checkpoint_sha256")
            if cache_metadata is not None
            else None
        )
        session_iter = None
    else:
        observation_source_mode = "sam31_live"
        checkpoint_sha256 = _checkpoint_sha256_if_exists(sam31_cfg.checkpoint_path)
        t_backend0 = perf_counter()
        backend = Sam31VideoBackend(effective_cfg, device=device)
        session_iter = iter(
            backend.run_video_session(
                input_path,
                fps=info.fps,
                start_frame=start_frame,
                max_frames=max_frames,
                frame_shape=source.frame_shape,
            )
        )
        sam_stage_s += perf_counter() - t_backend0
        if save_cache_path is not None:
            collected_obs = {}

    preview = (
        PreviewWindow(
            f"SAM 3.1 Tracking Preview (Mode {tracker_cfg.ablation_mode}, Q/Esc to close)",
            info.width,
            info.height,
        )
        if preview_enabled
        else None
    )

    next_sam: tuple[int, float, list[Sam31Observation]] | None = None
    if session_iter is not None:
        t_pull0 = perf_counter()
        next_sam = next(session_iter, None)
        sam_stage_s += perf_counter() - t_pull0

    try:
        with MultiFrameOutput(
            output,
            info,
            save_masks=save_masks,
            schema_mode="sam31",
        ) as writer:
            for frame_idx, timestamp, bgr_frame in source:
                if obs_by_frame is not None:
                    obs_list = obs_by_frame.get(frame_idx, [])
                else:
                    assert session_iter is not None
                    while next_sam is not None and next_sam[0] < frame_idx:
                        t_pull = perf_counter()
                        next_sam = next(session_iter, None)
                        sam_stage_s += perf_counter() - t_pull
                    if next_sam is not None and next_sam[0] == frame_idx:
                        obs_list = next_sam[2]
                        t_pull = perf_counter()
                        next_sam = next(session_iter, None)
                        sam_stage_s += perf_counter() - t_pull
                    else:
                        obs_list = []
                    if collected_obs is not None:
                        collected_obs[frame_idx] = obs_list

                t_step0 = perf_counter()
                emitted = tracker.step(
                    frame_idx,
                    obs_list,
                    bgr_frame=bgr_frame,
                    frame_shape=source.frame_shape,
                )
                step_dt = perf_counter() - t_step0
                tracking_stage_s += step_dt

                t_write0 = perf_counter()
                annotated = writer.write(
                    frame_idx,
                    bgr_frame,
                    emitted,
                    timestamp=timestamp,
                    processing_time=step_dt,
                    total_ids=tracker.total_assigned_ids,
                )
                write_stage_s += perf_counter() - t_write0

                if preview is not None and preview.active:
                    preview.show(annotated)
                processed_frames += 1
    finally:
        if preview is not None:
            preview.close()

    if collected_obs is not None and save_cache_path is not None:
        Sam31ObservationCache.save(
            save_cache_path,
            collected_obs,
            metadata={
                "input_path": str(input_path),
                "start_frame": int(start_frame),
                "max_frames": max_frames,
                "fps": float(info.fps),
                "frame_shape": list(source.frame_shape),
                "text_prompt": sam31_cfg.text_prompt,
                "checkpoint_path": sam31_cfg.checkpoint_path,
                "checkpoint_sha256": checkpoint_sha256,
            },
        )

    peak_gpu_memory_mb: float | None = None
    if cuda_active:
        try:
            peak_gpu_memory_mb = round(
                float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0),
                3,
            )
        except Exception:
            peak_gpu_memory_mb = None

    total_s = perf_counter() - t_total0
    run_meta: dict[str, Any] = {
        "mode": "track-sam31",
        "backend": "sam3.1",
        "inference_mode": "offline_forward_causal_clip",
        "text_prompt": sam31_cfg.text_prompt,
        "ablation_mode": tracker_cfg.ablation_mode,
        "device": device,
        "observation_source": observation_source_mode,
        "sam_cache_path": (
            str(from_cache_path)
            if from_cache_path is not None
            else (str(save_cache_path) if save_cache_path is not None else None)
        ),
        "checkpoint_path": sam31_cfg.checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "input_path": str(input_path),
        "start_frame": int(start_frame),
        "max_frames": max_frames,
        "input_fps_source": input_fps_source,
        "preview": bool(preview_enabled),
        "video_info": {**asdict(info), "duration": info.duration},
        "frames_processed": int(processed_frames),
        "total_assigned_ids": int(tracker.total_assigned_ids),
        "stage_timings_s": {
            "sam_or_cache_s": round(sam_stage_s, 6),
            "tracking_s": round(tracking_stage_s, 6),
            "output_write_s": round(write_stage_s, 6),
            "total_s": round(total_s, 6),
        },
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "effective_config": {
            "sam31": asdict(sam31_cfg),
            "vit": asdict(vit_cfg),
            "kalman": asdict(kalman_cfg),
            "tracker": asdict(tracker_cfg),
        },
        "config": effective_cfg,
    }
    (output / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    plot_multi_tracking(output)
    return run_meta, collected_obs


def run_preflight_sam31(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    config = _load_yaml_dict(args.config) if args.config is not None else {}
    report = preflight_sam31(
        config,
        device=args.device,
        compute_checksum=bool(args.checksum),
    )
    print(json.dumps(report.to_dict(), indent=2))
    if not report.ready_for_gpu_inference:
        missing = "; ".join(report.missing_prerequisites)
        parser.exit(
            2,
            f"SAM 3.1 preflight failed: {missing}. {SETUP_REMEDIATION_MSG}\n",
        )


def run_track_sam31(args: argparse.Namespace) -> None:
    import torch

    if not math.isfinite(args.input_fps) or args.input_fps <= 0:
        raise ValueError(f"--input-fps must be finite and > 0, got {args.input_fps}")

    raw_cfg = _load_yaml_dict(args.config)
    effective_cfg = _apply_sam31_overrides(
        raw_cfg,
        sam_checkpoint=args.sam_checkpoint,
        ablation_mode=args.ablation,
    )
    using_cache = args.from_sam_cache is not None
    device = _resolve_sam31_device(args.device, effective_cfg, using_cache=using_cache)

    torch.manual_seed(0)
    np.random.seed(0)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False

    obs_by_frame: dict[int, list[Sam31Observation]] | None = None
    cache_meta: dict[str, Any] | None = None
    if args.from_sam_cache is not None:
        obs_by_frame, cache_meta = Sam31ObservationCache.load(args.from_sam_cache)

    with Sam31FrameSource(
        args.input_path,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        default_fps=args.input_fps,
    ) as source:
        _run_sam31_on_source(
            source=source,
            input_path=args.input_path,
            output=args.output,
            effective_cfg=effective_cfg,
            device=device,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            save_masks=bool(args.save_masks),
            preview_enabled=bool(args.preview),
            obs_by_frame=obs_by_frame,
            cache_metadata=cache_meta,
            from_cache_path=args.from_sam_cache,
            save_cache_path=args.save_sam_cache,
            vit_extractor=None,
        )


def run_ablate_sam31(args: argparse.Namespace) -> None:
    import torch

    if not math.isfinite(args.input_fps) or args.input_fps <= 0:
        raise ValueError(f"--input-fps must be finite and > 0, got {args.input_fps}")

    raw_cfg = _load_yaml_dict(args.config)
    base_cfg = _apply_sam31_overrides(raw_cfg, sam_checkpoint=args.sam_checkpoint)

    modes = (
        [str(m).strip().upper() for m in args.modes]
        if args.modes
        else [
            str(m).strip().upper()
            for m in base_cfg.get("ablation", {}).get("modes", ["A", "B", "C", "D", "E"])
        ]
    )
    eval_sec = base_cfg.get("evaluation") or {}
    iou_thresh = (
        float(args.iou_threshold)
        if args.iou_threshold is not None
        else float(eval_sec.get("iou_threshold", 0.50))
    )
    if not (0.0 < iou_thresh <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_thresh}")
    occ_overlap_thresh = float(eval_sec.get("occlusion_overlap_thresh", 0.20))

    using_cache = args.from_sam_cache is not None
    device = _resolve_sam31_device(args.device, base_cfg, using_cache=using_cache)

    torch.manual_seed(0)
    np.random.seed(0)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False

    args.output.mkdir(parents=True, exist_ok=True)
    sam31_cfg = Sam31Config.from_dict(base_cfg)
    vit_cfg = ViTFeatureConfig.from_dict(base_cfg.get("vit"))

    dataset = None
    if args.ground_truth is not None:
        from .metrics_multi import evaluate_multi
        from .mots_dataset import load_mots_ground_truth

        dataset = load_mots_ground_truth(
            args.ground_truth,
            seq=args.seq,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            source=args.source,
        )

    save_masks = bool(args.save_masks or dataset is not None)

    with Sam31FrameSource(
        args.input_path,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        default_fps=args.input_fps,
    ) as source:
        if args.from_sam_cache is not None:
            obs_by_frame, cache_meta = Sam31ObservationCache.load(args.from_sam_cache)
            obs_source_mode = "sam31_cache"
        else:
            obs_source_mode = "sam31_live"
            checkpoint_sha256 = _checkpoint_sha256_if_exists(sam31_cfg.checkpoint_path)
            backend = Sam31VideoBackend(base_cfg, device=device)
            obs_by_frame = {
                int(f_idx): obs_list
                for f_idx, _, obs_list in backend.run_video_session(
                    args.input_path,
                    fps=source.fps,
                    start_frame=args.start_frame,
                    max_frames=args.max_frames,
                    frame_shape=source.frame_shape,
                )
            }
            cache_meta = {
                "input_path": str(args.input_path),
                "start_frame": int(args.start_frame),
                "max_frames": args.max_frames,
                "fps": float(source.fps),
                "frame_shape": list(source.frame_shape),
                "text_prompt": sam31_cfg.text_prompt,
                "checkpoint_path": sam31_cfg.checkpoint_path,
                "checkpoint_sha256": checkpoint_sha256,
            }
            if args.save_sam_cache is not None:
                Sam31ObservationCache.save(args.save_sam_cache, obs_by_frame, metadata=cache_meta)

        needs_vit = any(Sam31TrackerConfig(ablation_mode=m).use_vit for m in modes)
        shared_vit = ViTFeatureExtractor(device=device, config=vit_cfg) if needs_vit else None

        summary_rows: list[dict[str, Any]] = []
        for mode in modes:
            mode_dir = args.output / f"mode_{mode}"
            mode_cfg = _apply_sam31_overrides(base_cfg, ablation_mode=mode)
            run_meta, _ = _run_sam31_on_source(
                source=source,
                input_path=args.input_path,
                output=mode_dir,
                effective_cfg=mode_cfg,
                device=device,
                start_frame=args.start_frame,
                max_frames=args.max_frames,
                save_masks=save_masks,
                preview_enabled=False,
                obs_by_frame=obs_by_frame,
                cache_metadata=cache_meta,
                from_cache_path=args.from_sam_cache or args.save_sam_cache,
                save_cache_path=None,
                vit_extractor=shared_vit,
            )

            eval_report: dict[str, Any] | None = None
            if dataset is not None:
                eval_report, eval_df = evaluate_multi(
                    mode_dir,
                    dataset,
                    iou_threshold=iou_thresh,
                    return_frames=True,
                    occlusion_manifest=args.occlusion_manifest,
                    occlusion_overlap_thresh=occ_overlap_thresh,
                )
                eval_df.to_csv(mode_dir / "evaluation.csv", index=False)
                (mode_dir / "evaluation.json").write_text(
                    json.dumps(eval_report, indent=2), encoding="utf-8"
                )

            occ = (eval_report or {}).get("occlusion_metrics") or {}
            summary_rows.append(
                {
                    "ablation_mode": mode,
                    "frames_processed": run_meta["frames_processed"],
                    "total_assigned_ids": run_meta["total_assigned_ids"],
                    "matching_mode": (eval_report or {}).get("matching_mode"),
                    "hota": (eval_report or {}).get("hota"),
                    "deta": (eval_report or {}).get("deta"),
                    "assa": (eval_report or {}).get("assa"),
                    "idf1": (eval_report or {}).get("idf1"),
                    "idsw": (eval_report or {}).get("idsw"),
                    "mean_mask_iou": (eval_report or {}).get("mean_mask_iou"),
                    "mean_box_iou": (eval_report or {}).get("mean_box_iou"),
                    "detection_precision": (eval_report or {}).get("detection_precision"),
                    "detection_recall": (eval_report or {}).get("detection_recall"),
                    "detection_f1": (eval_report or {}).get("detection_f1"),
                    "mean_new_person_delay_frames": (eval_report or {}).get(
                        "mean_new_person_delay_frames"
                    ),
                    "processing_fps": (eval_report or {}).get("processing_fps"),
                    "confirmed_complete_occlusion_events": occ.get(
                        "confirmed_complete_occlusion_events"
                    ),
                    "recovered_identity_events": occ.get("recovered_identity_events"),
                    "identity_recovery_rate": occ.get("identity_recovery_rate"),
                    "mean_time_to_recovery_frames": occ.get(
                        "mean_time_to_recovery_frames"
                    ),
                    "reappearance_idsw": occ.get("reappearance_idsw"),
                    "false_visible_detections_during_complete_occlusion": occ.get(
                        "false_visible_detections_during_complete_occlusion"
                    ),
                    "partial_occlusion_idf1": occ.get("partial_occlusion_idf1"),
                    "partial_occlusion_recall": occ.get("partial_occlusion_recall"),
                    "partial_occlusion_idsw": occ.get("partial_occlusion_idsw"),
                    "run_dir": str(mode_dir),
                    "evaluation": eval_report,
                }
            )

    summary_payload = {
        "input_path": str(args.input_path),
        "modes": modes,
        "observation_source": obs_source_mode,
        "iou_threshold": iou_thresh,
        "occlusion_overlap_thresh": occ_overlap_thresh,
        "results": summary_rows,
    }
    (args.output / "ablation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    csv_columns = [
        "ablation_mode",
        "frames_processed",
        "total_assigned_ids",
        "matching_mode",
        "hota",
        "deta",
        "assa",
        "idf1",
        "idsw",
        "mean_mask_iou",
        "mean_box_iou",
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "mean_new_person_delay_frames",
        "processing_fps",
        "confirmed_complete_occlusion_events",
        "recovered_identity_events",
        "identity_recovery_rate",
        "mean_time_to_recovery_frames",
        "reappearance_idsw",
        "false_visible_detections_during_complete_occlusion",
        "partial_occlusion_idf1",
        "partial_occlusion_recall",
        "partial_occlusion_idsw",
        "run_dir",
    ]
    with (args.output / "ablation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_columns)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k) for k in csv_columns})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Show input video metadata")
    inspect.add_argument("video", type=Path)
    inspect.add_argument("--verify", action="store_true", help="Decode the entire video")
    track = commands.add_parser("track", help="Run an experimental baseline")
    track.add_argument("video", type=Path)
    track.add_argument("--baseline", choices=("A", "B", "C"), default="B")
    track.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    track.add_argument("--output", type=Path, required=True, help="New run directory under results")
    track.add_argument("--device", choices=("cpu", "cuda", "auto"))
    initialization = track.add_mutually_exclusive_group()
    initialization.add_argument("--init-mask", type=Path, help="Reuse a confirmed first-frame mask")
    initialization.add_argument("--point", type=prompt, action="append", help="Repeat for headless X,Y,LABEL prompts")
    track.add_argument("--save-masks", action="store_true", help="Save accepted masks for mask IoU")
    track_multi = commands.add_parser("track-multi", help="Run continuous multi-person tracking")
    track_multi.add_argument("input_path", type=Path, help="Video file or JPEG frame directory")
    track_multi.add_argument("--output", type=Path, required=True, help="Output run directory")
    track_multi.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    track_multi.add_argument("--device", choices=("cpu", "cuda", "auto"))
    track_multi.add_argument("--sam-checkpoint", type=Path, default=None)
    track_multi.add_argument("--start-frame", type=int, default=0)
    track_multi.add_argument("--max-frames", type=int, default=None)
    track_multi.add_argument(
        "--input-fps",
        type=float,
        default=30.0,
        help="Frame rate for image-directory inputs (ignored for video files; e.g., 14 for MOTSChallenge 0005)",
    )
    track_multi.add_argument(
        "--preview",
        action="store_true",
        help="Open a resizable live-preview window during tracking (Q or Esc closes preview safely)",
    )
    track_multi.add_argument("--save-masks", action="store_true", help="Save 16-bit instance PNGs")

    preflight = commands.add_parser(
        "preflight-sam31",
        help="Verify SAM 3.1 Python/PyTorch/CUDA/sam3/checkpoint readiness",
    )
    preflight.add_argument("--config", type=Path, default=Path("configs/sam31_vit_kalman.yaml"))
    preflight.add_argument("--device", type=str, default="auto")
    preflight.add_argument("--checksum", action="store_true", help="Compute SHA-256 of checkpoint")

    track_sam31 = commands.add_parser(
        "track-sam31",
        help="Run SAM 3.1 + ViT-B/16 + Kalman multi-person tracking",
    )
    track_sam31.add_argument("input_path", type=Path, help="Video file or JPEG frame directory")
    track_sam31.add_argument("--output", type=Path, required=True, help="Output run directory")
    track_sam31.add_argument("--config", type=Path, default=Path("configs/sam31_vit_kalman.yaml"))
    track_sam31.add_argument("--device", type=str, default=None)
    track_sam31.add_argument("--sam-checkpoint", type=Path, default=None)
    track_sam31.add_argument("--ablation", choices=("A", "B", "C", "D", "E"), default=None)
    track_sam31.add_argument("--start-frame", type=int, default=0)
    track_sam31.add_argument("--max-frames", type=int, default=None)
    track_sam31.add_argument("--input-fps", type=float, default=30.0)
    track_sam31.add_argument("--preview", action="store_true")
    track_sam31.add_argument("--save-masks", action="store_true")
    track_sam31.add_argument("--save-sam-cache", type=Path, default=None)
    track_sam31.add_argument("--from-sam-cache", type=Path, default=None)

    ablate_sam31 = commands.add_parser(
        "ablate-sam31",
        help="Run SAM 3.1 + ViT-B/16 + Kalman ablation modes A-E",
    )
    ablate_sam31.add_argument("input_path", type=Path, help="Video file or JPEG frame directory")
    ablate_sam31.add_argument("--output", type=Path, required=True, help="Output ablation directory")
    ablate_sam31.add_argument("--config", type=Path, default=Path("configs/sam31_vit_kalman.yaml"))
    ablate_sam31.add_argument("--device", type=str, default=None)
    ablate_sam31.add_argument("--sam-checkpoint", type=Path, default=None)
    ablate_sam31.add_argument("--from-sam-cache", type=Path, default=None)
    ablate_sam31.add_argument("--save-sam-cache", type=Path, default=None)
    ablate_sam31.add_argument("--modes", nargs="+", choices=("A", "B", "C", "D", "E"), default=None)
    ablate_sam31.add_argument("--start-frame", type=int, default=0)
    ablate_sam31.add_argument("--max-frames", type=int, default=None)
    ablate_sam31.add_argument("--input-fps", type=float, default=30.0)
    ablate_sam31.add_argument("--save-masks", action="store_true")
    ablate_sam31.add_argument("--ground-truth", type=Path, default=None)
    ablate_sam31.add_argument("--seq", type=str, default=None)
    ablate_sam31.add_argument("--source", choices=("png", "rle"), default="png")
    ablate_sam31.add_argument("--iou-threshold", type=float, default=None)
    ablate_sam31.add_argument("--occlusion-manifest", type=Path, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "track-multi":
            run_multi(args)
        elif args.command == "preflight-sam31":
            run_preflight_sam31(args, parser)
        elif args.command == "track-sam31":
            run_track_sam31(args)
        elif args.command == "ablate-sam31":
            run_ablate_sam31(args)
        else:
            with open_video(args.video) as (info, frames):
                if args.command == "inspect":
                    report = {**asdict(info), "duration": info.duration}
                    if args.verify:
                        report["decoded_frames"] = sum(1 for _ in frames)
                    print(json.dumps(report, indent=2))
                else:
                    run(args, info, frames)
    except (ValueError, OSError, ImportError, RuntimeError, cv2.error, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
