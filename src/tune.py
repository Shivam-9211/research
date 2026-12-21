"""Pretrained baseline evaluation and association hyperparameter tuning on MOTSChallenge."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from .detector import PersonDetector
from .features import Features
from .geometry import crop, mask_box
from .metrics_multi import evaluate_multi
from .mots_dataset import TEST_SEQS, MOTSSequenceDataset
from .multi_sam import FrameSource, MultiPersonSAMRunner
from .multi_tracker import Detection, MultiPersonTracker
from .tracking_output import MultiFrameOutput, clean_run_directory, plot_multi_tracking

TOP_LEVEL_KEYS = {
    "device",
    "yolo_weights",
    "yolo_confidence",
    "yolo_image_size",
    "sam_config",
    "sam_checkpoint",
    "acceptance_threshold",
    "ambiguity_margin",
    "lost_after",
    "max_center_jump_fraction",
    "continuity_frames",
}

DEFAULT_TRAIN_CLIPS: tuple[tuple[str, int, int], ...] = (
    ("0005", 0, 30),
    ("0005", 100, 30),
    ("0002", 0, 20),
)


def parse_clip_spec(spec: str) -> list[tuple[str, int, int | None]]:
    """Parse comma-separated `seq:start:max_frames` specs."""
    clips: list[tuple[str, int, int | None]] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"Invalid clip spec {item!r}; expected SEQ:START:MAX_FRAMES"
            )
        seq = parts[0].strip()
        start = int(parts[1].strip())
        max_raw = parts[2].strip().lower()
        max_frames = None if max_raw in {"none", "all", ""} else int(max_raw)
        clips.append((seq, start, max_frames))
    if not clips:
        raise ValueError("At least one training clip is required")
    return clips


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration dictionary safely."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return loaded


def merge_config(
    base_config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Merge flat or nested parameter overrides into a full config dictionary."""
    cfg = copy.deepcopy(base_config)
    mp = dict(cfg.get("multi_person") or {})
    for key, value in overrides.items():
        if key == "multi_person" and isinstance(value, dict):
            mp.update(value)
        elif key in TOP_LEVEL_KEYS:
            cfg[key] = value
        else:
            mp[key] = value
    cfg["multi_person"] = mp
    return cfg


def config_diff(
    base_config: dict[str, Any], candidate_config: dict[str, Any]
) -> dict[str, Any]:
    """Return only parameters that differ from `base_config`."""
    diff: dict[str, Any] = {}
    for k, v in candidate_config.items():
        if k == "multi_person":
            base_mp = base_config.get("multi_person") or {}
            cand_mp = v or {}
            mp_diff = {
                mk: mv for mk, mv in cand_mp.items() if base_mp.get(mk) != mv
            }
            if mp_diff:
                diff["multi_person"] = mp_diff
        elif base_config.get(k) != v:
            diff[k] = v
    return diff


def score_tuple(report: dict[str, Any]) -> tuple[float, float, float]:
    """Ranking key: HOTA primary, tie-broken by IDF1 and mean_mask_iou."""
    hota = float(report.get("hota") or 0.0)
    idf1 = float(report.get("idf1") or 0.0)
    miou = float(report.get("mean_mask_iou") or 0.0)
    return (hota, idf1, miou)


def resolve_device(requested: str | None, config: dict[str, Any]) -> str:
    device = requested or str(config.get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    return device


class CachedClip:
    """Per-frame cached detections (boxes, SAM image masks, ResNet-18 features) and GT."""

    def __init__(
        self,
        seq: str,
        start_frame: int,
        max_frames: int | None,
        frame_shape: tuple[int, int],
        fps: float,
        frame_detections: list[list[Detection]],
        dataset: MOTSSequenceDataset,
    ) -> None:
        self.seq = seq
        self.start_frame = start_frame
        self.max_frames = max_frames
        self.frame_shape = frame_shape
        self.fps = fps
        self.frame_detections = frame_detections
        self.dataset = dataset


def build_cached_clip(
    mots_root: Path,
    seq: str,
    start_frame: int,
    max_frames: int | None,
    *,
    detector: PersonDetector,
    video_predictor: Any,
    image_predictor: Any,
    features: Features,
    device: str,
) -> CachedClip:
    """Extract and cache per-frame detections, SAM image masks, and embeddings once."""
    base_dir = mots_root / "train" if (mots_root / "train").is_dir() else mots_root
    images_dir = base_dir / "images" / seq
    dataset = MOTSSequenceDataset(
        mots_root, seq=seq, start_frame=start_frame, max_frames=max_frames, source="png"
    )
    frame_detections: list[list[Detection]] = []
    image_size = int(getattr(video_predictor, "image_size", 1024))
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]

    with FrameSource(images_dir, start_frame=start_frame, max_frames=max_frames) as src:
        info = src.info
        for _, _, bgr_frame in src:
            raw_dets = list(detector(bgr_frame))
            dets: list[Detection] = []
            if raw_dets:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
                    rgb = cv2.resize(
                        rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR
                    )
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .permute(2, 0, 1)
                    .to(dtype=torch.float32)
                    / 255.0
                )
                tensor = ((tensor - mean) / std).unsqueeze(0).to(device)
                with torch.inference_mode():
                    backbone_out = video_predictor.forward_image(tensor)
                    _, vision_feats, _, _ = video_predictor._prepare_backbone_features(
                        backbone_out
                    )
                    if getattr(video_predictor, "directly_add_no_mem_embed", False):
                        vision_feats[-1] = vision_feats[-1] + video_predictor.no_mem_embed
                    feat_sizes = getattr(
                        image_predictor,
                        "_bb_feat_sizes",
                        [(256, 256), (128, 128), (64, 64)],
                    )
                    feats = [
                        feat.permute(1, 2, 0).view(1, -1, *sz)
                        for feat, sz in zip(vision_feats[::-1], feat_sizes[::-1])
                    ][::-1]
                    image_predictor._features = {
                        "image_embed": feats[-1],
                        "high_res_feats": feats[:-1],
                    }
                    image_predictor._orig_hw = [(info.height, info.width)]
                    image_predictor._is_image_set = True
                    image_predictor._is_batch = False

                    for det_box, conf in raw_dets:
                        x1, y1, x2, y2 = det_box
                        prompt_box = np.array(
                            [x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)],
                            dtype=np.float32,
                        )
                        masks, _, _ = image_predictor.predict(
                            box=prompt_box, multimask_output=False
                        )
                        mask = np.asarray(masks[0], dtype=bool)
                        region_box = mask_box(mask)
                        if region_box is None:
                            continue
                        feat = features(crop(bgr_frame, region_box, mask))
                        dets.append(
                            Detection(
                                box=region_box,
                                confidence=float(conf),
                                mask=mask,
                                feature=feat,
                                mask_area=int(np.count_nonzero(mask)),
                            )
                        )
            frame_detections.append(dets)

    return CachedClip(
        seq=seq,
        start_frame=start_frame,
        max_frames=max_frames,
        frame_shape=(info.height, info.width),
        fps=info.fps,
        frame_detections=frame_detections,
        dataset=dataset,
    )


def evaluate_config_on_cached_clips(
    config: dict[str, Any],
    cached_clips: list[CachedClip],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Replay `MultiPersonTracker` over cached detections & evaluate via `evaluate_multi`."""
    min_conf = float(config.get("yolo_confidence", 0.25))
    clip_reports: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for clip_idx, clip in enumerate(cached_clips):
            tracker = MultiPersonTracker(config, frame_shape=clip.frame_shape)
            run_dir = tmp_root / f"clip_{clip_idx}_{clip.seq}_{clip.start_frame}"
            masks_dir = run_dir / "masks"
            masks_dir.mkdir(parents=True, exist_ok=True)
            json_frames: list[dict[str, Any]] = []
            h, w = clip.frame_shape

            for t, raw_dets in enumerate(clip.frame_detections):
                filtered = [d for d in raw_dets if d.confidence >= min_conf]
                proxy_sam_masks = (
                    {
                        tid: tr.mask
                        for tid, tr in tracker.active_tracks.items()
                        if tr.mask is not None
                    }
                    if t > 0
                    else None
                )
                directive = tracker.step(
                    t,
                    filtered,
                    sam_masks=proxy_sam_masks if proxy_sam_masks else None,
                    frame_shape=clip.frame_shape,
                )

                canvas = np.zeros((h, w), dtype=np.uint16)
                tracks_payload: list[dict[str, Any]] = []
                for obs in sorted(directive.emitted_tracks, key=lambda o: int(o.track_id)):
                    x1, y1, x2, y2 = (int(v) for v in obs.box)
                    tracks_payload.append(
                        {
                            "track_id": int(obs.track_id),
                            "tracking_state": obs.state.value,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "mask_area": int(obs.mask_area),
                        }
                    )
                    if obs.mask is not None and np.any(obs.mask):
                        canvas[obs.mask.astype(bool, copy=False)] = np.uint16(obs.track_id)

                ok, buf = cv2.imencode(".png", canvas)
                if not ok:
                    raise RuntimeError("Failed to encode cached replay mask PNG")
                (masks_dir / f"{t:06d}.png").write_bytes(buf.tobytes())
                json_frames.append(
                    {
                        "frame_index": t,
                        "timestamp": float(t / clip.fps),
                        "processing_time": 0.01,
                        "tracks": tracks_payload,
                    }
                )

            (run_dir / "tracking.json").write_text(
                json.dumps({"frames": json_frames}), encoding="utf-8"
            )
            rep = evaluate_multi(run_dir, clip.dataset, iou_threshold=iou_threshold)
            clip_reports.append(rep)

    mean_hota = float(np.mean([r["hota"] for r in clip_reports]))
    mean_idf1 = float(np.mean([r["idf1"] for r in clip_reports]))
    mask_ious = [r["mean_mask_iou"] for r in clip_reports if r["mean_mask_iou"] is not None]
    mean_miou = float(np.mean(mask_ious)) if mask_ious else 0.0
    mean_f1 = float(np.mean([r["detection_f1"] for r in clip_reports]))
    mean_prec = float(np.mean([r["detection_precision"] for r in clip_reports]))
    mean_rec = float(np.mean([r["detection_recall"] for r in clip_reports]))
    total_idsw = int(sum(r["idsw"] for r in clip_reports))

    return {
        "hota": mean_hota,
        "idf1": mean_idf1,
        "mean_mask_iou": mean_miou,
        "detection_f1": mean_f1,
        "detection_precision": mean_prec,
        "detection_recall": mean_rec,
        "idsw": total_idsw,
        "clip_reports": clip_reports,
    }


def coordinate_search_candidates(
    base_config: dict[str, Any],
    cached_clips: list[CachedClip],
    *,
    top_k: int = 3,
    iou_threshold: float = 0.5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Perform structured coordinate + refinement search on cached train clips."""
    search_space: list[tuple[str, list[dict[str, Any]]]] = [
        ("yolo_confidence", [{"yolo_confidence": v} for v in (0.15, 0.20, 0.25, 0.30, 0.35)]),
        (
            "confirmation",
            [
                {"confirm_frames": cf, "confirm_high_conf": ch}
                for cf in (1, 2, 3)
                for ch in (0.35, 0.45, 0.55)
            ],
        ),
        (
            "weights",
            [
                {"w_iou": wi, "w_app": wa, "w_motion": wm}
                for wi, wa, wm in (
                    (0.45, 0.35, 0.20),
                    (0.55, 0.25, 0.20),
                    (0.35, 0.45, 0.20),
                    (0.50, 0.35, 0.15),
                    (0.60, 0.25, 0.15),
                )
            ],
        ),
        (
            "min_association_score",
            [{"min_association_score": v} for v in (0.25, 0.30, 0.35, 0.42)],
        ),
        ("reid_threshold", [{"reid_threshold": v} for v in (0.70, 0.75, 0.78, 0.82)]),
        (
            "dup_mask_iou_thresh",
            [{"dup_mask_iou_thresh": v} for v in (0.30, 0.35, 0.45, 0.55)],
        ),
        ("sam_only_patience", [{"sam_only_patience": v} for v in (2, 3, 5)]),
    ]

    evaluated: dict[str, dict[str, Any]] = {}

    def eval_candidate(tag: str, cfg: dict[str, Any]) -> dict[str, Any]:
        key = json.dumps(cfg, sort_keys=True)
        if key in evaluated:
            return evaluated[key]
        summary = evaluate_config_on_cached_clips(
            cfg, cached_clips, iou_threshold=iou_threshold
        )
        entry = {
            "name": tag,
            "config": cfg,
            "diff": config_diff(base_config, cfg),
            "train_metrics": {k: v for k, v in summary.items() if k != "clip_reports"},
            "clip_reports": summary["clip_reports"],
        }
        evaluated[key] = entry
        return entry

    baseline_entry = eval_candidate("default", copy.deepcopy(base_config))
    current_best_cfg = copy.deepcopy(base_config)
    current_best_score = score_tuple(baseline_entry["train_metrics"])

    # Two coordinate-descent passes over parameter groups
    step_idx = 0
    for pass_num in range(2):
        improved_in_pass = False
        for group_name, options in search_space:
            best_group_cfg = current_best_cfg
            best_group_score = current_best_score
            for opt in options:
                cand_cfg = merge_config(current_best_cfg, opt)
                step_idx += 1
                entry = eval_candidate(f"p{pass_num}_{group_name}_{step_idx}", cand_cfg)
                sc = score_tuple(entry["train_metrics"])
                if sc > best_group_score:
                    best_group_score = sc
                    best_group_cfg = cand_cfg
                    improved_in_pass = True
            current_best_cfg = best_group_cfg
            current_best_score = best_group_score
        if not improved_in_pass:
            break

    all_entries = sorted(
        evaluated.values(),
        key=lambda e: score_tuple(e["train_metrics"]),
        reverse=True,
    )
    non_default = [e for e in all_entries if e["diff"]]
    top_candidates = non_default[:top_k]
    return baseline_entry, top_candidates


def run_full_validation_eval(
    config: dict[str, Any],
    mots_root: Path,
    *,
    seq: str,
    start_frame: int,
    max_frames: int | None,
    output_dir: Path,
    device: str,
    sam_checkpoint: Path | None = None,
    iou_threshold: float = 0.5,
    save_masks: bool = True,
) -> dict[str, Any]:
    """Run full end-to-end `MultiPersonSAMRunner` + `evaluate_multi` on a MOTS sequence."""
    base_dir = mots_root / "train" if (mots_root / "train").is_dir() else mots_root
    images_dir = base_dir / "images" / seq
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_run_directory(output_dir)
    torch.manual_seed(0)
    np.random.seed(0)

    t0 = perf_counter()
    processed_frames = 0
    with FrameSource(
        images_dir, start_frame=start_frame, max_frames=max_frames
    ) as source:
        info = source.info
        runner = MultiPersonSAMRunner(
            config,
            device,
            video_info=info,
            sam_checkpoint=sam_checkpoint,
            seekable_paths=source.frame_paths,
        )
        with MultiFrameOutput(output_dir, info, save_masks=save_masks) as writer:
            for frame_idx, timestamp, bgr_frame in source:
                f_start = perf_counter()
                directive = runner.process_frame(frame_idx, bgr_frame)
                f_elapsed = perf_counter() - f_start
                writer.write(
                    frame_idx,
                    bgr_frame,
                    directive.emitted_tracks,
                    timestamp=timestamp,
                    processing_time=f_elapsed,
                    total_ids=runner.tracker.total_assigned_ids,
                )
                processed_frames += 1

        (output_dir / "run.json").write_text(
            json.dumps(
                {
                    "input_path": str(images_dir),
                    "mode": "track-multi",
                    "device": device,
                    "start_frame": start_frame,
                    "max_frames": max_frames,
                    "sam_checkpoint": (
                        str(sam_checkpoint)
                        if sam_checkpoint is not None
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

    plot_multi_tracking(output_dir)
    dataset = MOTSSequenceDataset(
        mots_root,
        seq=seq,
        start_frame=start_frame,
        max_frames=max_frames,
        source="png",
    )
    report, rows = evaluate_multi(
        output_dir, dataset, iou_threshold=iou_threshold, return_frames=True
    )
    rows.to_csv(output_dir / "evaluation.csv", index=False)
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    wall_s = perf_counter() - t0
    return {
        "output_dir": str(output_dir),
        "wall_time_s": float(wall_s),
        "report": report,
    }


def select_best_config(val_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best candidate maximizing HOTA (tie-broken by IDF1 and mean_mask_iou)."""
    if not val_results:
        raise ValueError("val_results must not be empty")
    return max(val_results, key=lambda item: score_tuple(item["report"]))


def run_tuning(
    *,
    config_path: Path,
    mots_root: Path,
    train_clips: list[tuple[str, int, int | None]],
    val_seq: str,
    val_start_frame: int,
    val_max_frames: int | None,
    top_k: int,
    device_req: str | None,
    output_dir: Path,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Execute full two-phase tuning pipeline and save `best_config.yaml`."""
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    for seq, _, _ in train_clips:
        if seq in TEST_SEQS:
            raise ValueError(
                f"Refusing to tune on held-out test sequence {seq!r} (data leakage guard)"
            )
    if val_seq in TEST_SEQS:
        raise ValueError(
            f"Refusing to select hyperparameters on held-out test sequence {val_seq!r} (data leakage guard)"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = load_config(config_path)
    device = resolve_device(device_req, base_config)

    # Phase 1: Cache train clip detections/masks/embeddings at min candidate confidence
    min_conf = 0.15
    detector = PersonDetector(
        base_config["yolo_weights"],
        device,
        min_conf,
        base_config["yolo_image_size"],
    )
    features = Features(device)
    video_predictor = build_sam2_video_predictor(
        base_config["sam_config"],
        str(base_config["sam_checkpoint"]),
        device=device,
        mode="eval",
        apply_postprocessing=False,
    )
    image_predictor = SAM2ImagePredictor(video_predictor)

    t_cache_start = perf_counter()
    cached_clips: list[CachedClip] = []
    for seq, start, max_f in train_clips:
        print(f"[tune] Caching train clip {seq} [{start}:{max_f}]...", flush=True)
        cached_clips.append(
            build_cached_clip(
                mots_root,
                seq,
                start,
                max_f,
                detector=detector,
                video_predictor=video_predictor,
                image_predictor=image_predictor,
                features=features,
                device=device,
            )
        )
    cache_time_s = perf_counter() - t_cache_start

    # Free caching models before full validation runs
    del image_predictor, video_predictor, detector, features

    print("[tune] Running coordinate search on cached train clips...", flush=True)
    baseline_train, top_train = coordinate_search_candidates(
        base_config, cached_clips, top_k=top_k, iou_threshold=iou_threshold
    )

    # Phase 2: Full end-to-end validation on 0009 for default + top-k candidates
    val_candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("pretrained_default", base_config, baseline_train["train_metrics"])
    ]
    for rank, cand in enumerate(top_train, start=1):
        val_candidates.append(
            (f"candidate_{rank}_{cand['name']}", cand["config"], cand["train_metrics"])
        )

    val_results: list[dict[str, Any]] = []
    for idx, (cand_name, cand_cfg, train_m) in enumerate(val_candidates):
        print(
            f"[tune] Validating {cand_name} on {val_seq} [{val_start_frame}:{val_max_frames}]...",
            flush=True,
        )
        run_out = output_dir / f"val_{idx}_{cand_name}"
        res = run_full_validation_eval(
            cand_cfg,
            mots_root,
            seq=val_seq,
            start_frame=val_start_frame,
            max_frames=val_max_frames,
            output_dir=run_out,
            device=device,
            iou_threshold=iou_threshold,
        )
        val_results.append(
            {
                "name": cand_name,
                "config": cand_cfg,
                "diff": config_diff(base_config, cand_cfg),
                "train_metrics": train_m,
                "output_dir": res["output_dir"],
                "wall_time_s": res["wall_time_s"],
                "report": res["report"],
            }
        )
        rep = res["report"]
        print(
            f"[tune]   -> HOTA={rep['hota']:.4f} IDF1={rep['idf1']:.4f} "
            f"MaskIoU={rep['mean_mask_iou'] or 0.0:.4f} IDSW={rep['idsw']}",
            flush=True,
        )

    best = select_best_config(val_results)
    best_cfg_path = output_dir / "best_config.yaml"
    best_cfg_path.write_text(
        yaml.safe_dump(best["config"], sort_keys=False), encoding="utf-8"
    )

    summary = {
        "device": device,
        "base_config_path": str(config_path),
        "train_clips": [
            {"seq": s, "start_frame": st, "max_frames": mf}
            for s, st, mf in train_clips
        ],
        "cache_time_s": float(cache_time_s),
        "val_sequence": val_seq,
        "val_start_frame": int(val_start_frame),
        "val_max_frames": val_max_frames,
        "selection_criterion": ["hota", "idf1", "mean_mask_iou"],
        "baseline_train_summary": {
            "diff": baseline_train["diff"],
            "train_metrics": baseline_train["train_metrics"],
        },
        "top_train_candidates": [
            {
                "name": c["name"],
                "diff": c["diff"],
                "train_metrics": c["train_metrics"],
            }
            for c in top_train
        ],
        "val_evaluations": [
            {
                "name": v["name"],
                "diff": v["diff"],
                "train_metrics": v["train_metrics"],
                "output_dir": v["output_dir"],
                "wall_time_s": v["wall_time_s"],
                "report": v["report"],
            }
            for v in val_results
        ],
        "best_name": best["name"],
        "best_diff": best["diff"],
        "best_config_path": str(best_cfg_path),
        "best_val_report": best["report"],
    }
    (output_dir / "tuning_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mots-root", type=Path, default=Path("data/raw/MOTSChallenge"))
    parser.add_argument(
        "--train-clips",
        type=str,
        default="0005:0:30,0005:100:30,0002:0:20",
        help="Comma-separated SEQ:START:MAX_FRAMES training clips.",
    )
    parser.add_argument("--val-seq", type=str, default="0009")
    parser.add_argument("--val-start-frame", type=int, default=0)
    parser.add_argument("--val-max-frames", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument("--output", type=Path, default=Path("results/tuning"))
    args = parser.parse_args(argv)

    val_max = None if args.val_max_frames <= 0 else args.val_max_frames
    train_clips = parse_clip_spec(args.train_clips)
    run_tuning(
        config_path=args.config,
        mots_root=args.mots_root,
        train_clips=train_clips,
        val_seq=args.val_seq,
        val_start_frame=args.val_start_frame,
        val_max_frames=val_max,
        top_k=args.top_k,
        device_req=args.device,
        output_dir=args.output,
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()
