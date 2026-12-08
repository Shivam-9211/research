
"""Inspect videos and run reproducible single-target baseline experiments."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from .detector import PersonDetector
from .features import Features
from .geometry import crop, mask_box
from .segment import Segmenter
from .selection import save_selection, select
from .tracking_output import FrameOutput, plot_tracking
from .tracker import Candidate, Tracker
from .video import open_video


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
    args = parser.parse_args(argv)
    try:
        with open_video(args.video) as (info, frames):
            if args.command == "inspect":
                report = {**asdict(info), "duration": info.duration}
                if args.verify:
                    report["decoded_frames"] = sum(1 for _ in frames)
                print(json.dumps(report, indent=2))
            else:
                run(args, info, frames)
    except (ValueError, OSError, ImportError, cv2.error, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

