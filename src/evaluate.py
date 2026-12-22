
"""Evaluate single-object predictions against frame-indexed ground truth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .tracker import center

COORDINATES = ["x1", "y1", "x2", "y2"]


def box_iou(a, b) -> float:
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    overlap = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("Prediction and ground-truth masks must share a resolution")
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def read_mask(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Invalid mask image: {path}")
    return image > 0


def evaluate(run_dir: Path, truth_csv: Path, threshold: float) -> pd.DataFrame:
    predictions = pd.read_csv(run_dir / "tracking.csv").set_index("frame_index", verify_integrity=True)
    truth = pd.read_csv(truth_csv).set_index("frame_index", verify_integrity=True)
    if truth.empty:
        raise ValueError("Ground truth contains no annotated frames")
    if truth.index.difference(predictions.index).size:
        raise ValueError("Tracking CSV is missing annotated frames")
    if not truth["occlusion"].isin(["none", "partial", "complete"]).all():
        raise ValueError("Occlusion must be none, partial, or complete")
    rows = []
    for index, target in truth.iterrows():
        prediction = predictions.loc[index]
        observed = prediction["tracking_state"] == "TRACKED"
        gt = target[COORDINATES].to_numpy(dtype=float)
        pred = prediction[COORDINATES].to_numpy(dtype=float)
        if observed and (not np.isfinite(pred).all() or (pred[2:] <= pred[:2]).any()):
            raise ValueError(f"Tracked frame {index} requires a valid prediction box")
        visible = target["occlusion"] != "complete"
        if visible and (not np.isfinite(gt).all() or (gt[2:] <= gt[:2]).any()):
            raise ValueError(f"Visible ground truth at frame {index} requires a valid box")
        iou = (box_iou(gt, pred) if observed else 0.0) if visible else None
        error = float(np.linalg.norm(center(gt) - center(pred))) if visible and observed else None
        mask_score = None
        gt_path = target.get("mask_path")
        if pd.notna(gt_path):
            annotation = read_mask(truth_csv.parent / str(gt_path))
            file = run_dir / "masks" / f"{index:06d}.png"
            if file.exists() and observed:
                mask_score = mask_iou(annotation, read_mask(file))
            elif not observed:
                mask_score = mask_iou(annotation, np.zeros_like(annotation))
        success = iou >= threshold if visible else not observed
        rows.append(dict(frame_index=int(index), occlusion=target["occlusion"],
                         tracking_state=prediction["tracking_state"], observed=observed,
                         box_iou=iou, mask_iou=mask_score, center_error_px=error,
                         success=success, processing_time=prediction["processing_time"]))
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> dict:
    def mean(column):
        value = rows[column].mean()
        return float(value) if pd.notna(value) else None

    times = rows["processing_time"].dropna()
    hidden = rows[rows["occlusion"] == "complete"]
    success = mean("success")
    return dict(frames=len(rows), success_rate=success, failure_rate=1 - success,
                mean_box_iou=mean("box_iou"), mean_mask_iou=mean("mask_iou"),
                mean_center_error_px=mean("center_error_px"),
                processing_fps=float(len(times) / times.sum()) if times.sum() > 0 else None,
                complete_occlusion_false_positive_rate=(
                    float(hidden["observed"].mean()) if len(hidden) else None
                ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--multi", action="store_true",
                        help="Evaluate multi-person tracking & segmentation outputs.")
    parser.add_argument("--seq", type=str, default=None,
                        help="MOTS sequence ID (e.g., 0005, 0002, 0009, 0011) for --multi.")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="0-based start frame offset for --multi.")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum frames to evaluate for --multi.")
    parser.add_argument("--source", choices=["png", "rle"], default="png",
                        help="MOTS ground-truth source format when loading sequence directories.")
    parser.add_argument("--occlusion-manifest", type=Path, default=None,
                        help="Optional occlusion manifest CSV (frame_index,gt_id,occlusion_state) for --multi.")
    args = parser.parse_args(argv)
    if not 0 < args.iou_threshold <= 1:
        parser.error("IoU threshold must be in (0, 1]")
    if args.occlusion_manifest is not None and not args.multi:
        parser.error("--occlusion-manifest requires --multi")
    try:
        if args.multi:
            from .metrics_multi import evaluate_multi
            from .mots_dataset import load_mots_ground_truth

            dataset = load_mots_ground_truth(
                args.ground_truth,
                seq=args.seq,
                start_frame=args.start_frame,
                max_frames=args.max_frames,
                source=args.source,
            )
            report, rows = evaluate_multi(
                args.run_dir,
                dataset,
                iou_threshold=args.iou_threshold,
                return_frames=True,
                occlusion_manifest=args.occlusion_manifest,
            )
        else:
            rows = evaluate(args.run_dir, args.ground_truth, args.iou_threshold)
            report = {"all": summarize(rows), "by_occlusion": {
                name: summarize(group) for name, group in rows.groupby("occlusion")
            }}
        rows.to_csv(args.run_dir / "evaluation.csv", index=False)
        content = json.dumps(report, indent=2)
        (args.run_dir / "evaluation.json").write_text(content, encoding="utf-8")
        print(content)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
