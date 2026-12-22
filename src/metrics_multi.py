"""Multi-person tracking and segmentation evaluator (Mask IoU, IDF1, HOTA, IDSW, Delay, FPS)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .evaluate import box_iou
from .geometry import Box, mask_box
from .mots_dataset import MOTSFrameGT

HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))
IGNORE_OVERLAP_THRESHOLD = 0.50


def _mask_iou_cropped(
    mask_a: np.ndarray,
    box_a: Box | None,
    area_a: int,
    mask_b: np.ndarray,
    box_b: Box | None,
    area_b: int,
) -> float:
    """Exact mask IoU using precomputed non-ignored areas and tight boxes."""
    if mask_a.shape != mask_b.shape:
        raise ValueError("Prediction and ground-truth masks must share a resolution")
    if area_a == 0 or area_b == 0 or box_a is None or box_b is None:
        return 0.0
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = int(np.count_nonzero(mask_a[iy1:iy2, ix1:ix2] & mask_b[iy1:iy2, ix1:ix2]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _valid_box(box: Box | tuple[float, float, float, float] | None) -> Box | None:
    if box is None or len(box) != 4:
        return None
    if not all(math.isfinite(float(v)) for v in box):
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _load_timing(run_dir: Path) -> tuple[float | None, float | None, dict[int, float]]:
    """Read per-frame processing_time from tracking.json first, falling back to tracking.csv."""
    per_frame_time: dict[int, float] = {}
    json_path = run_dir / "tracking.json"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for entry in payload.get("frames", []):
            val = entry.get("processing_time")
            if val is not None:
                t_val = float(val)
                if math.isfinite(t_val) and t_val >= 0.0:
                    per_frame_time[int(entry["frame_index"])] = t_val

    if not per_frame_time:
        csv_path = run_dir / "tracking.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            if not df.empty and "processing_time" in df.columns and "frame_index" in df.columns:
                dedup = df.dropna(subset=["processing_time"]).drop_duplicates(subset=["frame_index"])
                for _, row in dedup.iterrows():
                    t_val = float(row["processing_time"])
                    if math.isfinite(t_val) and t_val >= 0.0:
                        per_frame_time[int(row["frame_index"])] = t_val

    if not per_frame_time:
        return None, None, per_frame_time
    total_time = float(sum(per_frame_time.values()))
    if total_time <= 0.0:
        return None, None, per_frame_time
    fps = float(len(per_frame_time) / total_time)
    mean_time = float(total_time / len(per_frame_time))
    return fps, mean_time, per_frame_time


def _is_truthy_flag(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, np.number)):
        if pd.isna(val):
            return False
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes", "y", "t"}
    return bool(val)


def _load_prediction_rows(
    run_dir: Path,
    *,
    include_prediction_only: bool = False,
) -> dict[int, list[dict]]:
    """Load emitted prediction rows grouped by 0-based frame_index."""
    csv_path = run_dir / "tracking.csv"
    json_path = run_dir / "tracking.json"
    by_frame: dict[int, list[dict]] = defaultdict(list)

    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        seen_pairs: set[tuple[int, int]] = set()
        for _, row in df.iterrows():
            state = str(row.get("tracking_state", "")).strip().upper()
            is_pred_only = _is_truthy_flag(row.get("is_prediction_only"))
            if not include_prediction_only and (state in {"LOST", "EXITED"} or is_pred_only):
                continue
            if pd.isna(row.get("track_id")):
                continue
            frame_idx = int(row["frame_index"])
            tid = int(row["track_id"])
            pair = (frame_idx, tid)
            if not include_prediction_only:
                if pair in seen_pairs:
                    raise ValueError(
                        f"Duplicate active prediction for (frame_index={frame_idx}, track_id={tid}) in {csv_path}"
                    )
                seen_pairs.add(pair)
            mask_area_raw = row.get("mask_area")
            mask_area = (
                int(mask_area_raw)
                if mask_area_raw is not None and pd.notna(mask_area_raw)
                else None
            )
            box = _valid_box((row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2")))
            occ_lvl_raw = row.get("occlusion_level")
            obs_src_raw = row.get("observation_source")
            by_frame[frame_idx].append(
                {
                    "track_id": tid,
                    "state": state,
                    "mask_area": mask_area,
                    "box": box,
                    "is_prediction_only": is_pred_only,
                    "occlusion_level": (
                        str(occ_lvl_raw) if occ_lvl_raw is not None and pd.notna(occ_lvl_raw) else None
                    ),
                    "observation_source": (
                        str(obs_src_raw) if obs_src_raw is not None and pd.notna(obs_src_raw) else None
                    ),
                }
            )
        return by_frame

    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        seen_pairs_json: set[tuple[int, int]] = set()
        for frame_entry in payload.get("frames", []):
            frame_idx = int(frame_entry["frame_index"])
            for tr in frame_entry.get("tracks", []):
                state = str(tr.get("tracking_state", "")).strip().upper()
                is_pred_only = _is_truthy_flag(tr.get("is_prediction_only"))
                if not include_prediction_only and (state in {"LOST", "EXITED"} or is_pred_only):
                    continue
                if tr.get("track_id") is None:
                    continue
                tid = int(tr["track_id"])
                pair = (frame_idx, tid)
                if not include_prediction_only:
                    if pair in seen_pairs_json:
                        raise ValueError(
                            f"Duplicate active prediction for (frame_index={frame_idx}, track_id={tid}) in {json_path}"
                        )
                    seen_pairs_json.add(pair)
                mask_area_raw = tr.get("mask_area")
                mask_area = int(mask_area_raw) if mask_area_raw is not None else None
                box = _valid_box((tr.get("x1"), tr.get("y1"), tr.get("x2"), tr.get("y2")))
                by_frame[frame_idx].append(
                    {
                        "track_id": tid,
                        "state": state,
                        "mask_area": mask_area,
                        "box": box,
                        "is_prediction_only": is_pred_only,
                        "occlusion_level": tr.get("occlusion_level"),
                        "observation_source": tr.get("observation_source"),
                    }
                )
        return by_frame

    raise FileNotFoundError(f"Neither tracking.csv nor tracking.json found in {run_dir}")


def _load_occlusion_manifest(manifest_path: Path) -> dict[tuple[int, int], str]:
    """Load optional occlusion manifest CSV (frame_index,gt_id,occlusion_state)."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Occlusion manifest not found: {path}")
    df = pd.read_csv(path)
    required = {"frame_index", "gt_id", "occlusion_state"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Occlusion manifest {path} missing required columns {sorted(missing)}"
        )
    valid_states = {"visible", "partial", "complete", "unknown"}
    manifest: dict[tuple[int, int], str] = {}
    for _, row in df.iterrows():
        f_idx = int(row["frame_index"])
        gt_id = int(row["gt_id"])
        state = str(row["occlusion_state"]).strip().lower()
        if state not in valid_states:
            raise ValueError(
                f"Invalid occlusion_state {state!r} in {path}; expected one of {sorted(valid_states)}"
            )
        manifest[(f_idx, gt_id)] = state
    return manifest


def _interpolate_box(box_a: Box, box_b: Box, alpha: float) -> Box:
    x1 = int(round(box_a[0] + alpha * (box_b[0] - box_a[0])))
    y1 = int(round(box_a[1] + alpha * (box_b[1] - box_a[1])))
    x2 = int(round(box_a[2] + alpha * (box_b[2] - box_a[2])))
    y2 = int(round(box_a[3] + alpha * (box_b[3] - box_a[3])))
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1
    return (x1, y1, x2, y2)


def _compute_occlusion_metrics(
    frame_cache: list[dict],
    gt_to_pred_by_frame: dict[int, dict[int, int]],
    matched_pred_idx_to_gt_by_frame: dict[int, dict[int, int]],
    iou_threshold: float,
    occlusion_manifest: Path | None,
    occlusion_overlap_thresh: float,
) -> dict:
    """Compute occlusion-specific recovery, false-visible, and partial-occlusion metrics."""
    manifest_map = (
        _load_occlusion_manifest(occlusion_manifest)
        if occlusion_manifest is not None
        else None
    )
    protocol = "explicit_manifest" if manifest_map is not None else "proxy"

    all_frame_indices = [int(fc["frame_index"]) for fc in frame_cache]
    gt_visible_boxes: dict[int, dict[int, Box]] = defaultdict(dict)
    for pos, fc in enumerate(frame_cache):
        for gid, gbox in zip(fc["gt_ids"], fc["gt_boxes"]):
            if gbox is not None:
                gt_visible_boxes[int(gid)][pos] = gbox

    all_gt_ids = set(gt_visible_boxes.keys())
    if manifest_map is not None:
        all_gt_ids.update(gid for _, gid in manifest_map.keys())
    sorted_gt_ids = sorted(all_gt_ids)

    gt_state: dict[tuple[int, int], str] = {}
    gt_proxy_box: dict[tuple[int, int], Box | None] = {}

    if manifest_map is not None:
        for gid in sorted_gt_ids:
            vis_positions = sorted(gt_visible_boxes.get(gid, {}).keys())
            for pos, f_idx in enumerate(all_frame_indices):
                vis_box = gt_visible_boxes.get(gid, {}).get(pos)
                if (f_idx, gid) in manifest_map:
                    st = manifest_map[(f_idx, gid)]
                    gt_state[(f_idx, gid)] = st
                    if vis_box is not None:
                        gt_proxy_box[(f_idx, gid)] = vis_box
                    elif st == "complete" and vis_positions:
                        prev_pos = max((p for p in vis_positions if p < pos), default=None)
                        next_pos = min((p for p in vis_positions if p > pos), default=None)
                        if prev_pos is not None and next_pos is not None:
                            f_a = all_frame_indices[prev_pos]
                            f_b = all_frame_indices[next_pos]
                            alpha = (f_idx - f_a) / (f_b - f_a) if f_b != f_a else 0.5
                            gt_proxy_box[(f_idx, gid)] = _interpolate_box(
                                gt_visible_boxes[gid][prev_pos],
                                gt_visible_boxes[gid][next_pos],
                                alpha,
                            )
                        else:
                            gt_proxy_box[(f_idx, gid)] = None
                elif vis_box is not None:
                    gt_state[(f_idx, gid)] = "visible"
                    gt_proxy_box[(f_idx, gid)] = vis_box
    else:
        # Proxy partial occlusion: visible GT frames with pairwise GT Box IoU >= threshold.
        for pos, fc in enumerate(frame_cache):
            f_idx = int(fc["frame_index"])
            gids = fc["gt_ids"]
            gboxes = fc["gt_boxes"]
            for i, gid in enumerate(gids):
                gbox_i = gboxes[i]
                gt_proxy_box[(f_idx, int(gid))] = gbox_i
                is_partial = False
                if gbox_i is not None:
                    for k, gbox_k in enumerate(gboxes):
                        if i == k or gbox_k is None:
                            continue
                        if box_iou(gbox_i, gbox_k) >= occlusion_overlap_thresh:
                            is_partial = True
                            break
                gt_state[(f_idx, int(gid))] = "partial" if is_partial else "visible"

        # Proxy complete occlusion: interior GT gaps where interpolated box overlaps visible GT >= threshold.
        for gid in sorted_gt_ids:
            vis_positions = sorted(gt_visible_boxes.get(gid, {}).keys())
            for idx in range(len(vis_positions) - 1):
                pos_a = vis_positions[idx]
                pos_b = vis_positions[idx + 1]
                if pos_b <= pos_a + 1:
                    continue
                f_a = all_frame_indices[pos_a]
                f_b = all_frame_indices[pos_b]
                box_a = gt_visible_boxes[gid][pos_a]
                box_b = gt_visible_boxes[gid][pos_b]
                for pos in range(pos_a + 1, pos_b):
                    f_gap = all_frame_indices[pos]
                    alpha = (f_gap - f_a) / (f_b - f_a) if f_b != f_a else 0.5
                    interp = _interpolate_box(box_a, box_b, alpha)
                    overlaps_visible = any(
                        other_box is not None and box_iou(interp, other_box) >= occlusion_overlap_thresh
                        for other_box in frame_cache[pos]["gt_boxes"]
                    )
                    if overlaps_visible:
                        gt_state[(f_gap, gid)] = "complete"
                        gt_proxy_box[(f_gap, gid)] = interp
                    else:
                        gt_state[(f_gap, gid)] = "unknown"
                        gt_proxy_box[(f_gap, gid)] = None

    confirmed_complete_events = 0
    recovered_identity_events = 0
    reappearance_idsw = 0
    false_visible_detections = 0
    recovery_times: list[int] = []
    bin_stats: dict[str, dict[str, int | float | None]] = {
        "1-3": {"events": 0, "recovered": 0, "recovery_rate": None},
        "4-10": {"events": 0, "recovered": 0, "recovery_rate": None},
        ">10": {"events": 0, "recovered": 0, "recovery_rate": None},
    }
    failure_cases: list[dict] = []

    for gid in sorted_gt_ids:
        comp_positions = [
            pos
            for pos, f_idx in enumerate(all_frame_indices)
            if gt_state.get((f_idx, gid)) == "complete"
        ]
        if not comp_positions:
            continue
        events: list[tuple[int, int]] = []
        run_start = comp_positions[0]
        run_end = comp_positions[0]
        for p in comp_positions[1:]:
            if p == run_end + 1:
                run_end = p
            else:
                events.append((run_start, run_end))
                run_start = p
                run_end = p
        events.append((run_start, run_end))

        for ev_idx, (start_pos, end_pos) in enumerate(events):
            confirmed_complete_events += 1
            dur = end_pos - start_pos + 1
            bin_key = "1-3" if dur <= 3 else ("4-10" if dur <= 10 else ">10")
            bin_stats[bin_key]["events"] = int(bin_stats[bin_key]["events"]) + 1

            pre_pred_id: int | None = None
            for p in range(start_pos - 1, -1, -1):
                f_prev = all_frame_indices[p]
                if gt_state.get((f_prev, gid)) == "complete":
                    continue
                if gid in gt_to_pred_by_frame[f_prev]:
                    pre_pred_id = gt_to_pred_by_frame[f_prev][gid]
                    break

            for p in range(start_pos, end_pos + 1):
                f_occ = all_frame_indices[p]
                occ_box = gt_proxy_box.get((f_occ, gid))
                fc = frame_cache[p]
                matched_pj_to_gt = matched_pred_idx_to_gt_by_frame[f_occ]
                seen_false_pids: set[int] = set()
                for pj, pid in enumerate(fc["pred_ids"]):
                    if pid in seen_false_pids:
                        continue
                    pbox = fc["pred_boxes"][pj]
                    matched_gt = matched_pj_to_gt.get(pj)
                    is_own_id = pre_pred_id is not None and pid == pre_pred_id
                    is_matched_self = matched_gt == gid
                    is_unmatched_overlap = (
                        matched_gt is None
                        and occ_box is not None
                        and pbox is not None
                        and box_iou(occ_box, pbox) >= iou_threshold
                    )
                    if is_own_id or is_matched_self or is_unmatched_overlap:
                        seen_false_pids.add(pid)
                        false_visible_detections += 1
                        failure_cases.append(
                            {
                                "type": "false_visible_during_complete_occlusion",
                                "gt_id": int(gid),
                                "frame_index": int(f_occ),
                                "pred_id": int(pid),
                            }
                        )

            next_ev_start = (
                events[ev_idx + 1][0]
                if ev_idx + 1 < len(events)
                else len(all_frame_indices)
            )
            first_vis_after_pos: int | None = None
            first_match_pos: int | None = None
            for p in range(end_pos + 1, next_ev_start):
                f_after = all_frame_indices[p]
                st_after = gt_state.get((f_after, gid))
                if st_after == "complete":
                    continue
                if first_vis_after_pos is None and (
                    st_after in {"visible", "partial"} or p in gt_visible_boxes.get(gid, {})
                ):
                    first_vis_after_pos = p
                if gid in gt_to_pred_by_frame[f_after]:
                    first_match_pos = p
                    break

            if first_match_pos is not None:
                post_pred_id = gt_to_pred_by_frame[all_frame_indices[first_match_pos]][gid]
                if pre_pred_id is not None:
                    if post_pred_id == pre_pred_id:
                        recovered_identity_events += 1
                        bin_stats[bin_key]["recovered"] = (
                            int(bin_stats[bin_key]["recovered"]) + 1
                        )
                        ref_pos = (
                            first_vis_after_pos
                            if first_vis_after_pos is not None
                            else (end_pos + 1)
                        )
                        ttr = max(
                            0,
                            all_frame_indices[first_match_pos] - all_frame_indices[ref_pos],
                        )
                        recovery_times.append(int(ttr))
                    else:
                        reappearance_idsw += 1
                        failure_cases.append(
                            {
                                "type": "reappearance_idsw",
                                "gt_id": int(gid),
                                "start_frame": int(all_frame_indices[start_pos]),
                                "end_frame": int(all_frame_indices[end_pos]),
                                "duration": int(dur),
                                "pre_pred_id": int(pre_pred_id),
                                "post_pred_id": int(post_pred_id),
                            }
                        )
                else:
                    failure_cases.append(
                        {
                            "type": "no_prior_identity_before_occlusion",
                            "gt_id": int(gid),
                            "start_frame": int(all_frame_indices[start_pos]),
                            "end_frame": int(all_frame_indices[end_pos]),
                            "duration": int(dur),
                            "pre_pred_id": None,
                            "post_pred_id": int(post_pred_id),
                        }
                    )
            elif first_vis_after_pos is not None or pre_pred_id is not None:
                failure_cases.append(
                    {
                        "type": "unrecovered_after_occlusion",
                        "gt_id": int(gid),
                        "start_frame": int(all_frame_indices[start_pos]),
                        "end_frame": int(all_frame_indices[end_pos]),
                        "duration": int(dur),
                        "pre_pred_id": int(pre_pred_id) if pre_pred_id is not None else None,
                        "post_pred_id": None,
                    }
                )

    for b_info in bin_stats.values():
        ev_cnt = int(b_info["events"])
        rec_cnt = int(b_info["recovered"])
        b_info["recovery_rate"] = float(rec_cnt / ev_cnt) if ev_cnt > 0 else None

    identity_recovery_rate = (
        float(recovered_identity_events / confirmed_complete_events)
        if confirmed_complete_events > 0
        else None
    )
    mean_ttr = float(np.mean(recovery_times)) if recovery_times else None

    # Partial occlusion subset metrics
    partial_gt_count = 0
    partial_tp = 0
    partial_idsw = 0
    partial_cooccur: dict[tuple[int, int], int] = defaultdict(int)
    last_matched_for_gt: dict[int, int] = {}

    for fc in frame_cache:
        f_idx = int(fc["frame_index"])
        gt_matches = gt_to_pred_by_frame[f_idx]
        for gid in fc["gt_ids"]:
            gid_int = int(gid)
            is_part = gt_state.get((f_idx, gid_int)) == "partial"
            if is_part:
                partial_gt_count += 1
            if gid_int in gt_matches:
                pid = gt_matches[gid_int]
                if is_part:
                    partial_tp += 1
                    partial_cooccur[(gid_int, pid)] += 1
                    if (
                        gid_int in last_matched_for_gt
                        and last_matched_for_gt[gid_int] != pid
                    ):
                        partial_idsw += 1
                        failure_cases.append(
                            {
                                "type": "partial_occlusion_idsw",
                                "gt_id": gid_int,
                                "frame_index": f_idx,
                                "pre_pred_id": int(last_matched_for_gt[gid_int]),
                                "post_pred_id": int(pid),
                            }
                        )
                last_matched_for_gt[gid_int] = pid

    partial_recall = (
        float(partial_tp / partial_gt_count) if partial_gt_count > 0 else None
    )
    if partial_gt_count == 0:
        partial_idf1: float | None = None
    elif not partial_cooccur:
        partial_idf1 = 0.0
    else:
        p_gids = sorted({g for g, _ in partial_cooccur})
        p_pids = sorted({p for _, p in partial_cooccur})
        p_cost = np.zeros((len(p_gids), len(p_pids)), dtype=np.float64)
        for i, g in enumerate(p_gids):
            for j, p in enumerate(p_pids):
                p_cost[i, j] = -float(partial_cooccur.get((g, p), 0))
        pr_ind, pc_ind = linear_sum_assignment(p_cost)
        idtp_p = int(
            sum(
                partial_cooccur.get((p_gids[r], p_pids[c]), 0)
                for r, c in zip(pr_ind, pc_ind)
            )
        )
        denom_p = partial_gt_count + partial_tp
        partial_idf1 = float((2 * idtp_p) / denom_p) if denom_p > 0 else 0.0

    return {
        "occlusion_protocol": protocol,
        "occlusion_overlap_thresh": float(occlusion_overlap_thresh),
        "confirmed_complete_occlusion_events": int(confirmed_complete_events),
        "recovered_identity_events": int(recovered_identity_events),
        "identity_recovery_rate": identity_recovery_rate,
        "mean_time_to_recovery_frames": mean_ttr,
        "reappearance_idsw": int(reappearance_idsw),
        "false_visible_detections_during_complete_occlusion": int(
            false_visible_detections
        ),
        "duration_bins": bin_stats,
        "partial_occlusion_frames": int(partial_gt_count),
        "partial_occlusion_idf1": partial_idf1,
        "partial_occlusion_recall": partial_recall,
        "partial_occlusion_idsw": int(partial_idsw),
        "failure_cases": failure_cases,
    }


def _hungarian_match(
    iou_matrix: np.ndarray, threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve 1-to-1 Hungarian matching for pairs with IoU >= threshold."""
    n_gt, n_pred = iou_matrix.shape
    if n_gt == 0 or n_pred == 0:
        return [], list(range(n_gt)), list(range(n_pred))

    cost = np.full((n_gt, n_pred), 1e9, dtype=np.float64)
    feasible = iou_matrix >= threshold
    cost[feasible] = -iou_matrix[feasible]
    row_ind, col_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if iou_matrix[r, c] >= threshold:
            matches.append((r, c))
            matched_g.add(r)
            matched_p.add(c)

    unmatched_g = [i for i in range(n_gt) if i not in matched_g]
    unmatched_p = [j for j in range(n_pred) if j not in matched_p]
    return matches, unmatched_g, unmatched_p


def evaluate_multi(
    run_dir: Path,
    ground_truth: Sequence[MOTSFrameGT],
    iou_threshold: float = 0.5,
    *,
    return_frames: bool = False,
    occlusion_manifest: Path | None = None,
    occlusion_overlap_thresh: float = 0.20,
) -> dict | tuple[dict, pd.DataFrame]:
    """Evaluate multi-person tracking & segmentation outputs against MOTS ground truth."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")

    run_dir = Path(run_dir)
    frames_gt = list(ground_truth)
    seq_name = str(getattr(ground_truth, "seq", "custom"))
    start_frame = int(getattr(ground_truth, "start_frame", 0))
    total_sequence_frames = int(getattr(ground_truth, "total_sequence_frames", len(frames_gt)))

    processing_fps, mean_frame_time_s, per_frame_time = _load_timing(run_dir)
    pred_rows_by_frame = _load_prediction_rows(run_dir)
    all_pred_rows_by_frame = _load_prediction_rows(run_dir, include_prediction_only=True)
    prediction_only_count = sum(
        1 for rows in all_pred_rows_by_frame.values() for r in rows if r.get("is_prediction_only")
    )

    masks_dir = run_dir / "masks"
    has_pred_masks = masks_dir.is_dir() and any(masks_dir.glob("*.png"))
    gt_has_masks = any(len(f.instances) > 0 for f in frames_gt)
    gt_has_boxes_only = (not gt_has_masks) and any(len(f.boxes) > 0 for f in frames_gt)
    matching_mode = "mask_iou" if (has_pred_masks and not gt_has_boxes_only) else "box_iou_fallback"

    # Precompute per-frame GT/Pred objects, similarity matrices, and ignore overlaps once.
    frame_cache: list[dict] = []
    gt_total_counts: dict[int, int] = defaultdict(int)
    gt_first_frame: dict[int, int] = {}
    total_gt_instances = 0

    for frame_gt in frames_gt:
        f_idx = int(frame_gt.frame_index)
        ignore_mask = np.asarray(frame_gt.ignore_mask, dtype=bool)
        has_ignore = bool(np.any(ignore_mask))
        not_ignore = ~ignore_mask if has_ignore else None

        if matching_mode == "mask_iou":
            raw_gt_ids = sorted(frame_gt.instances.keys())
        else:
            raw_gt_ids = sorted(set(frame_gt.boxes.keys()) | set(frame_gt.instances.keys()))

        gt_ids: list[int] = []
        gt_boxes: list[Box | None] = []
        gt_eff_masks: list[np.ndarray] = []
        gt_eff_boxes: list[Box | None] = []
        gt_eff_areas: list[int] = []

        for gid in raw_gt_ids:
            if matching_mode == "mask_iou":
                raw_mask = np.asarray(frame_gt.instances[gid], dtype=bool)
                eff_mask = raw_mask & not_ignore if not_ignore is not None else raw_mask
                eff_area = int(np.count_nonzero(eff_mask))
                if eff_area == 0:
                    continue
                eff_box = mask_box(eff_mask)
                gt_ids.append(gid)
                gt_eff_masks.append(eff_mask)
                gt_eff_boxes.append(eff_box)
                gt_eff_areas.append(eff_area)
                gt_boxes.append(frame_gt.boxes.get(gid) or mask_box(raw_mask))
            else:
                gbox = frame_gt.boxes.get(gid)
                if gbox is None and gid in frame_gt.instances:
                    gbox = mask_box(frame_gt.instances[gid])
                gt_ids.append(gid)
                gt_boxes.append(gbox)

            gt_total_counts[gid] += 1
            total_gt_instances += 1
            if gid not in gt_first_frame:
                gt_first_frame[gid] = f_idx

        # Load and filter predictions for this frame
        pred_ids: list[int] = []
        pred_boxes: list[Box | None] = []
        pred_eff_masks: list[np.ndarray] = []
        pred_eff_boxes: list[Box | None] = []
        pred_eff_areas: list[int] = []
        pred_ignore_fracs: list[float] = []

        raw_preds = pred_rows_by_frame.get(f_idx, [])
        mask_img: np.ndarray | None = None
        if matching_mode == "mask_iou" and raw_preds:
            mask_path = masks_dir / f"{f_idx:06d}.png"
            if mask_path.is_file():
                mask_img = cv2.imdecode(
                    np.frombuffer(mask_path.read_bytes(), dtype=np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )

        for pred in raw_preds:
            pid = int(pred["track_id"])
            if matching_mode == "mask_iou":
                if pred["mask_area"] is not None and pred["mask_area"] <= 0:
                    continue
                if mask_img is None:
                    continue
                raw_pmask = mask_img == pid
                raw_parea = int(np.count_nonzero(raw_pmask))
                if raw_parea <= 0:
                    continue
                if has_ignore and raw_pmask.shape == ignore_mask.shape:
                    ign_overlap = int(np.count_nonzero(raw_pmask & ignore_mask)) / raw_parea
                    eff_pmask = raw_pmask & not_ignore
                else:
                    ign_overlap = 0.0
                    eff_pmask = raw_pmask
                eff_parea = int(np.count_nonzero(eff_pmask))
                eff_pbox = mask_box(eff_pmask) if eff_parea > 0 else None
                pbox = pred["box"] or mask_box(raw_pmask)

                pred_ids.append(pid)
                pred_boxes.append(pbox)
                pred_eff_masks.append(eff_pmask)
                pred_eff_boxes.append(eff_pbox)
                pred_eff_areas.append(eff_parea)
                pred_ignore_fracs.append(float(ign_overlap))
            else:
                pbox = pred["box"]
                if pbox is None:
                    continue
                if has_ignore and ignore_mask.ndim == 2 and ignore_mask.shape[0] > 1:
                    ih, iw = ignore_mask.shape
                    px1, py1, px2, py2 = pbox
                    box_area = max(0, px2 - px1) * max(0, py2 - py1)
                    cx1, cy1 = max(0, px1), max(0, py1)
                    cx2, cy2 = min(iw, px2), min(ih, py2)
                    if box_area > 0 and cx2 > cx1 and cy2 > cy1:
                        ign_overlap = (
                            int(np.count_nonzero(ignore_mask[cy1:cy2, cx1:cx2])) / box_area
                        )
                    else:
                        ign_overlap = 0.0
                else:
                    ign_overlap = 0.0

                pred_ids.append(pid)
                pred_boxes.append(pbox)
                pred_ignore_fracs.append(float(ign_overlap))

        n_gt = len(gt_ids)
        n_pred = len(pred_ids)
        iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
        box_iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)

        for gi in range(n_gt):
            gbox = gt_boxes[gi]
            for pj in range(n_pred):
                pbox = pred_boxes[pj]
                biou = box_iou(gbox, pbox) if (gbox is not None and pbox is not None) else 0.0
                box_iou_mat[gi, pj] = biou
                if matching_mode == "mask_iou":
                    iou_mat[gi, pj] = _mask_iou_cropped(
                        gt_eff_masks[gi],
                        gt_eff_boxes[gi],
                        gt_eff_areas[gi],
                        pred_eff_masks[pj],
                        pred_eff_boxes[pj],
                        pred_eff_areas[pj],
                    )
                else:
                    iou_mat[gi, pj] = biou

        frame_cache.append(
            {
                "frame_index": f_idx,
                "frame_num_1based": int(frame_gt.frame_num_1based),
                "gt_ids": gt_ids,
                "gt_boxes": gt_boxes,
                "pred_ids": pred_ids,
                "pred_boxes": pred_boxes,
                "iou_mat": iou_mat,
                "box_iou_mat": box_iou_mat,
                "pred_ignore_fracs": pred_ignore_fracs,
            }
        )

    # Primary threshold evaluation (Precision/Recall/F1, Mask/Box IoU, IDF1, IDSW, Delay)
    tp_total = 0
    fp_total = 0
    fn_total = 0
    ignored_predictions = 0
    idsw_total = 0
    matched_mask_ious: list[float] = []
    matched_box_ious: list[float] = []

    last_matched_pred_for_gt: dict[int, int] = {}
    gt_first_matched: dict[int, int] = {}
    cooccur: dict[tuple[int, int], int] = defaultdict(int)
    pred_total_counts: dict[int, int] = defaultdict(int)
    per_frame_rows: list[dict] = []
    gt_to_pred_by_frame: dict[int, dict[int, int]] = defaultdict(dict)
    matched_pred_idx_to_gt_by_frame: dict[int, dict[int, int]] = defaultdict(dict)

    for fc in frame_cache:
        f_idx = fc["frame_index"]
        gt_ids = fc["gt_ids"]
        pred_ids = fc["pred_ids"]
        iou_mat = fc["iou_mat"]
        box_iou_mat = fc["box_iou_mat"]
        ign_fracs = fc["pred_ignore_fracs"]

        matches, unmatched_g, unmatched_p = _hungarian_match(iou_mat, iou_threshold)

        frame_tp = len(matches)
        frame_fn = len(unmatched_g)
        frame_fp = 0
        frame_ignored_fp = 0
        frame_idsw = 0
        frame_mask_ious: list[float] = []
        frame_box_ious: list[float] = []

        for gi, pj in matches:
            gid = gt_ids[gi]
            pid = pred_ids[pj]
            gt_to_pred_by_frame[f_idx][int(gid)] = int(pid)
            matched_pred_idx_to_gt_by_frame[f_idx][int(pj)] = int(gid)
            pred_total_counts[pid] += 1
            cooccur[(gid, pid)] += 1

            if gid not in gt_first_matched:
                gt_first_matched[gid] = f_idx
            if gid in last_matched_pred_for_gt and last_matched_pred_for_gt[gid] != pid:
                idsw_total += 1
                frame_idsw += 1
            last_matched_pred_for_gt[gid] = pid

            b_val = float(box_iou_mat[gi, pj])
            matched_box_ious.append(b_val)
            frame_box_ious.append(b_val)
            if matching_mode == "mask_iou":
                m_val = float(iou_mat[gi, pj])
                matched_mask_ious.append(m_val)
                frame_mask_ious.append(m_val)

        for pj in unmatched_p:
            if ign_fracs[pj] > IGNORE_OVERLAP_THRESHOLD:
                ignored_predictions += 1
                frame_ignored_fp += 1
            else:
                frame_fp += 1
                pred_total_counts[pred_ids[pj]] += 1

        tp_total += frame_tp
        fp_total += frame_fp
        fn_total += frame_fn

        per_frame_rows.append(
            {
                "frame_index": f_idx,
                "frame_num_1based": fc["frame_num_1based"],
                "gt_count": len(gt_ids),
                "pred_count": len(pred_ids),
                "tp": frame_tp,
                "fp": frame_fp,
                "fn": frame_fn,
                "ignored_fp": frame_ignored_fp,
                "idsw": frame_idsw,
                "mean_mask_iou": (
                    float(np.mean(frame_mask_ious)) if frame_mask_ious else None
                ),
                "mean_box_iou": float(np.mean(frame_box_ious)) if frame_box_ious else None,
                "processing_time": per_frame_time.get(f_idx),
            }
        )

    # Detection metrics
    if tp_total + fp_total > 0:
        det_precision = float(tp_total / (tp_total + fp_total))
    else:
        det_precision = 1.0 if (tp_total == 0 and fp_total == 0 and fn_total == 0) else 0.0

    if tp_total + fn_total > 0:
        det_recall = float(tp_total / (tp_total + fn_total))
    else:
        det_recall = 1.0 if (tp_total == 0 and fn_total == 0) else 0.0

    det_denom = 2 * tp_total + fp_total + fn_total
    if det_denom > 0:
        det_f1 = float((2 * tp_total) / det_denom)
    else:
        det_f1 = 1.0 if (tp_total == 0 and fp_total == 0 and fn_total == 0) else 0.0

    # IDF1 / IDP / IDR
    unique_gt_ids = sorted(gt_total_counts.keys())
    unique_pred_ids = sorted(pred_total_counts.keys())
    if unique_gt_ids and unique_pred_ids:
        id_cost = np.zeros((len(unique_gt_ids), len(unique_pred_ids)), dtype=np.float64)
        for i, gid in enumerate(unique_gt_ids):
            for j, pid in enumerate(unique_pred_ids):
                id_cost[i, j] = -float(cooccur.get((gid, pid), 0))
        r_ind, c_ind = linear_sum_assignment(id_cost)
        idtp = int(sum(cooccur.get((unique_gt_ids[r], unique_pred_ids[c]), 0) for r, c in zip(r_ind, c_ind)))
    else:
        idtp = 0

    total_gt_count = int(sum(gt_total_counts.values()))
    total_pred_count = int(sum(pred_total_counts.values()))
    idfn = total_gt_count - idtp
    idfp = total_pred_count - idtp

    if idtp == 0 and idfp == 0 and idfn == 0:
        idp = 1.0
        idr = 1.0
        idf1 = 1.0
    else:
        idp = float(idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
        idr = float(idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0
        idf1_denom = 2 * idtp + idfp + idfn
        idf1 = float((2 * idtp) / idf1_denom) if idf1_denom > 0 else 0.0

    # HOTA / DetA / AssA over 19 alpha thresholds (0.05..0.95)
    deta_list: list[float] = []
    assa_list: list[float] = []
    hota_list: list[float] = []

    for alpha in HOTA_ALPHAS:
        tp_a = 0
        fp_a = 0
        fn_a = 0
        tpa_counts: dict[tuple[int, int], int] = defaultdict(int)
        pred_counts_a: dict[int, int] = defaultdict(int)

        for fc in frame_cache:
            gt_ids = fc["gt_ids"]
            pred_ids = fc["pred_ids"]
            iou_mat = fc["iou_mat"]
            ign_fracs = fc["pred_ignore_fracs"]

            matches_a, un_g_a, un_p_a = _hungarian_match(iou_mat, alpha)
            tp_a += len(matches_a)
            fn_a += len(un_g_a)

            for gi, pj in matches_a:
                gid = gt_ids[gi]
                pid = pred_ids[pj]
                tpa_counts[(gid, pid)] += 1
                pred_counts_a[pid] += 1

            for pj in un_p_a:
                if ign_fracs[pj] <= IGNORE_OVERLAP_THRESHOLD:
                    fp_a += 1
                    pred_counts_a[pred_ids[pj]] += 1

        det_denom_a = tp_a + fp_a + fn_a
        deta_a = float(tp_a / det_denom_a) if det_denom_a > 0 else 0.0

        if tp_a == 0:
            assa_a = 0.0
        else:
            ass_sum = 0.0
            for (gid, pid), tpa in tpa_counts.items():
                assoc_denom = gt_total_counts[gid] + pred_counts_a[pid] - tpa
                if assoc_denom > 0:
                    ass_sum += tpa * (tpa / assoc_denom)
            assa_a = float(ass_sum / tp_a)

        hota_a = float(math.sqrt(deta_a * assa_a))
        deta_list.append(deta_a)
        assa_list.append(assa_a)
        hota_list.append(hota_a)

    # New-person detection delay (clip-relative t_first_gt > 0)
    new_delays: list[int] = []
    undetected_new_persons = 0
    new_gt_tracks = 0
    all_delays: list[int] = []

    for gid, t_first_gt in gt_first_frame.items():
        t_first_match = gt_first_matched.get(gid)
        if t_first_match is not None:
            all_delays.append(t_first_match - t_first_gt)
        if t_first_gt > 0:
            new_gt_tracks += 1
            if t_first_match is None:
                undetected_new_persons += 1
            else:
                new_delays.append(t_first_match - t_first_gt)

    occlusion_metrics = _compute_occlusion_metrics(
        frame_cache=frame_cache,
        gt_to_pred_by_frame=gt_to_pred_by_frame,
        matched_pred_idx_to_gt_by_frame=matched_pred_idx_to_gt_by_frame,
        iou_threshold=float(iou_threshold),
        occlusion_manifest=occlusion_manifest,
        occlusion_overlap_thresh=float(occlusion_overlap_thresh),
    )
    occlusion_metrics["prediction_only_rows"] = int(prediction_only_count)

    report = {
        "matching_mode": matching_mode,
        "iou_threshold": float(iou_threshold),
        "mean_mask_iou": (
            float(np.mean(matched_mask_ious))
            if (matching_mode == "mask_iou" and matched_mask_ious)
            else None
        ),
        "mean_box_iou": float(np.mean(matched_box_ious)) if matched_box_ious else None,
        "detection_precision": det_precision,
        "detection_recall": det_recall,
        "detection_f1": det_f1,
        "idf1": idf1,
        "idp": idp,
        "idr": idr,
        "hota": float(np.mean(hota_list)) if hota_list else 0.0,
        "deta": float(np.mean(deta_list)) if deta_list else 0.0,
        "assa": float(np.mean(assa_list)) if assa_list else 0.0,
        "idsw": int(idsw_total),
        "mean_new_person_delay_frames": float(np.mean(new_delays)) if new_delays else None,
        "median_new_person_delay_frames": float(np.median(new_delays)) if new_delays else None,
        "undetected_new_persons": int(undetected_new_persons),
        "all_tracks_mean_delay_frames": float(np.mean(all_delays)) if all_delays else None,
        "processing_fps": processing_fps,
        "mean_frame_time_s": mean_frame_time_s,
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
        "idtp": int(idtp),
        "idfp": int(idfp),
        "idfn": int(idfn),
        "ignored_predictions": int(ignored_predictions),
        "total_gt_tracks": len(unique_gt_ids),
        "new_gt_tracks": int(new_gt_tracks),
        "dataset_coverage": {
            "sequence": seq_name,
            "start_frame": start_frame,
            "num_frames": len(frames_gt),
            "total_sequence_frames": total_sequence_frames,
            "gt_tracks_evaluated": len(unique_gt_ids),
            "gt_instances_evaluated": int(total_gt_instances),
        },
        "occlusion_metrics": occlusion_metrics,
    }

    if return_frames:
        return report, pd.DataFrame(per_frame_rows)
    return report
