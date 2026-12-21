"""Pairwise affinity, duplicate suppression, and 1-to-1 Hungarian association."""

from dataclasses import dataclass
import math

import numpy as np

from .evaluate import box_iou, mask_iou
from .geometry import Box
from .tracker import center, cosine_similarity

INFEASIBLE_COST = 1e6
MAX_VALID_COST = 1e5


@dataclass(frozen=True)
class TrackQuery:
    """Minimal track view required for association scoring."""

    track_id: int
    pred_box: Box
    sam_mask: np.ndarray | None
    ema_feature: np.ndarray | None
    anchor_feature: np.ndarray | None
    missed: int
    is_exited: bool = False


@dataclass(frozen=True)
class DetectionQuery:
    """Minimal detection view required for association scoring."""

    box: Box
    mask: np.ndarray | None
    feature: np.ndarray | None
    confidence: float = 1.0


@dataclass(frozen=True)
class PairAffinity:
    """Detailed pairwise score breakdown between a track and a detection."""

    iou: float
    appearance: float
    raw_cosine: float | None
    motion: float
    score: float
    feasible: bool
    cost: float


@dataclass(frozen=True)
class Stage1Match:
    """Matched Stage-1 track-detection pair with affinity details."""

    track_index: int
    det_index: int
    affinity: PairAffinity
    second_best_cosine: float | None


@dataclass(frozen=True)
class Stage1Result:
    """Output of Stage-1 active-track 1-to-1 association."""

    matches: list[Stage1Match]
    unmatched_track_indices: list[int]
    unmatched_det_indices: list[int]


@dataclass(frozen=True)
class Stage2Match:
    """Matched Stage-2 re-ID candidate-detection pair."""

    candidate_index: int
    det_index: int
    affinity: PairAffinity
    second_best_cosine: float | None


@dataclass(frozen=True)
class Stage2Result:
    """Output of Stage-2 lost/exited re-identification association."""

    matches: list[Stage2Match]
    unmatched_candidate_indices: list[int]
    unmatched_det_indices: list[int]


def _has_mask(mask: np.ndarray | None) -> bool:
    return mask is not None and bool(np.any(mask))


def mask_containment(inner: np.ndarray | None, outer: np.ndarray | None) -> float:
    """Fraction of `inner` foreground pixels contained inside `outer`."""
    if inner is None or outer is None:
        return 0.0
    if inner.shape != outer.shape:
        raise ValueError("Masks must share a resolution to compute containment")
    inner_bool = inner.astype(bool, copy=False)
    area = int(np.count_nonzero(inner_bool))
    if area == 0:
        return 0.0
    outer_bool = outer.astype(bool, copy=False)
    intersection = int(np.count_nonzero(inner_bool & outer_bool))
    return float(intersection / area)


def compute_mask_or_box_iou(
    mask_a: np.ndarray | None,
    box_a: Box,
    mask_b: np.ndarray | None,
    box_b: Box,
) -> float:
    """Return Mask IoU when both masks are non-empty, otherwise Box IoU."""
    if _has_mask(mask_a) and _has_mask(mask_b):
        return mask_iou(mask_a.astype(bool, copy=False), mask_b.astype(bool, copy=False))
    return float(box_iou(box_a, box_b))


def is_duplicate_detection(
    det_box: Box,
    det_mask: np.ndarray | None,
    ref_box: Box,
    ref_mask: np.ndarray | None,
    dup_mask_iou_thresh: float,
    dup_containment_thresh: float,
    dup_box_iou_thresh: float,
) -> bool:
    """Return True if detection substantially overlaps an existing mask or box.

    When both masks are non-empty, decide strictly by mask IoU and containment so
    closely standing pedestrians with overlapping bounding boxes but distinct
    silhouettes are not falsely suppressed as duplicates.
    """
    if _has_mask(det_mask) and _has_mask(ref_mask):
        det_b = det_mask.astype(bool, copy=False)
        ref_b = ref_mask.astype(bool, copy=False)
        if mask_iou(det_b, ref_b) >= dup_mask_iou_thresh:
            return True
        if mask_containment(det_b, ref_b) >= dup_containment_thresh:
            return True
        return False
    return float(box_iou(det_box, ref_box)) >= dup_box_iou_thresh


def compute_appearance_similarity(
    ema_feature: np.ndarray | None,
    anchor_feature: np.ndarray | None,
    det_feature: np.ndarray | None,
) -> tuple[float, float | None]:
    """Compute max cosine similarity against EMA and anchor embeddings."""
    if det_feature is None:
        return 0.0, None
    scores: list[float] = []
    for ref in (ema_feature, anchor_feature):
        if ref is not None:
            sim = cosine_similarity(ref, det_feature)
            if sim is not None:
                scores.append(sim)
    if not scores:
        return 0.0, None
    raw_cos = max(scores)
    return max(0.0, raw_cos), raw_cos


def compute_motion_consistency(
    pred_box: Box,
    det_box: Box,
    missed: int,
    continuity_frames: int,
    max_jump: float | None,
    motion_sigma: float,
    relaxed_scale: float = 1.0,
) -> tuple[float, bool]:
    """Compute Gaussian motion affinity and hard continuity gate."""
    pred_c = center(pred_box)
    det_c = center(det_box)
    jump = float(np.linalg.norm(det_c - pred_c))
    if (
        missed < continuity_frames
        and max_jump is not None
        and jump > max_jump * (missed + 1) * relaxed_scale
    ):
        return 0.0, False
    w = max(0.0, float(pred_box[2] - pred_box[0]))
    h = max(0.0, float(pred_box[3] - pred_box[1]))
    scale = max(math.hypot(w, h), 32.0)
    sigma = max(float(motion_sigma), 1e-6)
    mot = math.exp(-((jump / scale) ** 2) / (2.0 * sigma * sigma))
    return float(mot), True


def compute_pair_affinity(
    track: TrackQuery,
    det: DetectionQuery,
    *,
    w_iou: float,
    w_app: float,
    w_motion: float,
    min_association_score: float,
    min_iou_gate: float,
    acceptance_threshold: float,
    motion_sigma: float,
    max_jump: float | None,
    continuity_frames: int,
) -> PairAffinity:
    """Compute combined Stage-1 affinity and feasibility gate for `(track, det)`."""
    iou_ij = compute_mask_or_box_iou(track.sam_mask, track.pred_box, det.mask, det.box)
    app_ij, raw_cos = compute_appearance_similarity(
        track.ema_feature, track.anchor_feature, det.feature
    )
    mot_ij, motion_ok = compute_motion_consistency(
        track.pred_box,
        det.box,
        track.missed,
        continuity_frames,
        max_jump,
        motion_sigma,
    )
    if raw_cos is None:
        denom = w_iou + w_motion
        score = (w_iou * iou_ij + w_motion * mot_ij) / denom if denom > 0.0 else 0.0
    else:
        score = w_iou * iou_ij + w_app * app_ij + w_motion * mot_ij
    gate_ok = iou_ij >= min_iou_gate or (
        raw_cos is not None and raw_cos >= acceptance_threshold
    )
    feasible = bool(motion_ok and gate_ok and score >= min_association_score)
    cost = (1.0 - score) if feasible else INFEASIBLE_COST
    return PairAffinity(
        iou=float(iou_ij),
        appearance=float(app_ij),
        raw_cosine=raw_cos,
        motion=float(mot_ij),
        score=float(score),
        feasible=feasible,
        cost=float(cost),
    )


def _hungarian_numpy(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Jonker-Volgenant/Munkres rectangular linear assignment fallback."""
    n_rows, n_cols = cost_matrix.shape
    transposed = False
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    idx = 0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[idx] = p[j] - 1
            col_ind[idx] = j - 1
            idx += 1
    order = np.argsort(row_ind)
    row_ind, col_ind = row_ind[order], col_ind[order]
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def linear_assignment(
    cost_matrix: np.ndarray,
    max_valid_cost: float = MAX_VALID_COST,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve 1-to-1 assignment and discard pairs with cost >= `max_valid_cost`."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be 2-dimensional")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost)
    except ImportError:
        row_ind, col_ind = _hungarian_numpy(cost)

    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        val = float(cost[r, c])
        if math.isfinite(val) and val < max_valid_cost:
            matches.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


def associate_stage1(
    tracks: list[TrackQuery],
    detections: list[DetectionQuery],
    *,
    w_iou: float,
    w_app: float,
    w_motion: float,
    min_association_score: float,
    min_iou_gate: float,
    acceptance_threshold: float,
    motion_sigma: float,
    max_jump: float | None,
    continuity_frames: int,
) -> Stage1Result:
    """Perform Stage-1 1-to-1 Hungarian association for active tracks."""
    n_tracks = len(tracks)
    n_dets = len(detections)
    if n_tracks == 0 or n_dets == 0:
        return Stage1Result([], list(range(n_tracks)), list(range(n_dets)))

    cost = np.full((n_tracks, n_dets), INFEASIBLE_COST, dtype=np.float64)
    affinities: list[list[PairAffinity]] = []
    for i, track in enumerate(tracks):
        row_aff: list[PairAffinity] = []
        for j, det in enumerate(detections):
            aff = compute_pair_affinity(
                track,
                det,
                w_iou=w_iou,
                w_app=w_app,
                w_motion=w_motion,
                min_association_score=min_association_score,
                min_iou_gate=min_iou_gate,
                acceptance_threshold=acceptance_threshold,
                motion_sigma=motion_sigma,
                max_jump=max_jump,
                continuity_frames=continuity_frames,
            )
            row_aff.append(aff)
            cost[i, j] = aff.cost
        affinities.append(row_aff)

    pairs, unmatched_tracks, unmatched_dets = linear_assignment(cost)
    matches: list[Stage1Match] = []
    for i, j in pairs:
        cos_scores = sorted(
            (a.raw_cosine for a in affinities[i] if a.raw_cosine is not None),
            reverse=True,
        )
        second = cos_scores[1] if len(cos_scores) > 1 else None
        matches.append(
            Stage1Match(
                track_index=i,
                det_index=j,
                affinity=affinities[i][j],
                second_best_cosine=second,
            )
        )
    return Stage1Result(matches, unmatched_tracks, unmatched_dets)


def associate_stage2(
    candidates: list[TrackQuery],
    detections: list[DetectionQuery],
    *,
    reid_threshold: float,
    ambiguity_margin: float,
    motion_sigma: float,
    max_jump: float | None,
    continuity_frames: int,
) -> Stage2Result:
    """Perform Stage-2 1-to-1 re-ID matching for LOST + ExitedTrack candidates."""
    n_cands = len(candidates)
    n_dets = len(detections)
    if n_cands == 0 or n_dets == 0:
        return Stage2Result([], list(range(n_cands)), list(range(n_dets)))

    # Precompute pairwise appearance + relaxed motion plausibility
    raw_cos_mat: list[list[float | None]] = [[None] * n_dets for _ in range(n_cands)]
    app_mat = np.zeros((n_cands, n_dets), dtype=np.float64)
    mot_mat = np.zeros((n_cands, n_dets), dtype=np.float64)
    motion_ok_mat = np.zeros((n_cands, n_dets), dtype=bool)
    iou_mat = np.zeros((n_cands, n_dets), dtype=np.float64)

    for i, cand in enumerate(candidates):
        for j, det in enumerate(detections):
            app_ij, raw_cos = compute_appearance_similarity(
                cand.ema_feature, cand.anchor_feature, det.feature
            )
            # Relaxed Stage-2 motion gate: 1.5x jump allowance when within continuity_frames
            mot_ij, motion_ok = compute_motion_consistency(
                cand.pred_box,
                det.box,
                cand.missed,
                continuity_frames,
                max_jump,
                motion_sigma,
                relaxed_scale=1.5,
            )
            iou_ij = compute_mask_or_box_iou(
                cand.sam_mask, cand.pred_box, det.mask, det.box
            )
            raw_cos_mat[i][j] = raw_cos
            app_mat[i, j] = app_ij
            mot_mat[i, j] = mot_ij
            motion_ok_mat[i, j] = motion_ok
            iou_mat[i, j] = iou_ij

    # Check per-detection ambiguity margin across motion-feasible candidates
    det_clear = [False] * n_dets
    det_second_best: list[float | None] = [None] * n_dets
    for j in range(n_dets):
        feasible_cos = sorted(
            (
                raw_cos_mat[i][j]
                for i in range(n_cands)
                if motion_ok_mat[i, j] and raw_cos_mat[i][j] is not None
            ),
            reverse=True,
        )
        if not feasible_cos:
            continue
        best_cos = feasible_cos[0]
        second_cos = feasible_cos[1] if len(feasible_cos) > 1 else None
        det_second_best[j] = second_cos
        if second_cos is None or (best_cos - second_cos) >= ambiguity_margin:
            det_clear[j] = True

    cost = np.full((n_cands, n_dets), INFEASIBLE_COST, dtype=np.float64)
    affinities: list[list[PairAffinity]] = []
    for i in range(n_cands):
        row_aff: list[PairAffinity] = []
        for j in range(n_dets):
            raw_cos = raw_cos_mat[i][j]
            app_ij = float(app_mat[i, j])
            mot_ij = float(mot_mat[i, j])
            iou_ij = float(iou_mat[i, j])
            score = 0.85 * app_ij + 0.15 * mot_ij
            feasible = bool(
                motion_ok_mat[i, j]
                and det_clear[j]
                and raw_cos is not None
                and raw_cos >= reid_threshold
            )
            c_val = (1.0 - score) if feasible else INFEASIBLE_COST
            cost[i, j] = c_val
            row_aff.append(
                PairAffinity(
                    iou=iou_ij,
                    appearance=app_ij,
                    raw_cosine=raw_cos,
                    motion=mot_ij,
                    score=score,
                    feasible=feasible,
                    cost=c_val,
                )
            )
        affinities.append(row_aff)

    pairs, unmatched_cands, unmatched_dets = linear_assignment(cost)
    matches = [
        Stage2Match(
            candidate_index=i,
            det_index=j,
            affinity=affinities[i][j],
            second_best_cosine=det_second_best[j],
        )
        for i, j in pairs
    ]
    return Stage2Result(matches, unmatched_cands, unmatched_dets)
