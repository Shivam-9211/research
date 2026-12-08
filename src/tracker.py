
"""Fixed-reference matching and short-term observation state."""

from dataclasses import dataclass

import numpy as np

from .features import unit_vector
from .geometry import Box


@dataclass
class Candidate:
    box: Box
    feature: np.ndarray
    confidence: float
    mask: np.ndarray | None = None


@dataclass
class Observation:
    state: str
    candidate: Candidate | None = None
    best: float | None = None
    second: float | None = None


def cosine_similarity(reference: np.ndarray, candidate: np.ndarray) -> float | None:
    a, b = unit_vector(reference), unit_vector(candidate)
    if a is None or b is None:
        return None
    return float(np.clip(np.dot(a, b), -1, 1))


def center(box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2])


class Tracker:
    def __init__(
        self, reference: np.ndarray, initial_box: Box, threshold: float,
        margin: float, lost_after: int, max_jump: float, continuity_frames: int,
    ):
        self.reference = reference
        self.threshold = threshold
        self.margin = margin
        self.lost_after = lost_after
        self.max_jump = max_jump
        self.continuity_frames = continuity_frames
        self.last_box = initial_box
        self.missed = 0

    def update(self, candidates: list[Candidate]) -> Observation:
        ranked = []
        for candidate in candidates:
            score = cosine_similarity(self.reference, candidate.feature)
            if score is not None:
                ranked.append((score, candidate))
        ranked.sort(key=lambda match: match[0], reverse=True)
        best = ranked[0][0] if ranked else None
        second = ranked[1][0] if len(ranked) > 1 else None
        if ranked:
            candidate = ranked[0][1]
            jump = np.linalg.norm(center(candidate.box) - center(self.last_box))
            continuous = (self.missed >= self.continuity_frames
                          or jump <= self.max_jump * (self.missed + 1))
            clear = second is None or (best > second and best - second >= self.margin)
            if best > self.threshold and clear and continuous:
                self.last_box = candidate.box
                self.missed = 0
                return Observation("TRACKED", candidate, best, second)
        self.missed += 1
        state = "LOST" if self.missed >= self.lost_after else "UNCERTAIN"
        return Observation(state, best=best, second=second)
