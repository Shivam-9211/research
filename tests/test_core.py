
import numpy as np
import pytest

from src.evaluate import box_iou, mask_iou
from src.geometry import crop, mask_box
from src.main import observations
from src.tracker import Candidate, Tracker, cosine_similarity

BOX = (0, 0, 2, 2)
REF = np.array([1.0, 0.0])


@pytest.mark.parametrize("value, expected", [
    ([3.0, 0.0], 1.0), ([-1.0, 0.0], -1.0), ([0.0, 1.0], 0.0),
    ([0.0, 0.0], None), ([np.nan, 1.0], None),
])
def test_cosine(value, expected):
    assert cosine_similarity(REF, np.array(value)) == expected


def test_mask_box_and_crop_preserve_foreground():
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    mask = np.zeros((3, 4), dtype=bool)
    assert mask_box(mask) is None
    mask[0, 1] = True
    mask[2, 3] = True
    box = mask_box(mask)
    assert box == (1, 0, 4, 3)
    region = crop(frame, box, mask)
    local_mask = mask[:, 1:]
    np.testing.assert_array_equal(region[local_mask], frame[mask])
    assert not region[~local_mask].any()


def test_tracker_does_not_assign_a_tie_and_reacquires():
    tracker = Tracker(REF, BOX, 0.7, 0.05, 2, 5, 4)
    target = Candidate(BOX, REF, 0.9)
    tie = tracker.update([target, target])
    assert (tie.state, tie.best, tie.second, tie.candidate) == ("UNCERTAIN", 1, 1, None)
    assert tracker.update([]).state == "LOST"
    assert tracker.update([target]).state == "TRACKED"
    assert tracker.update([Candidate(BOX, np.zeros(2), 0.9)]).state == "UNCERTAIN"


def test_observations_skip_sam_with_no_detections(monkeypatch):
    monkeypatch.setattr("src.main.PersonDetector", lambda *args: lambda frame: iter(()))
    config = dict(yolo_weights="unused", yolo_confidence=0.25, yolo_image_size=640,
                  acceptance_threshold=0.75, ambiguity_margin=0.05,
                  lost_after=2, max_jump=10, continuity_frames=3)
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * 2
    rows = list(observations(frames, REF, BOX, config, "cpu", object(), object()))
    assert [row["state"] for _, _, row in rows] == ["UNCERTAIN", "LOST"]
    assert all(row["mask"] is None and row["best"] is None for _, _, row in rows)


def test_box_and_mask_iou():
    assert box_iou(BOX, (1, 0, 3, 2)) == pytest.approx(1 / 3)
    a = np.array([[True, True, False]])
    b = np.array([[False, True, True]])
    assert mask_iou(a, b) == pytest.approx(1 / 3)
