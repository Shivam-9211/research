from collections import Counter
from contextlib import closing
import csv
import json

import pytest

from src.mosev2_clip import summarize
from src.mosev2_data import Dataset, Track, View
from src.mosev2_full_report import build_outputs, sample_confident, status
from src.mosev2_study import Study


def test_completed_export_separates_holdout_and_preserves_manual_labels(tmp_path):
    source = tmp_path / "source"
    (source / "JPEGImages").mkdir(parents=True)
    (source / "Annotations").mkdir()
    fixtures = {
        "held": ("holdout", [0.91]),
        "pilot": ("development", [0.12]),
        "new-a": ("full", [0.93, 0.08, 0.68, None]),
        "new-b": ("full", [0.94]),
    }
    (source / "meta.json").write_text(json.dumps({"videos": {
        video: {"frames": ["0.jpg"], "objects": list(range(1, len(scores) + 1))}
        for video, (_, scores) in fixtures.items()
    }}), encoding="utf-8")
    dataset = Dataset(source)
    root = tmp_path / "results"
    work = root / "full_processing"
    work.mkdir(parents=True)
    (root / "pilot_split.json").write_text(json.dumps({"development": ["pilot"], "holdout": ["held"]}),
                                         encoding="utf-8")
    work.joinpath("events.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"phase": "classification_start", "utc": "2026-12-30T00:00:00+00:00"},
        {"phase": "classification_start", "utc": "2026-12-30T00:00:10+00:00"},
        {"phase": "classification_exit", "utc": "2026-12-30T00:00:30+00:00", "exit_code": 0,
         "elapsed_seconds": 20},
    )) + "\n", encoding="utf-8")
    config = {"person_threshold": 0.51, "confidence_threshold": 0.85}
    with closing(Study(root)) as study:
        with study.db:
            study.set_once("dataset", dataset.identity)
            study.db.execute("INSERT INTO run VALUES ('calibrated', ?)", (json.dumps(config),))
        for index, (video, (scope, scores)) in enumerate(fixtures.items()):
            predictions = []
            with study.db:
                study.db.execute("INSERT INTO video VALUES (?, ?, ?, 1)", (video, index, scope))
                for object_id, score in enumerate(scores, 1):
                    views = [View(str(i), f"{i}.jpg", f"{i}.png", 1000) for i in range(2)] if score is not None else []
                    track = Track(object_id, len(views), views)
                    study.db.execute("INSERT INTO evidence VALUES (?, ?, ?)", (video, object_id, track.as_json()))
                    predictions.append((object_id, summarize([score for _ in views], views, 0.85, person_threshold=0.51)))
            study.save_predictions("calibrated", video, predictions)
        study.review("held", 1, "person", "fixture", "sealed note")
        study.review("pilot", 1, "non-person", "fixture", "")
        study.seal_holdout()
        study.export("calibrated")
        labels = [tuple(row) for row in study.db.execute("SELECT * FROM manual")]

    summary = build_outputs(root, work)
    assert summary["all_scopes"]["objects"] == 7
    assert summary["training_scope"]["objects"] == 6
    assert summary["remaining_scope"]["human_verified"] == 0
    assert (summary["remaining_scope"]["uncertain_objects"], summary["remaining_scope"]["abstentions"]) == (1, 1)
    assert summary["review"]["queued_targets"] == 2
    assert summary["review"]["audit_by_category"] == {"person": 2, "non-person": 1}
    assert summary["timing"]["interrupted_attempts"] == 1
    assert summary["timing"]["elapsed_wall_seconds"] == 30
    assert status(root)["objects"] == 5
    training = json.loads((work / "training_scope_manifest.json").read_bytes())
    assert {row["split"] for row in training["objects"]} == {"full", "development"}
    assert training["holdout_excluded"] == ["held"]
    with (work / "review_queue.csv").open(newline="", encoding="utf-8") as file:
        queue = list(csv.DictReader(file))
    assert [(row["video_id"], row["object_id"]) for row in queue] == [("new-a", "3"), ("new-a", "4")]

    with closing(Study(root)) as study:
        assert [tuple(row) for row in study.db.execute("SELECT * FROM manual")] == labels
        with study.db:
            study.db.execute("DELETE FROM completed WHERE video_id = 'new-b'")
    with pytest.raises(ValueError, match="Classification is incomplete"):
        build_outputs(root, work)


def test_confident_audit_samples_each_category_and_confidence_band():
    rows = [
        {"video_id": f"{category}-{band}-{i}", "object_id": 1, "confidence": confidence,
         "predicted_category": category, "review_reasons": [], "verification_status": "unreviewed"}
        for category in ("person", "non-person")
        for band, confidence in enumerate((0.89, 0.93, 1.0))
        for i in range(30)
    ]
    rows.extend([
        {**rows[0], "video_id": "flagged", "review_reasons": ["single_visible_view"]},
        {**rows[0], "video_id": "verified", "verification_status": "verified"},
    ])
    sample = sample_confident(rows)
    assert sample == sample_confident(rows)
    assert Counter(row["predicted_category"] for row in sample) == {"person": 60, "non-person": 60}
    assert len({row["video_id"] for row in sample}) == 120
    assert all(row["audit_stratum_population"] == 30 and row["audit_stratum_sample"] == 20 for row in sample)
