import json
from contextlib import closing

from src.mosev2_clip import summarize
from src.mosev2_data import Track, View
from src.mosev2_study import Study
from src.mosev2_thresholds import (
    Target, label_snapshot, metrics, read_development, threshold_sweeps, verify_baseline,
)


def make_target(category, scores):
    views = [View(str(index), "image", "mask", 1000) for index in range(len(scores))]
    return Target(category, Track(1, len(views), views), scores)


def test_thresholds_preserve_classification_when_only_review_cutoff_changes():
    targets = [
        make_target(label, [score, score])
        for label, score in (
            ("person", 0.57), ("person", 0.16), ("non-person", 0.505),
            ("non-person", 0.33), ("non-person", 0.30), ("non-person", 0.05),
            ("unresolvable", 0.45),
        )
    ]
    person_rows, confidence_rows, selected = threshold_sweeps(targets, 0.80)
    assert (selected["person_threshold"], selected["confidence_threshold"]) == (0.51, 0.85)
    assert (person_rows[16]["recall"], person_rows[16]["precision"]) == (1, 0.4)
    before = confidence_rows[0.51][34]
    assert before["confidence_threshold"] == 0.84
    assert (before["flagged_fn"], selected["flagged_fn"]) == (0, 1)
    assert selected["unresolvable"] == selected["flagged_unresolvable"] == 1
    for field in ("tp", "tn", "fp", "fn", "accuracy", "precision", "recall", "f1"):
        assert before[field] == selected[field]
    assert selected["f1"] == 2 / 3

    target = make_target("person", [0.25, 0.375])
    prediction = summarize(target.scores, target.track.views, 0.85, person_threshold=0.3125)
    assert prediction["predicted_category"] == "person"
    assert prediction["confidence"] == 0.3125
    assert prediction["review_reasons"] == ["low_confidence", "frame_disagreement"]


def test_development_analysis_preserves_inputs_and_ignores_other_scopes(tmp_path):
    config = {"confidence_threshold": 0.80}
    target = make_target("person", [0.9, 0.9])
    with closing(Study(tmp_path)) as study:
        with study.db:
            study.db.executemany("INSERT INTO video VALUES (?, ?, ?, 1)",
                                 [("dev", 0, "development"), ("reserved", 1, "holdout")])
            study.db.execute("INSERT INTO run VALUES ('baseline', ?)", (json.dumps(config),))
            study.db.executemany("INSERT INTO evidence VALUES (?, 1, ?)",
                                 [("dev", target.track.as_json()), ("reserved", "other-scope fixture")])
            study.db.execute("INSERT INTO prediction VALUES ('baseline', 'reserved', 1, 'invalid JSON')")
        study.save_predictions("baseline", "dev", [(1, summarize(target.scores, target.track.views, 0.80))])
        study.review("dev", 1, "person", "fixture-reviewer", "retained note")
        study.evaluate("baseline", "development")
    (tmp_path / "pilot_split.json").write_text(json.dumps({"development": ["dev"]}), encoding="utf-8")
    db = tmp_path / "checkpoints.sqlite3"
    saved = tmp_path / "baseline" / "evaluation_development.json"
    before = db.read_bytes(), saved.read_bytes()
    videos, targets, labels, read_config, errors = read_development(tmp_path)
    assert videos == ["dev"]
    assert targets == [target]
    assert read_config == config and not errors
    assert b"fixture-reviewer,retained note" in label_snapshot(labels)
    verify_baseline(tmp_path, metrics(targets, 0.50, 0.80), config, errors, len(videos))
    assert before == (db.read_bytes(), saved.read_bytes())
