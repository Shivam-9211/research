"""Regressions for MOSEv2 label integrity, selection, and temporal summaries."""

from contextlib import closing
import json

import pytest

from src import mosev2_person_scope as scope
from src.mosev2_person_tracks import describe_track
from src.mosev2_study import write_json
from src.mosev2_uncertain_review import BATCH_DIR, UncertainBatch, export_labels


def target(video, split, predicted, flagged, verified=None):
    return {
        "video_id": video, "object_id": 1, "split": split, "predicted_category": predicted,
        "review_required": flagged, "person_score": 0.49 if predicted == "non-person" else 0.91,
        "confidence": 0.51 if predicted == "non-person" else 0.91, "visible_frames": 3,
        "review_reasons": ["frame_disagreement"] if flagged else [],
        "verification_status": "verified" if verified else "unreviewed", "verified_category": verified,
    }


def label(video, human):
    return {"video_id": video, "object_id": 1, "human_label": human}


def test_training_scope_preserves_source_and_only_selects_confirmed_person():
    frozen = [target("dev", "development", "non-person", False, "person"),
              target("audit", "full", "person", False), target("batch", "full", "non-person", True),
              target("unverified", "full", "person", False), target("uncertain", "full", "non-person", True)]
    sources = ([label("dev", "person")], [label("audit", "non-person")], [label("batch", "unresolvable")])
    output = scope.training_manifest(frozen, sources)
    assert [row["disposition"] for row in output] == [
        "human_confirmed_person", "human_confirmed_non_person", "human_unresolvable",
        "unverified_high_confidence_candidate", "unreviewed_uncertain_candidate",
    ]
    assert [row["video_id"] for row in output if row["person_track_eligible"]] == ["dev"]
    assert output[0]["predicted_category"] == "non-person"
    assert output[2]["frozen_review_required"] and output[2]["label_source"] == "uncertainty_batch_01"
    with pytest.raises(ValueError, match="holdout"):
        scope.training_manifest([*frozen, target("holdout", "holdout", "person", False)], sources)
    with pytest.raises(ValueError, match="duplicate human label"):
        scope.training_manifest(frozen, (sources[0], sources[1], [label("audit", "person")]))


def test_batch_comparison_keeps_unresolvable_out_of_binary_metrics():
    human = [label("miss", "person"), label("false", "non-person"), label("unknown", "unresolvable")]
    predictions = {(row["video_id"], 1): row for row in [
        target("miss", "full", "non-person", True), target("false", "full", "person", True),
        target("unknown", "full", "person", True),
    ]}
    rows, summary = scope.batch_comparison(human, predictions)
    assert [row["outcome"] for row in rows] == ["FN", "FP", "unresolvable"]
    assert summary["recovered_missed_persons"] == 1 and summary["resolved"] == 2
    assert summary["unresolvable"] == 1 and summary["resolved_agreement"] == 0


def test_batch_verification_rejects_checksum_or_provenance_changes(tmp_path, monkeypatch):
    directory = tmp_path / "quality_review" / BATCH_DIR
    planned = [{"video_id": "v", "object_id": "1", "review_rank": "1"}]
    source = {"targets": 1, "selection": "Priority triage", "priority_plan_sha256": "example"}
    receipt, identity, evidence = {"test": True}, {"dataset": "test"}, {("v", 1): "{}"}
    monkeypatch.setattr(scope, "batch_inputs", lambda *args: (source.copy(), planned, evidence))
    with closing(UncertainBatch(directory, create=True)) as batch:
        batch.initialize({**source, "verification": receipt}, identity, planned, evidence)
        batch.save_label(1, "person", "human-reviewer", "saved note", 0)
        batch.seal()
        export_labels(batch)
    write_json(directory / "batch_source.json", {**source, "verification": receipt})

    rows, provenance = scope.verify_batch(tmp_path, receipt, identity, [], [], {})
    assert rows[0]["note"] == "saved note"
    assert provenance["labels_sha256"] == scope.digest(directory / "batch_labels.csv")
    receipt_path = directory / "batch_label_receipt.json"
    original = json.loads(receipt_path.read_bytes())
    write_json(receipt_path, {**original, "labels_sha256": "invalid"})
    with pytest.raises(ValueError, match="SHA-256"):
        scope.verify_batch(tmp_path, receipt, identity, [], [], {})

    write_json(receipt_path, original)
    export = directory / "batch_labels.csv"
    export.write_bytes(export.read_bytes().replace(b"saved note", b"edited note"))
    with pytest.raises(ValueError, match="provenance"):
        scope.verify_batch(tmp_path, receipt, identity, [], [], {})


def test_track_visibility_excludes_boundary_absences_and_keeps_occlusion_as_proxy():
    stems = [f"{index * 3:05}" for index in range(12)]
    areas = [0, 100, 30, 40, 110, 0, 0, 120, 100, 90, 100, 0]
    row = {**label("v", "person"), "label_source": "confident_audit", "visible_frames": 8}
    track, events = describe_track(row, stems, areas)
    assert track["leading_absence_frames"] == track["trailing_absence_frames"] == 1
    assert track["visible_span_frames"] == 10 and track["span_visibility_fraction"] == 0.8
    assert track["longest_visible_run_frames"] == 4 and track["median_area_px"] == 100
    assert [event["event_type"] for event in events] == [
        "partial_area_dip_proxy", "complete_visibility_gap_proxy",
    ]
    assert events[1]["event_length_frames"] == 2 and events[1]["before_to_after_frame_steps"] == 3
    assert events[1]["before_frame"] == "00012" and events[1]["after_frame"] == "00021"
    with pytest.raises(ValueError, match="frozen evidence"):
        describe_track({**row, "visible_frames": 7}, stems, areas)
