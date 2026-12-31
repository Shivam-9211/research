"""Sealed-review verification, interpretation, and RGB transfer regressions."""

from contextlib import closing
from zipfile import ZipFile

import pytest

from src.mosev2_diagnostic_bundle import digest, pack, unpack
from src.mosev2_tracking_results import adjudicated_events, verify_seal, with_extent
from src.mosev2_tracking_review import TrackingReview


def test_verification_uses_read_only_seal_and_detects_export_tampering(tmp_path):
    expected = [("v", 1, "{}")]
    source = {"kind": "extent", "batch": 1, "targets": 1, "selection_sha256": "test"}
    with closing(TrackingReview(tmp_path, create=True)) as store:
        store.initialize(source, {}, expected)
        store.save_label(1, "whole_person", "review-id", "confirmed extent", 0)
        store.seal()
        store.export()
    labels = tmp_path / "labels.csv"
    database = tmp_path / "review.sqlite3"
    before = digest(database), digest(labels)
    with closing(TrackingReview(tmp_path, read_only=True)) as store:
        rows, provenance = verify_seal(store, source, {}, expected)
    assert (digest(database), digest(labels)) == before
    assert provenance["labels_sha256"] == before[1] and len(provenance["checkpoint_logical_sql_sha256"]) == 64
    assert rows[0]["reviewer"] == "review-id" and rows[0]["revision"] == 1
    labels.write_bytes(labels.read_bytes().replace(b"confirmed extent", b"edited note"))
    with closing(TrackingReview(tmp_path, read_only=True)) as store:
        with pytest.raises(ValueError, match="CSV or SHA-256"):
            verify_seal(store, source, {}, expected)


def test_extent_updates_eligibility_without_replacing_prior_category():
    rows = [{"video_id": "v", "object_id": index, "split": "full", "human_label": label,
             "person_track_eligible": label == "person"} for index, label in enumerate(
                 ("person", None, "person", "non-person"), 1)]
    labels = [{"video_id": "v", "object_id": index, "human_label": extent, "reviewer": "human"}
              for index, extent in ((1, "isolated_body_part"), (2, "whole_person"), (4, "whole_person"))]
    merged = with_extent(rows, labels)
    assert [row["human_label"] for row in merged] == [row["human_label"] for row in rows]
    assert [row["person_track_eligible"] for row in merged] == [False, True, True, False]
    assert merged[0]["extent_label"] == "isolated_body_part"
    assert merged[1]["extent_reviewer"] == "human"
    assert merged[3]["extent_category_conflict"]


def test_event_exclusions_preserve_human_decisions_and_assisted_provenance():
    votes = [
        ("3sjgaexp", "complete_occlusion"), ("v1", "complete_occlusion"), ("v2", "partial_occlusion"),
        ("v3", "unclear"), ("v4", "exit_reentry"), ("v5", "annotation_gap_or_mask_error"),
    ]
    proxies = [{"video_id": video, "object_id": "1", "first_event_frame": "00062", "last_event_frame": "00062"}
               for video, _ in votes]
    labels = [{**proxy, "human_label": vote} for proxy, (_, vote) in zip(proxies, votes, strict=True)]
    events = adjudicated_events(proxies, labels)
    assert [e["human_label"] for e in events] == [vote for _, vote in votes]
    assert [e["include_in_confirmed_occlusion_metrics"] for e in events] == [False, True, True, False, False, False]
    assert events[0]["metrics_exclusion_reason"].startswith("Sealed note")
    assert all(not e["independent_human_annotation"] for e in events)


def test_transfer_is_deterministic_and_rejects_unlisted_members(tmp_path):
    source = tmp_path / "rgb" / "clip"
    source.mkdir(parents=True)
    (source / "00002.jpg").write_bytes(b"test jpeg contents")
    clips = [{"video_id": "clip", "frames": ["00002.jpg"], "unused_note": "private"}]
    archive = tmp_path / "diagnostic.zip"
    receipt = pack(archive, source.parent, clips)
    assert pack(archive, source.parent, clips) == receipt
    dest = tmp_path / "run"
    manifest = unpack(archive, dest, receipt["sha256"])
    assert manifest["clips"] == [{"video_id": "clip", "frames": ["00002.jpg"]}]
    assert (dest / "frames" / "clip" / "00002.jpg").read_bytes() == b"test jpeg contents"
    assert unpack(archive, dest, receipt["sha256"]) == manifest
    with ZipFile(archive, "a") as handle:
        handle.writestr("../extra.png", b"not allowed")
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(archive, dest, receipt["sha256"])
    with pytest.raises(ValueError, match="Unexpected files"):
        unpack(archive, tmp_path / "new", digest(archive))
    assert not (tmp_path / "extra.png").exists()
