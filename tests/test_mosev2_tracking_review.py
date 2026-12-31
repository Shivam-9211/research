"""Frozen selection, blind checkpoint recovery, and frame-window regressions."""

from collections import Counter
from contextlib import closing, contextmanager
import io
import json
from queue import Queue
import re
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image
import pytest

from src.mosev2_audit_inputs import csv_rows
from src.mosev2_data import Dataset, Track, View
from src.mosev2_tracking_plan import EVENT_QUOTAS, event_evidence, select_events, select_videos
from src.mosev2_tracking_review import OcclusionReview, TrackingReview, review_server


def fetch(url, data=None):
    with urlopen(url, data=urlencode(data).encode() if data is not None else None, timeout=10) as response:
        return response.read()


@contextmanager
def run_server(directory, kind, dataset=None):
    ready = Queue()

    def serve():
        with closing(kind(directory)) as store, review_server(dataset, store, "reviewer", 0) as server:
            ready.put(server)
            server.serve_forever()

    thread = Thread(target=serve, daemon=True)
    thread.start()
    server = ready.get(timeout=10)
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join(timeout=10)


def test_video_selection_reviews_every_target_and_excludes_holdout():
    person = {"split": "full", "human_label": None, "disposition": "unverified_high_confidence_candidate",
              "predicted_category": "person"}
    first = [{**person, "object_id": oid} for oid in (1, 2)]
    prior = {"split": "full", "object_id": 3, "human_label": "non-person",
             "disposition": "human_confirmed_non_person", "predicted_category": "person"}
    groups = {"eligible": [*first, prior], "holdout": first, "too_few": [first[0], prior]}
    selected = select_videos(groups, {"holdout"})
    assert selected == [{"batch": 1, "videos": [{"video_id": "eligible", "object_ids": [1, 2, 3],
                        "qualifying_unverified_person_candidates": 2, "prior_category_labels": 1}]}]
    assert select_videos(dict(reversed(list(groups.items()))), {"holdout"}) == selected


def test_event_sample_covers_every_stratum_without_reserve_or_repeat():
    size = {"1–3": 2, "4–10": 6, ">10": 15, "2–3": 2, "4+": 5}
    events = [{"video_id": f"v-{group}-{index}", "object_id": "1",
               "first_event_frame": "00001", "last_event_frame": "00002", "event_type": kind,
               "event_length_frames": str(size[band])}
              for group, ((kind, band), quota) in enumerate(EVENT_QUOTAS.items())
              for index in range(quota + 1)]
    excluded = {"v-0-0"}
    sampled = select_events(events, excluded)
    assert Counter((row["event_type"], row["duration_stratum"]) for row in sampled) == EVENT_QUOTAS
    assert len({row["video_id"] for row in sampled}) == len(sampled) == 18
    assert not excluded.intersection(row["video_id"] for row in sampled)
    assert select_events(list(reversed(events)), excluded) == sampled


def test_extent_review_navigation_sealing_and_restart(tmp_path):
    source = {"batch": 1, "targets": 3, "selection_sha256": "test"}
    records = [
        (video, oid, Track(oid, 1, [View("00000.jpg", video + "/00000.jpg", video + "/00000.png", 4)]).as_json())
        for video, oid in (("alpha", 1), ("alpha", 2), ("beta", 1))
    ]
    with closing(TrackingReview(tmp_path, create=True)) as store:
        store.initialize(source, {}, records)

    with run_server(tmp_path, TrackingReview) as base:
        body = fetch(base).decode()
        assert "Video 1 · 0/2" in body and "Video 2 · 0/1" in body
        assert "Object 2 · pending" in body and "Isolated body part" in body
        assert "confidence" not in body and "prior_category" not in body
        token = re.search(r'name="token" value="([^"]+)"', body)[1]
        form = {"token": token, "item": 1, "revision": 0, "label": "isolated_body_part"}
        with pytest.raises(HTTPError) as premature:
            fetch(base + "finalize", {**form, "confirm": "yes"})
        assert premature.value.code == 400
        assert b"Object 2" in fetch(base + "label", form)

    with closing(TrackingReview(tmp_path, create=True)) as store:
        store.initialize(source, {}, records)
        assert store.next_pending() == 2
        with pytest.raises(ValueError, match="frozen selection"):
            store.initialize(source, {}, list(reversed(records)))

    with run_server(tmp_path, TrackingReview) as base:
        body = fetch(base + "?item=1").decode()
        assert "Saved label: <strong>Isolated body part" in body
        token = re.search(r'name="token" value="([^"]+)"', body)[1]
        stale = {"token": token, "item": 1, "label": "partially_visible_person", "revision": 0}
        with pytest.raises(HTTPError) as conflict:
            fetch(base + "label", stale)
        assert conflict.value.code == 400
        fetch(base + "label", {**stale, "revision": 1})
        fetch(base + "label", {**stale, "item": 2, "label": "non_person"})
        fetch(base + "label", {**stale, "item": 3, "label": "whole_person"})
        assert b"3 of 3 objects saved" in fetch(base)
        assert b"Finalized" in fetch(base + "finalize", {**stale, "confirm": "yes"})
        with pytest.raises(HTTPError) as sealed:
            fetch(base + "label", {**stale, "revision": 2})
        assert sealed.value.code == 400
    rows = csv_rows(tmp_path / "labels.csv")
    assert [row["human_label"] for row in rows] == ["partially_visible_person", "non_person", "whole_person"]
    assert rows[0]["revision"] == "2"


def test_occlusion_review_shows_consecutive_frames_and_keeps_event_labels_separate(tmp_path):
    train = tmp_path / "train"
    rgb, masks = train / "JPEGImages" / "v", train / "Annotations" / "v"
    rgb.mkdir(parents=True)
    masks.mkdir(parents=True)
    frames = [f"{i * 2:05d}" for i in range(14)]
    for i, frame in enumerate(frames):
        Image.new("RGB", (32, 24), "blue").save(rgb / (frame + ".jpg"))
        Image.new("L", (32, 24), 0 if 3 <= i <= 10 else 1).save(masks / (frame + ".png"))
    (train / "meta.json").write_text(json.dumps({"videos": {"v": {"length": 14, "objects": [1]}}}))
    dataset = Dataset(train)
    event = {"video_id": "v", "before_frame": "00004", "first_event_frame": "00006",
             "last_event_frame": "00020", "after_frame": "00022", "event_length_frames": "8"}
    window = event_evidence(dataset, event)
    assert window["frames"] == [frame + ".jpg" for frame in frames]
    assert (window["start"], window["end"]) == (3, 10)
    directory = tmp_path / "occlusion"
    with closing(OcclusionReview(directory, create=True)) as store:
        store.initialize({"targets": 1}, dataset.identity, [("v", 1, json.dumps(window))])
    with run_server(directory, OcclusionReview, dataset) as base:
        body = fetch(base).decode()
        assert "Before · 00004.jpg" in body and "During · 00006.jpg" in body
        assert "complete_visibility_gap_proxy" not in body and "Annotation gap or mask error" in body
        assert "After · 00022.jpg" in fetch(base + "?page=1").decode()
        for index in (2, 3, 11):
            with Image.open(io.BytesIO(fetch(base + f"view?item=1&frame={index}"))) as picture:
                assert picture.size == (1200, 380)
        token = re.search(r'name="token" value="([^"]+)"', body)[1]
        form = {"token": token, "item": 1, "label": "annotation_gap_or_mask_error", "revision": 0}
        fetch(base + "label", form)
        fetch(base + "finalize", {**form, "confirm": "yes"})
    row, = csv_rows(directory / "labels.csv")
    assert (row["first_event_frame"], row["last_event_frame"]) == ("00006", "00020")
    assert row["human_label"] == "annotation_gap_or_mask_error"
