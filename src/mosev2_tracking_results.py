"""Verify sealed tracking reviews and prepare the diagnostic MOSEv2 transfer."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

from PIL import Image

from .mosev2_audit_inputs import csv_rows, digest, key
from .mosev2_data import Dataset, read_mask
from .mosev2_diagnostic_bundle import pack
from .mosev2_person_scope import export_rows
from .mosev2_study import write_json
from .mosev2_tracking_plan import STAGE_DIR, event_id, prepare_plan, timeline
from .mosev2_tracking_review import OcclusionReview, TrackingReview, review_directory

RESULTS_DIR = "verified_results"
PERSON_EXTENTS = {"whole_person", "partially_visible_person"}
OCCLUSION_METHOD = "AI-assisted visual interpretation followed by human decisions"
AMBIGUOUS_COMPLETE = "3sjgaexp/1/00062/00062"
# These short windows were visually screened using the original RGB and overlays.
CLIPS = (
    ("b6w8eb8d", 0, (1, 2), "Two co-visible whole-person references playing football", None),
    ("cftszh8m", 0, (1, 2), "Pedestrians with a reviewed partial occlusion during passing traffic",
     "cftszh8m/1/00005/00010"),
    ("83y40rzo", 24, (1,), "Distant reference before and after a reviewed complete occlusion",
     "83y40rzo/1/00030/00038"),
)


def parse_review_time(value):
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("Review times must identify a timezone")
    return moment


def verify_seal(store, source, identity, targets):
    store.db.execute("BEGIN")
    if (store.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or store.db.execute("PRAGMA foreign_key_check").fetchone() is not None):
        raise ValueError(f"Invalid {store.kind} SQLite checkpoint")
    sealed = store.metadata("sealed_at")
    if not sealed or store.progress() != {"total": len(targets), "labeled": len(targets), "sealed_at": sealed}:
        raise ValueError(f"Incomplete or unsealed {store.kind} checkpoint")
    expected = [(item, video, obj, evidence) for item, (video, obj, evidence) in enumerate(targets, 1)]
    saved = [tuple(row) for row in store.db.execute("SELECT * FROM target ORDER BY item")]
    if (store.metadata("source") != source or store.metadata("dataset") != identity or saved != expected):
        raise ValueError(f"Saved {store.kind} membership or evidence differs from the frozen selection")
    seal_time = parse_review_time(sealed)
    rows = store.finalized_rows()
    for row in rows:
        if (row["human_label"] not in store.categories or not row["reviewer"].strip()
                or parse_review_time(row["reviewed_at"]) > seal_time or row["revision"] < 1):
            raise ValueError(f"Invalid {store.kind} human provenance for item {row['item']}")
    labels = store.directory / "labels.csv"
    receipt = store.directory / "label_receipt.json"
    sha = digest(labels)
    expected_receipt = {**source, "sealed_at": sealed, "labels_sha256": sha}
    if (csv_rows(labels) != [{field: str(value) for field, value in row.items()} for row in rows]
            or json.loads(receipt.read_bytes()) != expected_receipt or digest(labels) != sha):
        raise ValueError(f"Exported {store.kind} CSV or SHA-256 receipt differs from the sealed checkpoint")
    checkpoint = ("\n".join(store.db.iterdump()) + "\n").encode("utf-8")
    return rows, {
        **expected_receipt, "label_receipt_sha256": digest(receipt),
        "checkpoint_logical_sql_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "reviewer_ids": sorted({row["reviewer"] for row in rows}),
        "final_revisions": dict(sorted(Counter(row["revision"] for row in rows).items())),
        "counts": {label: sum(row["human_label"] == label for row in rows) for label in store.categories},
    }


def with_extent(rows, reviewed):
    """Retain the earlier category layer and add new human extent evidence."""
    by_key = {key(row): row for row in reviewed}
    if (len(by_key) != len(reviewed)
            or not by_key.keys() <= {key(row) for row in rows if row["split"] == "full"}):
        raise ValueError("Extent decisions must map to distinct holdout-free scope objects")
    merged = []
    for row in rows:
        decision = by_key.get(key(row), {})
        extent = decision.get("human_label")
        prior_eligible = row["person_track_eligible"]
        conflict = ((row["human_label"] == "non-person" and extent in PERSON_EXTENTS)
                    or (row["human_label"] == "person" and extent == "non_person"))
        eligible = (extent in PERSON_EXTENTS if extent is not None else prior_eligible) and not conflict
        merged.append({
            **row, "prior_category_person_track_eligible": prior_eligible, "person_track_eligible": eligible,
            "extent_label": extent, "extent_category_conflict": conflict,
            "extent_source": "extent_batch_01" if decision else None,
            "extent_item": decision.get("item"), "extent_reviewer": decision.get("reviewer"),
            "extent_note": decision.get("note"), "extent_reviewed_at": decision.get("reviewed_at"),
            "extent_revision": decision.get("revision"),
        })
    return merged


def adjudicated_events(proxies, labels):
    events = []
    for proxy, label in zip(proxies, labels, strict=True):
        if (key(proxy) != key(label) or proxy["first_event_frame"] != label["first_event_frame"]
                or proxy["last_event_frame"] != label["last_event_frame"]):
            raise ValueError("The event decision does not match its frozen reviewed interval")
        identifier = event_id(proxy)
        category = label["human_label"]
        if identifier == AMBIGUOUS_COMPLETE and category == "complete_occlusion":
            exclusion = "Sealed note explicitly cannot distinguish occlusion from mask error"
        elif category not in {"partial_occlusion", "complete_occlusion"}:
            exclusion = "Sealed decision falls outside confirmed occlusion categories"
        else:
            exclusion = None
        events.append({
            **proxy, **label, "event_id": identifier, "review_method": OCCLUSION_METHOD,
            "independent_human_annotation": False, "include_in_confirmed_occlusion_metrics": exclusion is None,
            "metrics_exclusion_reason": exclusion,
        })
    return events


def diagnostic_clips(dataset, rows, events, excluded):
    by_key = {key(row): row for row in rows}
    event_index = {row["event_id"]: row for row in events if row["include_in_confirmed_occlusion_metrics"]}
    clips = []
    for video, start, objects, purpose, reviewed_event in CLIPS:
        if video in excluded or any(not by_key[video, oid]["person_track_eligible"] for oid in objects):
            raise ValueError(f"Diagnostic clip is not in verified tracking scope: {video}")
        frames = timeline(dataset, video)[start:start + 24]
        if len(frames) != 24:
            raise ValueError(f"Missing diagnostic frames for {video}")
        if reviewed_event:
            event = event_index[reviewed_event]
            stems = {Path(frame).stem for frame in frames}
            if (event["video_id"] != video or event["object_id"] not in objects
                    or not {event[field] for field in ("before_frame", "first_event_frame",
                                                       "last_event_frame", "after_frame")} <= stems):
                raise ValueError(f"Diagnostic clip does not cover the verified event: {reviewed_event}")
        visible = Counter()
        for frame in frames:
            with Image.open(dataset.images / video / frame) as rgb:
                rgb.load()
                mask = read_mask(dataset.masks / video / (Path(frame).stem + ".png"))
                if mask.shape != (rgb.height, rgb.width):
                    raise ValueError(f"Diagnostic RGB and mask dimensions differ for {video}/{frame}")
                concurrent = sum(bool((mask == oid).any()) for oid in objects)
            if frame == frames[0] and concurrent != len(objects):
                raise ValueError(f"Diagnostic references need to be visible on the first frame: {video}")
            visible[concurrent] += 1
        clips.append({
            "video_id": video, "start_ordinal_in_original_video": start, "frames": frames,
            "reference_object_ids": list(objects), "reference_visibility_histogram": dict(sorted(visible.items())),
            "purpose": purpose, "reviewed_event_id": reviewed_event,
        })
    return clips


def build(root):
    plan, evidence, windows = prepare_plan(root)
    stage = root / STAGE_DIR
    selected = stage / "selection.json"
    if json.loads(selected.read_bytes()) != plan:
        raise ValueError("The saved tracking selection differs from the verified source plan")
    sha = digest(selected)
    identity = plan["dataset"]
    first = plan["video_batches"][0]["videos"]
    extent_targets = [(row["video_id"], oid, evidence[row["video_id"], oid])
                      for row in first for oid in row["object_ids"]]
    event_targets = [(row["video_id"], int(row["object_id"]), json.dumps(window))
                     for row, window in zip(plan["occlusion_sample"], windows, strict=True)]
    sources = {"selection_sha256": sha}
    with closing(TrackingReview(review_directory(stage, "extent"), read_only=True)) as store:
        extent, extent_provenance = verify_seal(
            store, {**sources, "kind": "extent", "batch": 1, "targets": len(extent_targets)}, identity, extent_targets,
        )
    with closing(OcclusionReview(review_directory(stage, "occlusion"), read_only=True)) as store:
        labels, event_provenance = verify_seal(
            store, {**sources, "kind": "occlusion", "targets": len(event_targets)}, identity, event_targets,
        )
    event_provenance.update(review_method=OCCLUSION_METHOD, independent_human_annotation=False)
    events = adjudicated_events(plan["occlusion_sample"], labels)
    confirmed = [row for row in events if row["include_in_confirmed_occlusion_metrics"]]
    excluded = {row["video_id"] for row in plan["future_tracking_evaluation_reserve"]}
    holdout = set(plan["independent_classification_holdout"])
    if len(excluded) != 8 or len(holdout) != 20 or excluded & holdout:
        raise ValueError("Tracking reserve or classification holdout differs from the frozen plan")
    base = json.loads((root / "verified_person_scope" / "person_training_scope.json").read_bytes())
    merged = with_extent(base["objects"], extent)
    tracks = [row for row in merged if row["person_track_eligible"] and row["video_id"] not in excluded]
    dataset = Dataset(*(Path(identity[name]) for name in ("train_dir", "metadata", "images", "masks")))
    clips = diagnostic_clips(dataset, tracks, events, excluded | holdout)
    output = stage / RESULTS_DIR
    sha_inputs = {**plan["source_sha256"], "selection.json": sha,
                  "extent_batch_01/labels.csv": extent_provenance["labels_sha256"],
                  "occlusion/labels.csv": event_provenance["labels_sha256"]}
    manifests = {
        "person_training_scope_with_extent": {**base, "objects": merged, "tracking_input_sha256": sha_inputs,
                                              "future_tracking_evaluation_reserve": sorted(excluded)},
        "person_track_manifest": {
            "tracks": tracks, "input_sha256": sha_inputs, "classification_holdout_excluded": sorted(holdout),
            "tracking_evaluation_reserve_excluded": sorted(excluded),
        },
        "occlusion_event_manifest": {"events": events, "provenance": event_provenance},
        "confirmed_occlusion_events": {"events": confirmed, "provenance": event_provenance},
        "diagnostic_clips": {"clips": clips, "input_sha256": sha_inputs},
    }
    written = []
    for name, data in manifests.items():
        path = output / f"{name}.json"
        write_json(path, data)
        written.append(path)
        if name != "diagnostic_clips":
            records = next(data[field] for field in ("objects", "tracks", "events") if field in data)
            if records:
                written.append(export_rows(output, name, records))
    transfer = pack(output / "mosev2_diagnostic_rgb.zip", dataset.images, clips)
    summary = {
        "extent_review": extent_provenance, "occlusion_review": event_provenance,
        "confirmed_occlusion_counts": dict(Counter(row["human_label"] for row in confirmed)),
        "person_scope": {
            "objects": len(merged),
            "eligible_before_dedicated_reserve_exclusion": sum(row["person_track_eligible"] for row in merged),
            "eligible_after_dedicated_reserve_exclusion": len(tracks),
            "eligible_videos_after_reserve_exclusion": len({row["video_id"] for row in tracks}),
            "newly_eligible": sum(row["person_track_eligible"] and not row["prior_category_person_track_eligible"]
                                 for row in merged),
            "removed_from_eligibility": sum(not row["person_track_eligible"] and row["prior_category_person_track_eligible"]
                                            for row in merged),
            "excluded_tracking_reserve_videos": len(excluded), "excluded_classification_holdout_videos": len(holdout),
        },
        "transfer": transfer, "input_sha256": sha_inputs,
        "output_sha256": {path.name: digest(path) for path in written},
    }
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args.output.resolve()), indent=2))
        return 0
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 tracking results: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
