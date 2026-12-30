"""Verify the published MOSEv2 run and prepare the frozen audit inputs."""

import csv
import hashlib
import json
from collections import Counter
from contextlib import closing
from itertools import zip_longest

from scripts.dataset.run_mosev2_full import verify_frozen_run

from .mosev2_clip import CATEGORIES
from .mosev2_full_report import CONFIDENCE_BANDS, connect_read_only, validate_manifests
from .mosev2_study import write_csv, write_json

ARTIFACTS = {
    "calibrated/manifest.csv", "calibrated/manifest.json", "full_processing/training_scope_manifest.csv",
    "full_processing/training_scope_manifest.json", "full_processing/holdout_exclusions.csv",
    "full_processing/review_queue.csv", "full_processing/confident_audit.csv",
}
AUDIT_COUNTS = {"person": 60, "non-person": 60}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return row["video_id"], int(row["object_id"])


def band(score):
    for low, high in CONFIDENCE_BANDS:
        if low <= score < high or (high == 1 and score == high):
            return f"{low:.2f}–{high:.2f}"
    raise ValueError(f"Unexpected confident score {score}")


def verify_inputs(root, committed_report):
    work = root / "full_processing"
    summary = json.loads((work / "summary.json").read_bytes())
    if summary != json.loads((work / "complete.json").read_bytes()) or set(summary["artifacts"]) != ARTIFACTS:
        raise ValueError("The full-run completion and artifact records disagree")
    for path, expected in summary["artifacts"].items():
        if digest(root / path) != expected:
            raise ValueError(f"Published artifact hash changed: {path}")
    published = json.loads((work / "published.json").read_bytes())
    report_digest = summary["report_sha256"]
    # The checked-out Git copy can have CRLF endings on Windows. The published artifact stays byte-exact.
    report_text = committed_report.read_bytes().replace(b"\r\n", b"\n")
    if (hashlib.sha256(report_text).hexdigest() != report_digest or published["report_sha256"] != report_digest
            or digest(work / "MOSEV2_FULL_RESULTS.md") != report_digest):
        raise ValueError("The full-run report differs from the published digest")
    verify_frozen_run(root)
    manifest, _, full_csv, plan, scope = validate_manifests(root)
    objects = manifest["objects"]
    excluded = {row["video_id"] for row in csv_rows(work / "holdout_exclusions.csv")}
    training = json.loads((work / "training_scope_manifest.json").read_bytes())
    if (set(plan["holdout"]) != excluded or len(excluded) != 20
            or sorted(excluded) != training["holdout_excluded"]
            or training["config"] != manifest["config"]
            or training["objects"] != [row for row in objects if row["video_id"] not in excluded]
            or csv_rows(work / "training_scope_manifest.csv") != [
                row for row in full_csv if row["video_id"] not in excluded
            ]):
        raise ValueError("Training-scope exports must exclude exactly the frozen holdout")
    if (len(objects) != summary["all_scopes"]["objects"] or len(scope) != summary["all_scopes"]["videos"]
            or manifest["config"] != summary["config"]):
        raise ValueError("Checkpoint results differ from the published full-run summary")

    frozen = [row for row in objects if row["split"] == "full"]
    by_key = {key(row): row for row in frozen}
    position = {key(row): index for index, row in enumerate(frozen)}
    pool = Counter((row["predicted_category"], band(row["confidence"])) for row in frozen
                   if row["predicted_category"] in CATEGORIES and not row["review_reasons"]
                   and row["verification_status"] == "unreviewed")
    sample = csv_rows(work / "confident_audit.csv")
    if (len({key(row) for row in sample}) != len(sample)
            or Counter(row["predicted_category"] for row in sample) != AUDIT_COUNTS):
        raise ValueError("The frozen audit must contain 60 unique targets per predicted category")
    sampled = Counter((row["predicted_category"], row["audit_confidence_band"]) for row in sample)
    expected_confident = summary["remaining_scope"]["objects"] - summary["review"]["queued_targets"]
    if pool.keys() != sampled.keys() or sum(pool.values()) != expected_confident:
        raise ValueError("The frozen audit strata do not cover the confident population")
    queue = csv_rows(work / "review_queue.csv")
    expected_queue = {key(row) for row in frozen if row["review_required"]}
    if {key(row) for row in queue} != expected_queue or len(queue) != len(expected_queue) or len(queue) != 3971:
        raise ValueError("The published review queue differs from the 3,971 flagged targets")
    for row in sample + queue:
        target = by_key[key(row)]
        if (row["split"] != target["split"] or row["predicted_category"] != target["predicted_category"]
                or float(row["confidence"]) != target["confidence"]
                or row["verification_status"] != target["verification_status"]
                or json.loads(row["review_reasons"]) != target["review_reasons"]
                or json.loads(row["sampled_frames"]) != target["sampled_frames"]
                or row["review_url"] != f"http://127.0.0.1:8765/?item={position[key(row)]}&queue=all"):
            raise ValueError(f"Audit or review row differs from the full manifest: {key(row)}")
    for row in sample:
        category, stratum = row["predicted_category"], row["audit_confidence_band"]
        if (json.loads(row["review_reasons"]) or row["verification_status"] != "unreviewed"
                or band(float(row["confidence"])) != stratum
                or int(row["audit_stratum_population"]) != pool[category, stratum]
                or int(row["audit_stratum_sample"]) != sampled[category, stratum]):
            raise ValueError(f"Unexpected audit stratum for {key(row)}")

    selected = {key(row) for row in sample}
    with closing(connect_read_only(root)) as db:
        db.execute("BEGIN")
        identity = json.loads(db.execute("SELECT value FROM settings WHERE key = 'dataset'").fetchone()[0])
        evidence = {key(row): row["payload"] for row in db.execute("""
            SELECT e.video_id, e.object_id, e.payload FROM evidence e
            JOIN video v ON v.id = e.video_id WHERE v.scope = 'full'
        """) if key(row) in selected}
        development = [dict(row) for row in db.execute("""
            SELECT m.video_id, m.object_id, m.category, m.reviewer, m.note, m.reviewed_at
            FROM manual m JOIN video v ON v.id = m.video_id
            WHERE v.scope = 'development' ORDER BY v.position, m.object_id
        """)]
    snapshot = root / "development_thresholds" / "corrected_development_labels.csv"
    if len(development) != 179 or development != [
        {**row, "object_id": int(row["object_id"])} for row in csv_rows(snapshot)
    ] or set(evidence) != selected:
        raise ValueError("The protected development labels or audit evidence differ from the checkpoint")

    receipt = {
        "report_commit": published["sha"], "report_sha256": summary["report_sha256"],
        "checkpoint_sha256_at_verification": digest(root / "checkpoints.sqlite3"),
        "artifact_sha256": summary["artifacts"], "config": manifest["config"],
        "all_videos": len(scope), "all_targets": len(objects), "protected_development_labels": len(development),
        "excluded_holdout_videos": len(excluded), "confident_population": sum(pool.values()),
        "audit_targets": len(sample), "audit_videos": len({row["video_id"] for row in sample}),
        "uncertain_targets": len(queue),
    }
    return receipt, identity, sample, evidence, queue, by_key


def priority_plan(queue, by_key):
    ranked = {category: [] for category in CATEGORIES}
    for row in queue:
        reasons = set(json.loads(row["review_reasons"]))
        if "frame_disagreement" in reasons:
            tier, cue = 1, "frame disagreement"
        elif reasons & {"single_visible_view", "small_masks"}:
            tier, cue = 2, "limited visual evidence"
        else:
            tier, cue = 3, "low confidence"
        ranked[row["predicted_category"]].append({
            **row, "priority_tier": tier, "priority_cue": cue,
            "distance_from_person_cutoff": abs(by_key[key(row)]["person_score"] - 0.51),
        })
    for rows in ranked.values():
        rows.sort(key=lambda row: (row["priority_tier"], row["distance_from_person_cutoff"], key(row)))
    ordered = (row for pair in zip_longest(ranked["non-person"], ranked["person"]) for row in pair if row is not None)
    return [{"review_rank": index, "batch": (index - 1) // 100 + 1, **row}
            for index, row in enumerate(ordered, 1)]


def save_plan(directory, queue, by_key):
    rows = priority_plan(queue, by_key)
    if rows:
        write_csv(directory / "uncertain_review_plan.csv", list(rows[0]), rows)
    summary = {
        "targets": len(rows), "videos": len({row["video_id"] for row in rows}),
        "by_predicted_category": dict(Counter(row["predicted_category"] for row in rows)),
        "by_category_and_priority": [
            {"predicted_category": category, "priority_tier": tier, "targets": count}
            for (category, tier), count in sorted(Counter(
                (row["predicted_category"], row["priority_tier"]) for row in rows
            ).items())
        ],
        "first_batch": dict(Counter(row["predicted_category"] for row in rows[:100])),
    }
    write_json(directory / "uncertain_review_summary.json", summary)
    return summary
