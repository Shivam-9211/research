"""Validate a completed calibrated MOSEv2 run and export its review workload."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from .mosev2_clip import CATEGORIES, summarize
from .mosev2_data import Dataset, Track
from .mosev2_study import atomic_output, write_csv, write_json

AUDIT_SEED = 20261230
AUDIT_PER_BAND = 20
CONFIDENCE_BANDS = ((0.85, 0.90), (0.90, 0.95), (0.95, 1.00))
RUN = "calibrated"


def connect_read_only(root):
    path = (root / "checkpoints.sqlite3").resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def status(root):
    with closing(connect_read_only(root)) as db:
        videos = db.execute("""
            SELECT count(*) AS expected_videos, sum(v.scanned) AS scanned_videos,
                   count(c.video_id) AS videos
            FROM video v LEFT JOIN completed c ON c.run = ? AND c.video_id = v.id
            WHERE v.scope = 'full'
        """, (RUN,)).fetchone()
        targets = db.execute("""
            SELECT count(*) AS objects,
                   sum(json_extract(p.payload, '$.predicted_category') = 'person') AS person_candidates,
                   sum(json_extract(p.payload, '$.predicted_category') = 'non-person') AS non_person_candidates,
                   sum(json_extract(p.payload, '$.predicted_category') IS NULL) AS abstentions,
                   sum(json_extract(p.payload, '$.predicted_category') IS NOT NULL AND
                       json_array_length(p.payload, '$.review_reasons') > 0) AS uncertain_objects,
                   sum(m.category IS NULL AND json_array_length(p.payload, '$.review_reasons') > 0) AS review_queue
            FROM prediction p JOIN video v ON v.id = p.video_id
            JOIN completed c ON c.run = p.run AND c.video_id = p.video_id
            LEFT JOIN manual m ON m.video_id = p.video_id AND m.object_id = p.object_id
            WHERE p.run = ? AND v.scope = 'full'
        """, (RUN,)).fetchone()
    return {key: value or 0 for key, value in {**dict(videos), **dict(targets)}.items()}


def validate_manifests(root):
    manifest = json.loads((root / RUN / "manifest.json").read_bytes())
    with (root / RUN / "manifest.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Expected unique columns in the calibrated manifest")
        csv_rows = list(reader)
    objects = manifest["objects"]
    if not objects or len(objects) != len(csv_rows) or manifest["run"] != RUN:
        raise ValueError("Calibrated JSON and CSV manifests have different membership")
    with closing(connect_read_only(root)) as db:
        db.execute("BEGIN")
        if (db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                or db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Checkpoint integrity checks failed")
        settings = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM settings")}
        config = json.loads(db.execute("SELECT config FROM run WHERE name = ?", (RUN,)).fetchone()[0])
        if config != manifest["config"]:
            raise ValueError("Manifest configuration differs from the checkpoint")
        scope = dict(db.execute("SELECT id, scope FROM video"))
        if set(scope.values()) - {"development", "holdout", "full"}:
            raise ValueError("Unexpected dataset split in the checkpoint")
        complete = {row[0] for row in db.execute("SELECT video_id FROM completed WHERE run = ?", (RUN,))}
        if complete != set(scope):
            raise ValueError(f"Classification is incomplete for {len(set(scope) - complete)} videos")
        entries = db.execute("""
            SELECT e.video_id, e.object_id, e.payload AS evidence, p.payload AS prediction, m.category
            FROM video v JOIN evidence e ON v.id = e.video_id
            LEFT JOIN prediction p ON p.video_id = e.video_id AND p.object_id = e.object_id AND p.run = ?
            LEFT JOIN manual m ON m.video_id = e.video_id AND m.object_id = e.object_id
            ORDER BY v.position, e.object_id
        """, (RUN,)).fetchall()
        holdout_labels = [dict(row) for row in db.execute("""
            SELECT m.video_id, m.object_id, m.category, m.reviewer, m.note, m.reviewed_at
            FROM manual m JOIN video v ON v.id = m.video_id
            WHERE v.scope = 'holdout' ORDER BY v.position, m.object_id
        """)]

    plan = json.loads((root / "pilot_split.json").read_bytes())
    for split in ("development", "holdout"):
        if len(set(plan[split])) != len(plan[split]) or set(plan[split]) != {v for v in scope if scope[v] == split}:
            raise ValueError(f"Frozen {split} membership differs from the checkpoint")
    with (root / "holdout_targets.csv").open(newline="", encoding="utf-8-sig") as file:
        labels = [{**row, "object_id": int(row["object_id"])} for row in csv.DictReader(file)]
    if holdout_labels != labels:
        raise ValueError("Holdout labels or provenance differ from the sealed CSV")
    identity = settings["dataset"]
    dataset = Dataset(*(Path(identity[name]) for name in ("train_dir", "metadata", "images", "masks")))
    if dataset.identity != identity or set(dataset.videos) != set(scope):
        raise ValueError("Training metadata differs from the prepared dataset")
    expected = {(video, object_id) for video in scope for object_id in dataset.object_frames(video)}
    keys = [(row["video_id"], row["object_id"]) for row in objects]
    checkpoint_keys = [(row["video_id"], row["object_id"]) for row in entries]
    if len(keys) != len(set(keys)) or set(keys) != expected or keys != checkpoint_keys:
        raise ValueError("Manifest targets differ from the checkpoint or training metadata")
    for obj, csv_row, entry in zip(objects, csv_rows, entries):
        if set(obj) != set(csv_row) or entry["prediction"] is None:
            raise ValueError(f"Missing calibrated fields for {obj['video_id']}/{obj['object_id']}")
        for field, value in obj.items():
            expected_csv = json.loads(csv_row[field]) if isinstance(value, list) else csv_row[field]
            expected_json = value if isinstance(value, list) else (str(value) if value is not None else "")
            if expected_csv != expected_json:
                raise ValueError(f"CSV and JSON disagree for {obj['video_id']}/{obj['object_id']} {field}")
        track = Track.from_json(entry["evidence"])
        pred = json.loads(entry["prediction"])
        if summarize(pred["frame_scores"], track.views, config["confidence_threshold"],
                     person_threshold=config["person_threshold"]) != pred:
            raise ValueError(f"Invalid saved scores for {obj['video_id']}/{obj['object_id']}")
        manual = entry["category"]
        reasons = pred["review_reasons"]
        if manual is None:
            verification = "needs_review" if reasons else "unreviewed"
        else:
            verification = "verified" if manual in CATEGORIES else "unresolvable"
        expected_row = {
            "video_id": entry["video_id"], "object_id": entry["object_id"],
            "split": scope[entry["video_id"]], "predicted_category": pred["predicted_category"],
            "confidence": pred["confidence"], "verification_status": verification,
            "verified_category": manual if manual in CATEGORIES else None,
            "review_required": manual is None and bool(reasons), "review_reasons": reasons,
            "person_score": pred["person_score"], "visible_frames": track.visible_frames,
            "sampled_frames": [view.frame for view in track.views],
        }
        if obj != expected_row:
            raise ValueError(f"Manifest differs from the checkpoint for {obj['video_id']}/{obj['object_id']}")
    return manifest, fields, csv_rows, plan, scope


def sample_confident(rows):
    """Draw a repeatable sample within category and confidence strata."""
    strata = defaultdict(list)
    for row in rows:
        if row["predicted_category"] not in CATEGORIES or row["review_reasons"] or row["verification_status"] != "unreviewed":
            continue
        for index, (low, high) in enumerate(CONFIDENCE_BANDS):
            confidence = row["confidence"]
            if low <= confidence < high or (high == 1 and confidence == high):
                strata[row["predicted_category"], index].append(row)
                break
    rng = random.Random(AUDIT_SEED)
    sample = []
    for category in CATEGORIES:
        chosen = []
        remaining = []
        for index in range(len(CONFIDENCE_BANDS)):
            candidates = strata[category, index]
            pool = rng.sample(candidates, len(candidates))
            for position, row in enumerate(pool):
                (chosen if position < AUDIT_PER_BAND else remaining).append((index, row))
        goal = AUDIT_PER_BAND * len(CONFIDENCE_BANDS)
        chosen.extend(rng.sample(remaining, min(goal - len(chosen), len(remaining))))
        allocations = Counter(index for index, _ in chosen)
        for index, row in chosen:
            low, high = CONFIDENCE_BANDS[index]
            sample.append({
                **row, "audit_confidence_band": f"{low:.2f}–{high:.2f}",
                "audit_stratum_population": len(strata[category, index]),
                "audit_stratum_sample": allocations[index],
            })
    return sample


def counts(rows, videos):
    labels = Counter(row["predicted_category"] for row in rows)
    return {
        "videos": videos, "objects": len(rows),
        "person_candidates": labels["person"], "non_person_candidates": labels["non-person"],
        "abstentions": labels[None],
        "uncertain_objects": sum(row["predicted_category"] is not None and bool(row["review_reasons"]) for row in rows),
        "model_flags": sum(bool(row["review_reasons"]) for row in rows),
        "human_verified": sum(row["verification_status"] == "verified" for row in rows),
        "human_unresolvable": sum(row["verification_status"] == "unresolvable" for row in rows),
    }


def timing(work):
    events = [json.loads(line) for line in (work / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [row for row in events if row["phase"] == "classification_start"]
    exits = [row for row in events if row["phase"] == "classification_exit"]
    if not starts or not exits or exits[-1]["exit_code"] != 0:
        raise ValueError("A successful classification attempt is required to publish results")
    return {
        "first_started_utc": starts[0]["utc"], "classification_finished_utc": exits[-1]["utc"],
        "elapsed_wall_seconds": (datetime.fromisoformat(exits[-1]["utc"]) -
                                 datetime.fromisoformat(starts[0]["utc"])).total_seconds(),
        "timed_attempt_seconds": sum(row["elapsed_seconds"] for row in exits),
        "classification_attempts": len(starts),
        "processing_errors": sum(row["exit_code"] not in (0, 130) for row in exits),
        "interrupted_attempts": len(starts) - len(exits) + sum(row["exit_code"] == 130 for row in exits),
        "worker_errors": sum(row["phase"] == "worker_error" for row in events),
    }


def write_markdown_report(path, summary):
    clock = summary["timing"]
    review = summary["review"]
    with atomic_output(path) as report:
        report.write("# MOSEv2 calibrated full-training classification\n\n")
        report.write("The run used OpenAI CLIP ViT-B/32 on CPU with the frozen person cutoff of 0.51 "
                     "and review confidence cutoff of 0.85. The complete prediction archive "
                     "includes both completed pilot splits for provenance.\n\n")
        report.write("| Scope | Videos | Targets | Person candidates | Non-person candidates | "
                     "Uncertain predictions | Abstentions |\n"
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for label, key in (
            ("Newly processed videos", "remaining_scope"),
            ("Training-scope export", "training_scope"),
            ("All predictions, including evaluation holdout", "all_scopes"),
        ):
            row = summary[key]
            report.write(f"| {label} | {row['videos']:,} | {row['objects']:,} | "
                         f"{row['person_candidates']:,} | {row['non_person_candidates']:,} | "
                         f"{row['uncertain_objects']:,} | {row['abstentions']:,} |\n")
        report.write("\nUncertain predictions are included in the candidate counts. Abstentions have no category.\n\n")
        report.write(f"Classification started at {clock['first_started_utc']} and completed at "
                     f"{clock['classification_finished_utc']}. Wall time was {clock['elapsed_wall_seconds'] / 3600:.2f} "
                     f"hours including interruptions. Recorded attempts with an exit measured "
                     f"{clock['timed_attempt_seconds'] / 3600:.2f} hours. The log recorded "
                     f"{clock['processing_errors']} failed classification attempts, "
                     f"{clock['interrupted_attempts']} interruptions and {clock['worker_errors']} worker errors. "
                     "All expected targets were present at final verification.\n\n")
        report.write(f"The unlabeled review queue contains {review['queued_targets']:,} targets across "
                     f"{review['queued_videos']:,} videos ({review['queued_fraction']:.1%} of newly processed targets). "
                     f"The confident audit contains {review['audit_targets']:,} targets across "
                     f"{review['audit_videos']:,} videos using seed {review['audit_seed']}. "
                     f"The combined workload is {review['total_review_targets']:,} targets. "
                     "Counts measure queued objects. Review time and final classification quality require human review.\n\n")
        for category in CATEGORIES:
            report.write(f"- Confident {category} audit targets: {review['audit_by_category'].get(category, 0):,}\n")
        report.write(f"\nThe training-scope manifests exclude all {summary['excluded_holdout_videos']} holdout videos. "
                     "Their verification statuses describe saved human labels and model review triage. "
                     "Training remains a separate research stage.\n\n")
        report.write("Local artifacts under results/mosev2_person follow the "
                     "[full-run operating guide](docs/MOSEV2_PERSON_FILTER.md#process-the-remaining-training-videos).\n\n")
        report.write("| Artifact | SHA-256 |\n| --- | --- |\n")
        for file, digest in summary["artifacts"].items():
            report.write(f"| {file} | {digest} |\n")


def build_outputs(root, work):
    manifest, fields, csv_rows, plan, scope = validate_manifests(root)
    all_rows = manifest["objects"]
    excluded = set(plan["holdout"])
    training = []
    training_csv = []
    remaining = []
    for row, csv_row in zip(all_rows, csv_rows):
        if row["video_id"] not in excluded:
            training.append(row)
            training_csv.append(csv_row)
        if row["split"] == "full":
            remaining.append({
                **row,
                "review_url": f"http://127.0.0.1:8765/?item={len(remaining)}&queue=all",
            })
    if any(row["split"] == "holdout" for row in training):
        raise ValueError("Holdout rows reached the training-scope export")
    queue = [row for row in remaining if row["review_required"]]
    audit = sample_confident(remaining)
    clock = timing(work)
    write_csv(work / "training_scope_manifest.csv", fields, training_csv)
    write_json(work / "training_scope_manifest.json", {**manifest, "objects": training,
                                                       "holdout_excluded": sorted(excluded)})
    write_csv(work / "holdout_exclusions.csv", ["video_id"],
              ({"video_id": video} for video in plan["holdout"]))
    queue_fields = ["video_id", "object_id", "split", "predicted_category", "confidence", "verification_status",
                    "review_reasons", "sampled_frames", "review_url"]
    for path, rows, extra in (
        ("review_queue.csv", queue, []),
        ("confident_audit.csv", audit, ["audit_confidence_band", "audit_stratum_population", "audit_stratum_sample"]),
    ):
        columns = queue_fields + extra
        write_csv(work / path, columns, (
            {key: json.dumps(row[key]) if isinstance(row[key], list) else row[key] for key in columns} for row in rows
        ))
    summary = {
        "run": RUN, "config": manifest["config"], "timing": clock,
        "all_scopes": counts(all_rows, len(scope)),
        "remaining_scope": counts(remaining, sum(split == "full" for split in scope.values())),
        "training_scope": counts(training, len(scope) - len(excluded)),
        "excluded_holdout_videos": len(excluded),
        "review": {
            "queued_targets": len(queue), "queued_videos": len({row["video_id"] for row in queue}),
            "queued_fraction": len(queue) / len(remaining) if remaining else 0,
            "audit_seed": AUDIT_SEED, "audit_targets": len(audit),
            "audit_by_category": dict(Counter(row["predicted_category"] for row in audit)),
            "audit_videos": len({row["video_id"] for row in audit}),
            "total_review_targets": len(queue) + len(audit),
        },
    }
    artifact_paths = [
        root / RUN / "manifest.csv", root / RUN / "manifest.json",
        *(work / name for name in ("training_scope_manifest.csv", "training_scope_manifest.json",
                                   "holdout_exclusions.csv", "review_queue.csv", "confident_audit.csv")),
    ]
    summary["artifacts"] = {
        file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest() for file in artifact_paths
    }
    report = work / "MOSEV2_FULL_RESULTS.md"
    write_markdown_report(report, summary)
    summary["report_sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    write_json(work / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--status", action="store_true", help="Show committed progress without exporting")
    args = parser.parse_args()
    report = status(args.output) if args.status else build_outputs(args.output, args.output / "full_processing")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
