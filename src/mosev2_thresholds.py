"""Compare person and review thresholds using only saved MOSEv2 development scores."""

import argparse
import csv
import hashlib
import io
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from .mosev2_clip import CATEGORIES, summarize
from .mosev2_data import Track
from .mosev2_study import LABELS, ratio, write_csv, write_json

BASELINE_PERSON = 0.50
MIN_PRECISION = 0.50
LABEL_FIELDS = ("video_id", "object_id", "category", "reviewer", "note", "reviewed_at")


@dataclass(frozen=True)
class Target:
    category: str
    track: Track
    scores: list[float]


def read_development(study_dir):
    """Read the labeled baseline from one SQLite snapshot without opening a write connection."""
    path = (study_dir / "checkpoints.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        videos = [row["id"] for row in db.execute("""
            SELECT v.id FROM video v JOIN completed c ON c.video_id = v.id AND c.run = 'baseline'
            WHERE v.scope = 'development' AND v.scanned = 1 ORDER BY v.position
        """)]
        config = db.execute("SELECT config FROM run WHERE name = 'baseline'").fetchone()
        rows = db.execute("""
            SELECT e.video_id, e.object_id, e.payload AS evidence, p.payload AS prediction,
                   m.category, m.reviewer, m.note, m.reviewed_at
            FROM video v JOIN evidence e ON e.video_id = v.id
            LEFT JOIN prediction p ON p.video_id = e.video_id AND p.object_id = e.object_id
                                  AND p.run = 'baseline'
            LEFT JOIN manual m ON m.video_id = e.video_id AND m.object_id = e.object_id
            WHERE v.scope = 'development'
            ORDER BY v.position, e.object_id
        """).fetchall()
    plan = json.loads((study_dir / "pilot_split.json").read_bytes())
    if not config or not videos or videos != plan["development"] or not rows:
        raise ValueError("The frozen development split must have completed baseline predictions")
    config = json.loads(config["config"])
    cutoff = config["confidence_threshold"]
    targets = []
    labels = []
    errors = set()
    for row in rows:
        key = (row["video_id"], row["object_id"])
        if row["category"] not in LABELS or not row["reviewer"] or not row["reviewed_at"]:
            raise ValueError(f"Missing development label or provenance for {key}")
        if row["prediction"] is None:
            raise ValueError(f"Missing baseline prediction for {key}")
        track = Track.from_json(row["evidence"])
        prediction = json.loads(row["prediction"])
        scores = prediction["frame_scores"]
        if summarize(scores, track.views, cutoff) != prediction:
            raise ValueError(f"Saved baseline decisions do not match the stored scores for {key}")
        targets.append(Target(row["category"], track, scores))
        labels.append({field: row[field] for field in LABEL_FIELDS})
        if row["category"] in CATEGORIES and row["category"] != prediction["predicted_category"]:
            errors.add(key)
    return videos, targets, labels, config, errors


def metrics(targets, person_threshold, confidence_threshold):
    pairs = Counter()
    flags = Counter()
    for target in targets:
        outcome = summarize(target.scores, target.track.views, confidence_threshold,
                            person_threshold=person_threshold)
        pair = (target.category, outcome["predicted_category"])
        pairs[pair] += 1
        flags[pair] += bool(outcome["review_reasons"])
    tp, tn = pairs["person", "person"], pairs["non-person", "non-person"]
    fn, fp = pairs["person", "non-person"], pairs["non-person", "person"]
    abstained_person = pairs["person", None]
    abstained_non_person = pairs["non-person", None]
    unresolvable = sum(value for (label, _), value in pairs.items() if label == "unresolvable")
    flagged_fp, flagged_fn = flags["non-person", "person"], flags["person", "non-person"]
    flagged_unresolvable = sum(value for (label, _), value in flags.items() if label == "unresolvable")
    n = len(targets)
    return {
        "person_threshold": person_threshold,
        "confidence_threshold": confidence_threshold,
        "targets": n,
        "resolved": n - unresolvable,
        "unresolvable": unresolvable,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "abstained_person": abstained_person,
        "abstained_non_person": abstained_non_person,
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn + abstained_person),
        "f1": ratio(2 * tp, 2 * tp + fp + fn + abstained_person),
        "flagged_targets": sum(flags.values()),
        "flagged_fraction": ratio(sum(flags.values()), n),
        "flagged_fp": flagged_fp,
        "flagged_fn": flagged_fn,
        "flagged_unresolvable": flagged_unresolvable,
        "flagged_errors": flagged_fp + flagged_fn,
        "error_capture": ratio(flagged_fp + flagged_fn, fp + fn),
    }


def threshold_sweeps(targets, baseline_cutoff):
    person_rows = [metrics(targets, step / 100, baseline_cutoff) for step in range(101)]
    eligible = [row for row in person_rows if row["precision"] is not None and row["recall"] is not None
                and row["precision"] >= MIN_PRECISION]
    if not eligible:
        raise ValueError("No person threshold meets the precision floor with defined recall")
    person_threshold = max(eligible, key=lambda row: (
        row["recall"], row["precision"], -row["person_threshold"],
    ))["person_threshold"]
    confidence_rows = {}
    for threshold in dict.fromkeys((BASELINE_PERSON, person_threshold)):
        confidence_rows[threshold] = [metrics(targets, threshold, step / 100) for step in range(50, 101)]
    recommended = next(row for row in confidence_rows[person_threshold] if row["flagged_fn"] == row["fn"])
    return person_rows, confidence_rows, recommended


def label_snapshot(labels):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=LABEL_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(labels)
    return buffer.getvalue().encode("utf-8")


def verify_baseline(study_dir, baseline, config, errors, video_count):
    saved = json.loads((study_dir / "baseline" / "evaluation_development.json").read_bytes())
    fields = {
        "objects": "targets", "resolved_objects": "resolved", "unresolvable_objects": "unresolvable",
        "true_positive": "tp", "true_negative": "tn", "false_positive": "fp", "false_negative": "fn",
        "abstained_person": "abstained_person", "abstained_non_person": "abstained_non_person",
        "accuracy_on_scored_resolved": "accuracy", "person_precision": "precision",
        "person_recall_including_abstentions": "recall", "review_flagged_objects": "flagged_targets",
        "flagged_classification_errors": "flagged_errors", "flagged_classification_error_fraction": "error_capture",
    }
    saved_errors = {(row["video_id"], row["object_id"]) for row in saved["errors_and_abstentions"]}
    if (saved["split"] != "development" or saved["run"] != "baseline" or saved["config"] != config
            or saved["videos"] != video_count or saved["unreviewed_objects"] != 0 or saved_errors != errors
            or len(saved_errors) != len(saved["errors_and_abstentions"])
            or any(saved[key] != baseline[value] for key, value in fields.items())):
        raise ValueError("Fresh development metrics differ from the preserved baseline evaluation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--output", type=Path, default=Path("docs/mosev2-development"))
    parser.add_argument("--label-snapshot", type=Path,
                        help="Create or verify a local CSV of corrected labels and reviewer provenance")
    args = parser.parse_args(argv)
    study = args.study_dir.resolve()
    output = args.output.resolve()
    try:
        if output.is_relative_to(study / "baseline"):
            raise ValueError("Choose a report directory outside the original baseline outputs")
        if args.label_snapshot and args.label_snapshot.resolve().is_relative_to(study / "baseline"):
            raise ValueError("Choose a label snapshot path outside the original baseline outputs")
        videos, targets, labels, config, errors = read_development(study)
        baseline_cutoff = config["confidence_threshold"]
        baseline = metrics(targets, BASELINE_PERSON, baseline_cutoff)
        verify_baseline(study, baseline, config, errors, len(videos))
        person_rows, confidence_rows, recommended = threshold_sweeps(targets, baseline_cutoff)
        digest_bytes = label_snapshot(labels)
        if args.label_snapshot:
            path = args.label_snapshot
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("xb") as file:
                    file.write(digest_bytes)
            except FileExistsError:
                if path.read_bytes() != digest_bytes:
                    raise ValueError(f"Existing label snapshot differs from the checkpoint: {path}")
        comparison = [
            {"configuration": "original_baseline", **baseline},
            {"configuration": "recommended", **recommended},
        ]
        write_csv(output / "comparison.csv", list(comparison[0]), comparison)
        write_csv(output / "threshold_sweep.csv", ["sweep", *baseline], (
            {"sweep": name, **row}
            for name, rows in (("person", person_rows),
                               ("confidence", chain.from_iterable(confidence_rows.values())))
            for row in rows
        ))
        write_json(output / "threshold_analysis.json", {
            "split": "development", "videos": len(videos),
            "label_snapshot_sha256": hashlib.sha256(digest_bytes).hexdigest(),
            "baseline_evaluation_sha256": hashlib.sha256(
                (study / "baseline" / "evaluation_development.json").read_bytes()
            ).hexdigest(),
            "selection": {
                "increment": 0.01, "minimum_precision": MIN_PRECISION,
                "person_threshold": "Maximize recall, then precision, then choose the lower cutoff.",
                "confidence_threshold": "Smallest cutoff that flags every remaining false negative.",
            },
            "comparison": comparison,
        })
        from .mosev2_threshold_plots import save_plots

        save_plots(output, comparison, person_rows, confidence_rows[recommended["person_threshold"]])
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 threshold analysis: {error}\n")
    print(f"Development threshold analysis saved to {output}")


if __name__ == "__main__":
    main()
