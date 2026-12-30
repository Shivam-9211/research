"""Verify sealed MOSEv2 reviews and export a holdout-free person-track inventory."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from .mosev2_audit_inputs import csv_rows, digest, key, verify_inputs
from .mosev2_data import Dataset
from .mosev2_finalized_audit import preserve_finalized_audit
from .mosev2_person_tracks import inspect_tracks, summarize_tracks
from .mosev2_study import LABELS, ratio, write_csv, write_json
from .mosev2_uncertain_review import BATCH_DIR, UncertainBatch, batch_inputs

OUTPUT_DIR = "verified_person_scope"
LABEL_SOURCES = ("development_rereview", "confident_audit", "uncertainty_batch_01")
FROZEN_STATUS_FIELDS = ("verification_status", "verified_category", "review_required")


def verify_batch(root, receipt, identity, sample, queue, by_key):
    directory = root / "quality_review" / BATCH_DIR
    source, planned, evidence = batch_inputs(root, queue, by_key, sample)
    source["verification"] = receipt
    source_path = directory / "batch_source.json"
    export_path = directory / "batch_labels.csv"
    receipt_path = directory / "batch_label_receipt.json"
    if json.loads(source_path.read_bytes()) != source:
        raise ValueError("Batch source export differs from the verified priority plan")
    export_digest = digest(export_path)

    with closing(UncertainBatch(directory, read_only=True)) as batch:
        batch.db.execute("BEGIN")
        if (batch.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                or batch.db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Uncertainty batch integrity checks failed")
        if batch.metadata("source") != source or batch.metadata("dataset") != identity:
            raise ValueError("Batch checkpoint provenance differs from the verified frozen run")
        sealed_at = batch.metadata("sealed_at")
        if not sealed_at:
            raise ValueError("Finalize all blind batch labels before analysis")
        sealed_time = datetime.fromisoformat(sealed_at)
        if sealed_time.utcoffset() is None:
            raise ValueError("The batch seal timestamp must identify a timezone")
        rows = batch.finalized_rows()
        if (batch.progress() != {"total": len(planned), "labeled": len(planned), "sealed_at": sealed_at}
                or [row["item"] for row in sorted(rows, key=lambda row: row["item"])]
                != list(range(1, len(planned) + 1))):
            raise ValueError("Finalized batch does not cover every prepared blind item")
        for row, target in zip(rows, planned):
            if (key(row) != key(target) or row["priority_rank"] != int(target["review_rank"])
                    or batch.review_item(row["item"])["evidence"] != evidence[key(row)]):
                raise ValueError(f"Frozen batch target or evidence differs at rank {row['priority_rank']}")
            reviewed = datetime.fromisoformat(row["reviewed_at"])
            if (row["human_label"] not in LABELS or not row["reviewer"].strip()
                    or reviewed.utcoffset() is None or reviewed > sealed_time or row["revision"] < 1):
                raise ValueError(f"Invalid human provenance for {key(row)}")
        if csv_rows(export_path) != [{field: str(value) for field, value in row.items()} for row in rows]:
            raise ValueError("Exported labels or reviewer provenance differ from the sealed batch checkpoint")
        expected_receipt = {
            "batch": 1, "sealed_at": sealed_at, "labels": len(rows),
            "human_labels": dict(Counter(row["human_label"] for row in rows)),
            "labels_sha256": export_digest, "selection": source["selection"],
        }
        if (json.loads(receipt_path.read_bytes()) != expected_receipt or digest(export_path) != export_digest):
            raise ValueError("The label export SHA-256 or sealed batch receipt differs")
    return rows, {
        **expected_receipt, "receipt_sha256": digest(receipt_path), "source_sha256": digest(source_path),
        "priority_plan_sha256": source["priority_plan_sha256"],
        "reviewer_ids": sorted({row["reviewer"] for row in rows}),
        "final_revisions": dict(sorted(Counter(row["revision"] for row in rows).items())),
    }


def batch_comparison(labels, predictions):
    codes = {("person", "person"): "TP", ("non-person", "non-person"): "TN",
             ("person", "non-person"): "FP", ("non-person", "person"): "FN"}
    rows = []
    for row in labels:
        prediction = predictions[key(row)]
        category = prediction["predicted_category"]
        outcome = ("unresolvable" if row["human_label"] == "unresolvable"
                   else codes[category, row["human_label"]])
        rows.append({
            **row, "predicted_category": category, "person_score": prediction["person_score"],
            "confidence": prediction["confidence"], "outcome": outcome,
            "visible_frames": prediction["visible_frames"], "review_reasons": prediction["review_reasons"],
        })
    counts = Counter(row["outcome"] for row in rows)
    tp, tn, fp, fn = (counts[code] for code in ("TP", "TN", "FP", "FN"))
    summary = {
        "targets": len(rows), "resolved": tp + tn + fp + fn, "unresolvable": counts["unresolvable"],
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "recovered_missed_persons": fn,
        "recovered_missed_person_videos": len({row["video_id"] for row in rows if row["outcome"] == "FN"}),
        "resolved_agreement": ratio(tp + tn, tp + tn + fp + fn),
        "resolved_precision": ratio(tp, tp + fp), "resolved_recall": ratio(tp, tp + fn),
        "resolved_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "by_frozen_prediction": {
            category: {label: sum(row["predicted_category"] == category and row["human_label"] == label
                                  for row in rows) for label in LABELS}
            for category in ("person", "non-person")
        },
        "scope": "Descriptive counts for a prioritized nonprobability batch only.",
    }
    return rows, summary


def training_manifest(frozen, human_sources):
    """All eligible-scope objects retain their frozen model data and explicit label state."""
    index = {key(row): row for row in frozen}
    if len(index) != len(frozen) or any(row["split"] == "holdout" for row in frozen):
        raise ValueError("Training inputs must have distinct targets and exclude every holdout video")
    humans = {}
    for source, labels in zip(LABEL_SOURCES, human_sources, strict=True):
        expected_split = "development" if source == "development_rereview" else "full"
        for label in labels:
            target = key(label)
            if (target in humans or target not in index or index[target]["split"] != expected_split
                    or label["human_label"] not in LABELS):
                raise ValueError(f"Unexpected or duplicate human label from {source}: {target}")
            if expected_split == "development":
                expected_category = index[target]["verified_category"] or "unresolvable"
                if label["human_label"] != expected_category:
                    raise ValueError(f"Development label differs from the verified checkpoint: {target}")
            humans[target] = (source, label)

    result = []
    for row in frozen:
        source, label = humans.get(key(row), (None, {}))
        category = label.get("human_label")
        if category is not None:
            disposition = {"person": "human_confirmed_person", "non-person": "human_confirmed_non_person",
                           "unresolvable": "human_unresolvable"}[category]
        elif row["split"] == "development":
            raise ValueError(f"Missing protected development label: {key(row)}")
        elif row["predicted_category"] is None:
            disposition = "unreviewed_abstention"
        else:
            disposition = ("unreviewed_uncertain_candidate" if row["review_required"]
                           else "unverified_high_confidence_candidate")
        result.append({
            **{field: value for field, value in row.items() if field not in FROZEN_STATUS_FIELDS},
            **{f"frozen_{field}": row[field] for field in FROZEN_STATUS_FIELDS},
            "human_label": category, "label_source": source, "disposition": disposition,
            "person_track_eligible": category == "person", "reviewer": label.get("reviewer"),
            "reviewed_at": label.get("reviewed_at"), "label_revision": label.get("revision"),
            "review_note": label.get("note"),
        })
    return result


def export_rows(output, name, rows):
    if not rows:
        return None
    path = output / f"{name}.csv"
    write_csv(path, list(rows[0]), (
        {field: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
         for field, value in row.items()} for row in rows
    ))
    return path


def build(root, report):
    receipt, identity, sample, evidence, queue, by_key = verify_inputs(root, report)
    _, audit_snapshot = preserve_finalized_audit(root, receipt, sample, evidence)
    batch, batch_provenance = verify_batch(root, receipt, identity, sample, queue, by_key)
    comparison, batch_summary = batch_comparison(batch, by_key)
    development_path = root / "development_thresholds" / "corrected_development_labels.csv"
    development = []
    for row in csv_rows(development_path):
        row["human_label"] = row.pop("category")
        development.append(row)
    audit_path = root / "quality_review" / "finalized_confident_snapshot" / "audit_labels_and_predictions.csv"
    audit = [{**row, "revision": int(row["revision"])} for row in csv_rows(audit_path)]

    frozen = json.loads((root / "full_processing" / "training_scope_manifest.json").read_bytes())
    excluded = set(frozen["holdout_excluded"])
    if len(excluded) != 20 or any(row["video_id"] in excluded for row in frozen["objects"]):
        raise ValueError("Verified person scope must exclude all 20 independent holdout videos")
    rows = training_manifest(frozen["objects"], (development, audit, batch))
    dataset = Dataset(*(Path(identity[name]) for name in ("train_dir", "metadata", "images", "masks")))
    if dataset.identity != identity:
        raise ValueError("Dataset metadata differs from the frozen source")
    tracks, events, frames, videos = inspect_tracks(dataset, rows)
    input_hashes = {
        "corrected_development_labels.csv": digest(development_path),
        "confident_audit_labels_and_predictions.csv": digest(audit_path),
        "uncertainty_batch_01_labels.csv": batch_provenance["labels_sha256"],
        "frozen_training_scope_manifest.json": receipt["artifact_sha256"]["full_processing/training_scope_manifest.json"],
        "holdout_exclusions.csv": receipt["artifact_sha256"]["full_processing/holdout_exclusions.csv"],
        "prediction_checkpoint.sqlite3": receipt["checkpoint_sha256_at_verification"],
        "dataset_metadata.json": identity["metadata_sha256"],
    }
    if input_hashes["confident_audit_labels_and_predictions.csv"] != (
            audit_snapshot["files_sha256"]["audit_labels_and_predictions.csv"]):
        raise ValueError("The confident audit snapshot labels changed")
    summary = {
        "batch_01": batch_summary, "batch_01_provenance": batch_provenance,
        "training_scope": {
            "objects": len(rows), "videos": len({row["video_id"] for row in rows}),
            "excluded_holdout_videos": len(excluded),
            "by_disposition": dict(Counter(row["disposition"] for row in rows)),
            "by_label_source": {
                source: dict(Counter(row["human_label"] for row in rows if row["label_source"] == source))
                for source in LABEL_SOURCES
            },
            "unreviewed_uncertain_by_model_category": dict(Counter(
                row["predicted_category"] for row in rows if row["disposition"] == "unreviewed_uncertain_candidate"
            )),
        },
        "person_tracks": summarize_tracks(tracks, events, frames, videos),
        "input_sha256": input_hashes, "full_report_commit": receipt["report_commit"],
    }
    output = root / OUTPUT_DIR
    manifest_path = output / "person_training_scope.json"
    write_json(manifest_path, {
        "config": frozen["config"], "holdout_excluded": sorted(excluded), "input_sha256": input_hashes,
        "selection": "Only human-confirmed person tracks are eligible for person-track selection.",
        "objects": rows,
    })
    products = [manifest_path]
    for name, records in (
        ("person_training_scope", rows), ("uncertainty_batch_01_comparison", comparison),
        ("confirmed_person_tracks", tracks), ("confirmed_person_videos", videos),
        ("person_frame_visibility", frames), ("person_visibility_events", events),
    ):
        path = export_rows(output, name, records)
        if path is not None:
            products.append(path)
    summary["output_sha256"] = {path.name: digest(path) for path in products}
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--report", type=Path, default=Path("MOSEV2_FULL_RESULTS.md"))
    args = parser.parse_args(argv)
    try:
        summary = build(args.output.resolve(), args.report)
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 verified person scope: {error}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
