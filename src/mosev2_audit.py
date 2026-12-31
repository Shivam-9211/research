"""Run the blinded MOSEv2 confident audit and calculate sealed quality estimates."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from random import SystemRandom
import sqlite3

from .mosev2_audit_inputs import key, save_plan, verify_inputs
from .mosev2_data import Dataset
from .mosev2_study import LABELS, ratio, write_csv, write_json

METADATA_SCHEMA = "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
LABEL_SCHEMA = """
CREATE TABLE IF NOT EXISTS label (
    item INTEGER PRIMARY KEY REFERENCES target(item), category TEXT NOT NULL,
    reviewer TEXT NOT NULL, note TEXT NOT NULL, reviewed_at TEXT NOT NULL, revision INTEGER NOT NULL
);
"""
SCHEMA = METADATA_SCHEMA + """
CREATE TABLE IF NOT EXISTS target (
    item INTEGER PRIMARY KEY, video_id TEXT NOT NULL, object_id INTEGER NOT NULL, evidence TEXT NOT NULL,
    predicted_category TEXT NOT NULL, confidence REAL NOT NULL, confidence_band TEXT NOT NULL,
    stratum_population INTEGER NOT NULL, stratum_sample INTEGER NOT NULL, UNIQUE(video_id, object_id)
);
""" + LABEL_SCHEMA


def now():
    return datetime.now(timezone.utc).isoformat()


class BlindReviewStore:
    database_name = "audit.sqlite3"
    schema = SCHEMA
    count_key = "audit_targets"
    collection = "audit"
    categories = LABELS

    def __init__(self, directory, *, create=False, read_only=False):
        self.directory = directory
        path = directory / self.database_name
        if create and read_only:
            raise ValueError("Cannot initialize a read-only review")
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise ValueError(f"Prepare the {self.collection} first")
        address = path.resolve().as_uri() + "?mode=ro" if read_only else path
        self.db = sqlite3.connect(address, uri=read_only, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        if create:
            self.db.executescript(self.schema)

    def close(self):
        self.db.close()

    def metadata(self, key_name):
        row = self.db.execute("SELECT value FROM metadata WHERE key = ?", (key_name,)).fetchone()
        return json.loads(row["value"]) if row else None

    def progress(self):
        total, labeled = self.db.execute("""
            SELECT count(*), count(l.item) FROM target t LEFT JOIN label l ON t.item = l.item
        """).fetchone()
        return {"total": total, "labeled": labeled, "sealed_at": self.metadata("sealed_at")}

    def next_pending(self, after=0):
        row = self.db.execute("""
            SELECT t.item FROM target t LEFT JOIN label l ON l.item = t.item
            WHERE l.item IS NULL ORDER BY t.item <= ?, t.item LIMIT 1
        """, (after,)).fetchone()
        return row["item"] if row else None

    def review_item(self, item):
        row = self.db.execute("""
            SELECT t.item, t.evidence, l.category, l.note, coalesce(l.revision, 0) AS revision
            FROM target t LEFT JOIN label l ON l.item = t.item WHERE t.item = ?
        """, (item,)).fetchone()
        if row is None:
            raise KeyError("Unknown review target")
        return row

    def save_label(self, item, category, reviewer, note, revision):
        if category not in self.categories or not reviewer.strip() or len(note) > 500:
            raise ValueError("Provide a label and reviewer ID. Notes are limited to 500 characters.")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.metadata("sealed_at") is not None:
                raise ValueError(f"The {self.collection} labels have been finalized")
            row = self.review_item(item)
            if row["revision"] != revision:
                raise ValueError("This label was edited. Reload the target before saving.")
            self.db.execute("""
                INSERT INTO label VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(item) DO UPDATE SET category = excluded.category, reviewer = excluded.reviewer,
                    note = excluded.note, reviewed_at = excluded.reviewed_at, revision = excluded.revision
            """, (item, category, reviewer.strip(), note.strip(), now(), revision + 1))

    def seal(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            progress = self.progress()
            if not progress["total"] or progress["total"] != progress["labeled"]:
                raise ValueError(f"Label every {self.collection} target before finalizing")
            if progress["total"] != self.metadata("source")[self.count_key]:
                raise ValueError(f"Finalization requires the complete frozen {self.collection}")
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('sealed_at', ?)", (json.dumps(now()),))

    def dataset(self):
        identity = self.metadata("dataset")
        dataset = Dataset(*(Path(identity[name]) for name in ("train_dir", "metadata", "images", "masks")))
        if dataset.identity != identity:
            raise ValueError(f"Dataset paths or metadata differ from the frozen {self.collection}")
        return dataset


class Audit(BlindReviewStore):
    def initialize(self, receipt, identity, sample, evidence):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing = self.metadata("source")
            if existing is not None:
                if (existing["artifact_sha256"] != receipt["artifact_sha256"]
                        or existing["report_sha256"] != receipt["report_sha256"]
                        or identity != self.metadata("dataset")):
                    raise ValueError("The saved audit was initialized from different frozen inputs")
                return
            order = list(sample)
            SystemRandom().shuffle(order)
            self.db.executemany("INSERT INTO target VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                (item, *key(row), evidence[key(row)], row["predicted_category"], float(row["confidence"]),
                 row["audit_confidence_band"], int(row["audit_stratum_population"]), int(row["audit_stratum_sample"]))
                for item, row in enumerate(order, 1)
            ))
            self.db.executemany("INSERT INTO metadata VALUES (?, ?)", (
                ("source", json.dumps(receipt, sort_keys=True)), ("dataset", json.dumps(identity, sort_keys=True)),
            ))

    def finalized_rows(self):
        if self.metadata("sealed_at") is None:
            raise ValueError("Audit results are locked until all human labels are finalized")
        return [dict(row) for row in self.db.execute("""
            SELECT t.item, t.video_id, t.object_id, t.predicted_category, t.confidence, t.confidence_band,
                   t.stratum_population, t.stratum_sample, l.category AS human_label,
                   l.reviewer, l.note, l.reviewed_at, l.revision
            FROM target t JOIN label l ON t.item = l.item ORDER BY t.item
        """)]

def classification_summary(rows, *, weighted=False):
    confusion = Counter()
    for row in rows:
        weight = Fraction(row["stratum_population"], row["stratum_sample"]) if weighted else 1
        confusion[row["human_label"], row["predicted_category"]] += weight
    tp, tn = confusion["person", "person"], confusion["non-person", "non-person"]
    fp, fn = confusion["non-person", "person"], confusion["person", "non-person"]
    unr = confusion["unresolvable", "person"] + confusion["unresolvable", "non-person"]
    correct, errors = tp + tn, fp + fn
    resolved = correct + errors
    total = resolved + unr
    result = {
        "targets": total, "resolved": resolved, "unresolvable": unr,
        "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn,
        "errors": errors,
        "agreement_on_resolved": ratio(correct, resolved),
        "error_rate_on_resolved": ratio(errors, resolved),
        "person_precision": ratio(tp, tp + fp),
        "person_recall": ratio(tp, tp + fn),
        "person_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "unresolvable_share": ratio(unr, total),
        "agreement_lower_all_targets": ratio(correct, total),
        "agreement_upper_all_targets": ratio(correct + unr, total),
    }
    return {name: float(value) if isinstance(value, Fraction) else value for name, value in result.items()}


def finalized_evaluation(audit):
    rows = audit.finalized_rows()
    groups = defaultdict(list)
    for row in rows:
        groups[row["predicted_category"], row["confidence_band"]].append(row)
    for members in groups.values():
        if {row["stratum_sample"] for row in members} != {len(members)} or len({
            row["stratum_population"] for row in members
        }) != 1 or members[0]["stratum_population"] < len(members):
            raise ValueError("Audit labels do not cover the original stratified sample")
    observed = classification_summary(rows)
    weighted = classification_summary(rows, weighted=True)
    source = audit.metadata("source")
    if observed["targets"] != source["audit_targets"] or weighted["targets"] != source["confident_population"]:
        raise ValueError("Finalized sample size or weighted population differs from the frozen audit")
    errors = []
    for row in rows:
        row["population_weight"] = float(Fraction(row["stratum_population"], row["stratum_sample"]))
        human, predicted = row["human_label"], row["predicted_category"]
        if human == "unresolvable":
            outcome = "unresolvable"
        elif human == predicted:
            outcome = "agreement"
        else:
            outcome = "false_positive" if predicted == "person" else "false_negative"
            errors.append({"item": row["item"], "video_id": row["video_id"], "object_id": row["object_id"],
                           "outcome": outcome, "confidence": row["confidence"]})
        row["outcome"] = outcome
    report = {
        "sealed_at": audit.metadata("sealed_at"),
        "sample_sha256": source["artifact_sha256"]["full_processing/confident_audit.csv"],
        "population": "Unflagged, confident targets from the 3,566 remaining training videos",
        "weighting": "Use published stratum population divided by stratum sample size for each audited target.",
        "observed": observed, "population_weighted_estimate": weighted, "errors": errors,
        "strata": [
            {"predicted_category": category, "confidence_band": confidence_band,
             "population": members[0]["stratum_population"], **classification_summary(members)}
            for (category, confidence_band), members in sorted(groups.items())
        ],
    }
    return report, rows


def evaluate(audit):
    report, rows = finalized_evaluation(audit)
    write_csv(audit.directory / "audit_labels_and_predictions.csv", list(rows[0]), rows)
    write_json(audit.directory / "audit_evaluation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"), help="Full-run output directory")
    parser.add_argument("--report", type=Path, default=Path("MOSEV2_FULL_RESULTS.md"), help="Published repository report")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Verify the published run and initialize the audit and uncertainty plan")
    commands.add_parser("status", help="Read saved audit progress")
    commands.add_parser("evaluate", help="Export results after the reviewer finalizes all labels")
    review = commands.add_parser("review", help="Open the local blinded confident audit")
    review.add_argument("--reviewer", required=True)
    review.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    if args.command == "review" and (not args.reviewer.strip() or not 0 <= args.port <= 65535):
        parser.error("review needs a nonempty reviewer ID and a valid port")
    root = args.output.resolve()
    directory = root / "quality_review"
    try:
        if args.command == "prepare":
            receipt, identity, sample, evidence, queue, by_key = verify_inputs(root, args.report)
            with closing(Audit(directory, create=True)) as audit:
                audit.initialize(receipt, identity, sample, evidence)
                progress = audit.progress()
            write_json(directory / "verification.json", receipt)
            plan = save_plan(directory, queue, by_key)
            print(json.dumps({"verification": receipt, "audit": progress, "uncertain_review": plan}, indent=2))
        else:
            with closing(Audit(directory)) as audit:
                if args.command == "status":
                    print(json.dumps(audit.progress(), indent=2))
                elif args.command == "evaluate":
                    report = evaluate(audit)
                    print(json.dumps({"observed": report["observed"],
                                      "population_weighted_estimate": report["population_weighted_estimate"]}, indent=2))
                else:
                    from .mosev2_audit_review import audit_server

                    with audit_server(audit.dataset(), audit, args.reviewer, args.port) as server:
                        print(f"Open http://127.0.0.1:{server.server_port}/ for the confident audit", flush=True)
                        server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 audit: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
