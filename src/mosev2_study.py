"""Persistent pilot selection, inference state, manual labels and exported results."""

import csv
import json
import random
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .mosev2_clip import CATEGORIES, DEFAULT_PERSON_THRESHOLD
from .mosev2_data import Track

PILOT_VIDEOS = 100
HOLDOUT_VIDEOS = 20
LABELS = (*CATEGORIES, "unresolvable")

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS video (
    id TEXT PRIMARY KEY, position INTEGER NOT NULL, scope TEXT NOT NULL, scanned INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS evidence (
    video_id TEXT REFERENCES video(id), object_id INTEGER, payload TEXT NOT NULL,
    PRIMARY KEY (video_id, object_id)
);
CREATE TABLE IF NOT EXISTS manual (
    video_id TEXT, object_id INTEGER, category TEXT NOT NULL, reviewer TEXT NOT NULL,
    note TEXT NOT NULL, reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (video_id, object_id), FOREIGN KEY (video_id, object_id) REFERENCES evidence
);
CREATE TABLE IF NOT EXISTS run (name TEXT PRIMARY KEY, config TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS prediction (
    run TEXT REFERENCES run(name), video_id TEXT, object_id INTEGER, payload TEXT NOT NULL,
    PRIMARY KEY (run, video_id, object_id), FOREIGN KEY (video_id, object_id) REFERENCES evidence
);
CREATE TABLE IF NOT EXISTS completed (
    run TEXT REFERENCES run(name), video_id TEXT REFERENCES video(id),
    PRIMARY KEY (run, video_id)
);
"""


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as temp:
        pending = Path(temp.name)
        try:
            yield temp
            temp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def write_csv(path, fields, records):
    with atomic_output(path) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


class Study:
    def __init__(self, directory):
        self.directory = directory
        self.db = sqlite3.connect(directory / "checkpoints.sqlite3", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def setting(self, key):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_once(self, key, value):
        self.db.execute(
            "INSERT OR IGNORE INTO settings VALUES (?, ?)", (key, json.dumps(value, sort_keys=True)),
        )
        if self.setting(key) != value:
            raise ValueError(f"Checkpoint already has a different {key}; reuse the original setting")

    def prepare(self, dataset, seed):
        videos = sorted(dataset.videos)
        if len(videos) < PILOT_VIDEOS:
            raise ValueError(f"The pilot needs {PILOT_VIDEOS} training videos; metadata has {len(videos)}")
        random.Random(seed).shuffle(videos)
        rows = []
        for position, video_id in enumerate(videos):
            scope = "full"
            if position < HOLDOUT_VIDEOS:
                scope = "holdout"
            elif position < PILOT_VIDEOS:
                scope = "development"
            rows.append((video_id, position, scope))
        with self.db:
            self.set_once("dataset", dataset.identity)
            self.set_once("seed", seed)
            self.db.executemany("INSERT OR IGNORE INTO video(id, position, scope) VALUES (?, ?, ?)", rows)
        write_json(self.directory / "pilot_split.json", {
            "dataset_metadata_sha256": dataset.identity["metadata_sha256"], "seed": seed,
            "development": self.video_ids("development"), "holdout": self.video_ids("holdout"),
        })

    def video_ids(self, scope):
        return [row[0] for row in self.db.execute(
            "SELECT id FROM video WHERE scope = ? ORDER BY position", (scope,),
        )]

    def ensure_scanned(self, dataset, video_id):
        if self.db.execute("SELECT scanned FROM video WHERE id = ?", (video_id,)).fetchone()[0]:
            return False
        tracks = dataset.scan(video_id)
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO evidence VALUES (?, ?, ?)", (
                (video_id, track.object_id, track.as_json()) for track in tracks
            ))
            self.db.execute("UPDATE video SET scanned = 1 WHERE id = ?", (video_id,))
        return True

    def require_scanned(self, scope):
        if self.db.execute("SELECT 1 FROM video WHERE scope = ? AND NOT scanned", (scope,)).fetchone():
            raise ValueError("Finish prepare before reviewing the pilot")

    def tracks(self, video_id):
        return [Track.from_json(row[0]) for row in self.db.execute(
            "SELECT payload FROM evidence WHERE video_id = ? ORDER BY object_id", (video_id,),
        )]

    def run_config(self, run, *, required=True):
        row = self.db.execute("SELECT config FROM run WHERE name = ?", (run,)).fetchone()
        if row:
            return json.loads(row[0])
        if required:
            raise ValueError(f"No predictions configured for run {run!r}")
        return None

    def authorize_run(self, run, scope, config):
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO run VALUES (?, ?)", (run, json.dumps(config, sort_keys=True)),
            )
            # Original checkpoints omit the person cutoff. Keep their stored configuration intact.
            legacy_defaults = {"person_threshold": DEFAULT_PERSON_THRESHOLD}
            if {**legacy_defaults, **self.run_config(run)} != {**legacy_defaults, **config}:
                raise ValueError("Run settings changed. Use a new --run name for a development variant.")
            if scope == "holdout":
                self.require_complete(run, "development")
                if self.setting("holdout_sealed") is None:
                    raise ValueError("Finish blind manual review and run seal-holdout first")
                self.set_once("holdout_run", run)
            if scope == "full" and self.setting("holdout_evaluated") != run:
                raise ValueError("Evaluate the completed holdout for this run before processing remaining videos")

    def completed(self, run, video_id):
        return self.db.execute(
            "SELECT 1 FROM completed WHERE run = ? AND video_id = ?", (run, video_id),
        ).fetchone() is not None

    def development_scores(self, run, video_id):
        rows = self.db.execute("""
            SELECT p.object_id, p.payload
            FROM prediction p JOIN video v ON v.id = p.video_id
            WHERE p.run = ? AND p.video_id = ? AND v.scope = 'development'
        """, (run, video_id))
        scores = {}
        for row in rows:
            prediction = json.loads(row["payload"])
            if not isinstance(prediction, dict) or not isinstance(prediction.get("frame_scores"), list):
                raise ValueError(f"Missing saved frame scores in run {run!r} for {video_id}/{row['object_id']}")
            scores[row["object_id"]] = prediction["frame_scores"]
        return scores

    def save_predictions(self, run, video_id, predictions):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO prediction VALUES (?, ?, ?, ?)", (
                (run, video_id, object_id, json.dumps(payload, allow_nan=False))
                for object_id, payload in predictions
            ))
            self.db.execute("INSERT OR IGNORE INTO completed VALUES (?, ?)", (run, video_id))

    def require_complete(self, run, scope):
        if self.db.execute("""
            SELECT 1 FROM video v
            LEFT JOIN completed c ON c.video_id = v.id AND c.run = ?
            WHERE v.scope = ? AND c.video_id IS NULL
        """, (run, scope)).fetchone():
            raise ValueError(f"Finish {scope} predictions for run {run!r} first")

    def review(self, video_id, object_id, category, reviewer, note):
        if category not in LABELS or not reviewer.strip():
            raise ValueError("A human reviewer and a valid label are required")
        with self.db:
            result = self.db.execute("""
                INSERT INTO manual (video_id, object_id, category, reviewer, note)
                SELECT e.video_id, e.object_id, ?, ?, ?
                FROM evidence e JOIN video v ON v.id = e.video_id
                WHERE e.video_id = ? AND e.object_id = ?
                  AND (v.scope != 'holdout' OR NOT EXISTS (
                      SELECT 1 FROM settings WHERE key = 'holdout_sealed'
                  ))
                ON CONFLICT(video_id, object_id) DO UPDATE SET category = excluded.category,
                    reviewer = excluded.reviewer, note = excluded.note, reviewed_at = CURRENT_TIMESTAMP
            """, (category, reviewer.strip(), note.strip(), video_id, object_id))
            if result.rowcount != 1:
                raise ValueError("Holdout labels are sealed or the target is unknown")

    def rows(self, run, scope=None, predictions_only=False):
        return self.db.execute("""
            SELECT e.video_id, e.object_id, e.payload AS evidence, v.scope,
                   p.payload AS prediction, m.category AS manual, m.reviewer, m.note, m.reviewed_at
            FROM evidence e JOIN video v ON v.id = e.video_id
            LEFT JOIN prediction p ON p.video_id = e.video_id AND p.object_id = e.object_id AND p.run = ?
            LEFT JOIN manual m ON m.video_id = e.video_id AND m.object_id = e.object_id
            WHERE (? IS NULL OR v.scope = ?) AND (NOT ? OR p.payload IS NOT NULL)
            ORDER BY v.position, e.object_id
        """, (run, scope, scope, predictions_only))

    def seal_holdout(self):
        self.require_scanned("holdout")
        with self.db:
            # Acquire a write transaction before checking completeness and freezing the labels.
            self.db.execute("INSERT OR IGNORE INTO settings VALUES ('holdout_sealed', 'true')")
            rows = list(self.rows(None, "holdout"))
            if not rows or any(row["manual"] is None for row in rows):
                raise ValueError("Blind-review every holdout target, using Unresolvable when needed")
            if not any(row["manual"] in CATEGORIES for row in rows):
                raise ValueError("The holdout needs at least one resolved manual label")
        fields = ("video_id", "object_id", "category", "reviewer", "note", "reviewed_at")
        write_csv(self.directory / "holdout_targets.csv", fields, (
            {**{key: row[key] for key in fields if key != "category"}, "category": row["manual"]}
            for row in rows
        ))

    def export(self, run):
        config = self.run_config(run)
        rows = []
        for row in self.rows(run, predictions_only=True):
            pred = json.loads(row["prediction"])
            track = Track.from_json(row["evidence"])
            manual = row["manual"]
            status = "needs_review" if pred["review_reasons"] else "unreviewed"
            if manual:
                status = "verified" if manual in CATEGORIES else "unresolvable"
            rows.append({
                "video_id": row["video_id"], "object_id": row["object_id"], "split": row["scope"],
                "predicted_category": pred["predicted_category"], "confidence": pred["confidence"],
                "verification_status": status, "verified_category": manual if manual in CATEGORIES else None,
                "review_required": manual is None and bool(pred["review_reasons"]),
                "review_reasons": pred["review_reasons"], "person_score": pred["person_score"],
                "visible_frames": track.visible_frames, "sampled_frames": [view.frame for view in track.views],
            })
        directory = self.directory / run
        fields = (
            "video_id", "object_id", "split", "predicted_category", "confidence", "verification_status",
            "verified_category", "review_required", "review_reasons", "person_score", "visible_frames",
            "sampled_frames",
        )
        write_json(directory / "manifest.json", {"run": run, "config": config, "objects": rows})
        write_csv(directory / "manifest.csv", fields, (
            {**row, "review_reasons": json.dumps(row["review_reasons"]),
             "sampled_frames": json.dumps(row["sampled_frames"])}
            for row in rows
        ))

    def evaluate(self, run, scope):
        config = self.run_config(run)
        if scope == "holdout" and self.setting("holdout_run") != run:
            raise ValueError("Evaluate the run that was frozen before holdout scoring")
        self.require_complete(run, scope)
        by_label = {label: {category: 0 for category in (*CATEGORIES, "abstained")} for label in CATEGORIES}
        errors = []
        total = unreviewed = unresolvable = review_flagged = scored = flagged_errors = 0
        for row in self.rows(run, scope, predictions_only=True):
            total += 1
            pred = json.loads(row["prediction"])
            actual = row["manual"]
            predicted = pred["predicted_category"]
            flagged = bool(pred["review_reasons"])
            review_flagged += flagged
            scored += predicted is not None
            if actual is None:
                unreviewed += 1
            elif actual == "unresolvable":
                unresolvable += 1
            else:
                by_label[actual][predicted or "abstained"] += 1
                if actual != predicted:
                    flagged_errors += flagged and predicted is not None
                    errors.append({
                        "video_id": row["video_id"], "object_id": row["object_id"],
                        "verified_category": actual, "predicted_category": predicted,
                        "confidence": pred["confidence"], "review_reasons": pred["review_reasons"],
                    })
        tp, fn, person_abstained = (by_label["person"][key] for key in ("person", "non-person", "abstained"))
        fp, tn, other_abstained = (by_label["non-person"][key] for key in ("person", "non-person", "abstained"))
        report = {
            "run": run, "config": config, "split": scope, "videos": len(self.video_ids(scope)),
            "objects": total, "scored_objects": scored, "review_flagged_objects": review_flagged,
            "unreviewed_objects": unreviewed, "unresolvable_objects": unresolvable,
            "resolved_objects": tp + tn + fp + fn + person_abstained + other_abstained,
            "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn,
            "abstained_person": person_abstained, "abstained_non_person": other_abstained,
            "flagged_classification_errors": flagged_errors,
            "flagged_classification_error_fraction": ratio(flagged_errors, fp + fn),
            "accuracy_on_scored_resolved": ratio(tp + tn, tp + tn + fp + fn),
            "person_precision": ratio(tp, tp + fp),
            "person_recall_including_abstentions": ratio(tp, tp + fn + person_abstained),
            "errors_and_abstentions": errors,
        }
        write_json(self.directory / run / f"evaluation_{scope}.json", report)
        if scope == "holdout":
            with self.db:
                self.set_once("holdout_evaluated", run)
        return report


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None
