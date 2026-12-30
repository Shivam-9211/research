"""Blind human triage for the first 100 targets in the frozen uncertainty plan."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from random import SystemRandom
import sqlite3

from .mosev2_audit import BlindReviewStore, LABEL_SCHEMA, METADATA_SCHEMA
from .mosev2_audit_inputs import csv_rows, digest, key, priority_plan, verify_inputs
from .mosev2_audit_review import blind_server, review_page
from .mosev2_finalized_audit import preserve_finalized_audit
from .mosev2_full_report import connect_read_only
from .mosev2_review import document
from .mosev2_study import write_csv, write_json

BATCH_SIZE = 100
BLOCK_SIZE = 20
BATCH_DIR = "uncertain_batch_01"
TITLE = "Blind uncertainty review · Batch 1"
SCHEMA = METADATA_SCHEMA + """
CREATE TABLE IF NOT EXISTS target (
    item INTEGER PRIMARY KEY, video_id TEXT NOT NULL, object_id INTEGER NOT NULL,
    evidence TEXT NOT NULL, priority_rank INTEGER NOT NULL UNIQUE, UNIQUE(video_id, object_id)
);
""" + LABEL_SCHEMA


class UncertainBatch(BlindReviewStore):
    database_name = "batch.sqlite3"
    schema = SCHEMA
    count_key = "targets"
    collection = "uncertainty batch"

    def initialize(self, source, identity, planned, evidence):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing = self.metadata("source")
            if existing is not None:
                if existing != source or self.metadata("dataset") != identity:
                    raise ValueError("The saved batch was initialized from different frozen inputs")
                return
            order = list(planned)
            SystemRandom().shuffle(order)
            self.db.executemany("INSERT INTO target VALUES (?, ?, ?, ?, ?)", (
                (item, *key(row), evidence[key(row)], int(row["review_rank"]))
                for item, row in enumerate(order, 1)
            ))
            self.db.executemany("INSERT INTO metadata VALUES (?, ?)", (
                ("source", json.dumps(source, sort_keys=True)), ("dataset", json.dumps(identity, sort_keys=True)),
            ))

    def blocks(self):
        return [dict(row) for row in self.db.execute("""
            SELECT (t.item - 1) / ? + 1 AS block, min(t.item) AS start, max(t.item) AS end,
                   coalesce(min(CASE WHEN l.item IS NULL THEN t.item END), min(t.item)) AS resume,
                   count(t.item) AS total, count(l.item) AS labeled
            FROM target t LEFT JOIN label l ON l.item = t.item GROUP BY block ORDER BY block
        """, (BLOCK_SIZE,))]

    def finalized_rows(self):
        if self.metadata("sealed_at") is None:
            raise ValueError("Batch exports unlock after all human labels are finalized")
        return [dict(row) for row in self.db.execute("""
            SELECT t.priority_rank, t.item, t.video_id, t.object_id, l.category AS human_label,
                   l.reviewer, l.note, l.reviewed_at, l.revision
            FROM target t JOIN label l ON t.item = l.item ORDER BY t.priority_rank
        """)]


def batch_inputs(root, queue, by_key, confident_sample):
    plan_path = root / "quality_review" / "uncertain_review_plan.csv"
    plan = csv_rows(plan_path)
    expected = [{name: str(value) for name, value in row.items()} for row in priority_plan(queue, by_key)]
    if plan != expected:
        raise ValueError("The saved uncertainty plan differs from the verified priority order")
    planned = plan[:BATCH_SIZE]
    categories = Counter(row["predicted_category"] for row in planned)
    selected = {key(row) for row in planned}
    if (len(selected) != BATCH_SIZE or categories != {"person": 50, "non-person": 50}
            or {row["batch"] for row in planned} != {"1"}
            or selected.intersection(key(row) for row in confident_sample)):
        raise ValueError("Batch 1 must contain the first 100 distinct uncertain targets and no audit targets")
    with closing(connect_read_only(root)) as db:
        db.execute("BEGIN")
        evidence = {}
        for row in db.execute("""
            SELECT e.video_id, e.object_id, e.payload, m.category FROM evidence e
            JOIN video v ON v.id = e.video_id LEFT JOIN manual m USING(video_id, object_id)
            WHERE v.scope = 'full'
        """):
            if key(row) in selected:
                if row["category"] is not None:
                    raise ValueError(f"A previous label exists for batch target {key(row)}")
                evidence[key(row)] = row["payload"]
    if evidence.keys() != selected:
        raise ValueError("Prioritized batch evidence is missing from the full-run checkpoints")
    source = {
        "selection": "Priority triage. This batch is separate from probability samples.",
        "batch": 1, "targets": BATCH_SIZE, "first_rank": 1, "last_rank": BATCH_SIZE,
        "priority_plan_sha256": digest(plan_path), "predicted_category_counts": dict(categories),
    }
    return source, planned, evidence


def export_labels(batch):
    rows = batch.finalized_rows()
    if len(rows) != batch.metadata("source")["targets"]:
        raise ValueError("Finalized batch membership differs from the prepared batch")
    path = batch.directory / "batch_labels.csv"
    write_csv(path, list(rows[0]), rows)
    receipt = {
        "batch": 1, "sealed_at": batch.metadata("sealed_at"), "labels": len(rows),
        "human_labels": dict(Counter(row["human_label"] for row in rows)),
        "labels_sha256": digest(path), "selection": batch.metadata("source")["selection"],
    }
    write_json(batch.directory / "batch_label_receipt.json", receipt)
    return receipt


def batch_server(dataset, batch, reviewer, port):
    def render_review(store, item, identifier, token):
        return review_page(store, item, identifier, token, title=TITLE, blocks=store.blocks())

    def render_results(store):
        result = export_labels(store)
        return document(f"""
        <h1>{TITLE}</h1>
        <p>{result["labels"]} labels finalized and saved to batch_labels.csv.</p>
        <p>This batch is prioritized triage. It is separate from the confident audit estimates.</p>
        <p><a href="/">Browse saved labels</a></p>
        """, TITLE)

    return blind_server(dataset, batch, reviewer, port, render_review, render_results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--report", type=Path, default=Path("MOSEV2_FULL_RESULTS.md"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Verify the finalized audit and freeze the first uncertainty batch")
    commands.add_parser("status", help="Show persisted batch and block progress")
    commands.add_parser("export", help="Export finalized batch labels and provenance")
    review = commands.add_parser("review", help="Serve the blinded first uncertainty batch")
    review.add_argument("--reviewer", required=True)
    review.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if args.command == "review" and (not args.reviewer.strip() or not 0 <= args.port <= 65535):
        parser.error("review needs a nonempty reviewer ID and a valid port")
    root = args.output.resolve()
    directory = root / "quality_review" / BATCH_DIR
    try:
        if args.command == "prepare":
            receipt, identity, sample, audit_evidence, queue, by_key = verify_inputs(root, args.report)
            report, provenance = preserve_finalized_audit(root, receipt, sample, audit_evidence)
            source, planned, batch_evidence = batch_inputs(root, queue, by_key, sample)
            source["verification"] = receipt
            with closing(UncertainBatch(directory, create=True)) as batch:
                batch.initialize(source, identity, planned, batch_evidence)
                progress = batch.progress()
            write_json(directory / "batch_source.json", source)
            print(json.dumps({"audit": report["observed"], "weighted": report["population_weighted_estimate"],
                              "finalized_audit_snapshot": provenance, "batch": progress}, indent=2))
        else:
            with closing(UncertainBatch(directory)) as batch:
                if args.command == "status":
                    print(json.dumps({"batch": 1, **batch.progress(), "blocks": batch.blocks()}, indent=2))
                elif args.command == "export":
                    print(json.dumps(export_labels(batch), indent=2))
                else:
                    with batch_server(batch.dataset(), batch, args.reviewer, args.port) as server:
                        print(f"Open http://127.0.0.1:{server.server_port}/ for blind uncertainty review", flush=True)
                        server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 uncertainty review: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
