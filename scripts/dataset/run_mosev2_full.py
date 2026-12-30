"""Resume the frozen MOSEv2 CPU run and publish its local review artifacts."""

import argparse
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time
import traceback

from scripts.dataset.download_mosev2 import Blocked, atomic_json, worker_lock
from src import mosev2_person


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_frozen_run(root):
    snapshot = root / "holdout_snapshot"
    hashes = json.loads((snapshot / "sha256.json").read_bytes())
    source = {
        "holdout_targets.csv": root / "holdout_targets.csv",
        "evaluation_holdout.json": root / "calibrated" / "evaluation_holdout.json",
        "pilot_split.json": root / "pilot_split.json",
    }
    for file, digest in hashes.items():
        if hashlib.sha256((snapshot / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen snapshot changed: {file}")
        if file in source and hashlib.sha256(source[file].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Live holdout inputs changed: {file}")
    path = (root / "checkpoints.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        raw = db.execute("SELECT config FROM run WHERE name = 'calibrated'").fetchone()
        if raw is None or raw[0].encode("utf-8") + b"\n" != (snapshot / "calibrated_config.json").read_bytes():
            raise ValueError("The calibrated configuration differs from the frozen snapshot")
        config = json.loads(raw[0])
        settings = dict(db.execute("SELECT key, value FROM settings"))
    if (config["person_threshold"], config["confidence_threshold"], config["device"]) != (0.51, 0.85, "cpu"):
        raise ValueError("The full run requires the verified CPU thresholds of 0.51 and 0.85")
    if {key: json.loads(settings.get(key, "null"))
            for key in ("holdout_run", "holdout_evaluated", "holdout_sealed")} != {
                "holdout_run": "calibrated", "holdout_evaluated": "calibrated", "holdout_sealed": True,
            }:
        raise ValueError("The full run requires a sealed and evaluated calibrated holdout")


def event(work, phase, **fields):
    record = {"phase": phase, "utc": now(), **fields}
    with (work / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    atomic_json(work / "status.json", record)


def run(root, work, threads):
    complete = work / "complete.json"
    if complete.is_file():
        return 0
    with (work / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                verify_frozen_run(root)
                os.environ["HF_HUB_OFFLINE"] = "1"
                start = time.monotonic()
                event(work, "classification_start", threads=threads)
                print(f"{now()} starting or resuming calibrated full classification", flush=True)
                outcome = mosev2_person.main([
                    "--output", str(root), "--run", "calibrated", "classify", "full",
                    "--person-threshold", "0.51", "--confidence-threshold", "0.85", "--threads", str(threads),
                ])
                event(work, "classification_exit", exit_code=outcome, elapsed_seconds=time.monotonic() - start)
                if outcome:
                    return outcome
                event(work, "verification_start")
                from src.mosev2_full_report import build_outputs

                summary = build_outputs(root, work)
                verify_frozen_run(root)
                atomic_json(complete, summary)
                event(work, "complete", videos=summary["remaining_scope"]["videos"])
            except Exception:
                traceback.print_exc()
                event(work, "worker_error")
                return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--scheduled-task", help="Disable this recovery task when outputs are verified")
    parser.add_argument("--publish-base", help="Publish the verified aggregate report on top of this research commit")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.publish_base and not re.fullmatch("[0-9a-f]{40}", args.publish_base):
        parser.error("--publish-base must be a full Git commit SHA")
    root = args.output.resolve()
    if not (root / "checkpoints.sqlite3").is_file():
        parser.error("A prepared calibrated checkpoint is required")
    work = root / "full_processing"
    work.mkdir(exist_ok=True)
    try:
        with worker_lock(work):
            outcome = run(root, work, args.threads)
            if outcome == 0 and args.publish_base and not (work / "published.json").is_file():
                publisher = Path(__file__).with_name("publish_mosev2_full.ps1")
                with (work / "worker.log").open("a", encoding="utf-8") as log:
                    publication = subprocess.run(
                        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(publisher),
                         "-BaseSha", args.publish_base],
                        stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                if publication.returncode:
                    event(work, "publication_error", exit_code=publication.returncode)
                    return publication.returncode
                event(work, "published")
            if outcome == 0 and args.scheduled_task:
                with (work / "worker.log").open("a", encoding="utf-8") as log:
                    subprocess.run(["schtasks.exe", "/Change", "/TN", args.scheduled_task, "/Disable"],
                                   stdout=log, stderr=subprocess.STDOUT, check=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            return outcome
    except Blocked:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
