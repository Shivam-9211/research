"""Verify and preserve a finalized MOSEv2 confident audit without rewriting its source."""

from contextlib import closing
import hashlib
import json

from .mosev2_audit import Audit, finalized_evaluation
from .mosev2_audit_inputs import csv_rows, key


def preserve_finalized_audit(root, receipt, sample, evidence):
    directory = root / "quality_review"
    snapshot = directory / "finalized_confident_snapshot"
    with closing(Audit(directory, read_only=True)) as audit:
        audit.db.execute("BEGIN")
        if (audit.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                or audit.db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Confident audit database integrity checks failed")
        source = audit.metadata("source")
        if (source["report_sha256"] != receipt["report_sha256"]
                or source["artifact_sha256"] != receipt["artifact_sha256"]
                or source["config"] != receipt["config"]):
            raise ValueError("Finalized audit does not match the verified source run")
        report, rows = finalized_evaluation(audit)
        frozen = {key(row): row for row in sample}
        if {key(row) for row in rows} != frozen.keys():
            raise ValueError("Finalized audit membership differs from the frozen confident sample")
        for row in rows:
            original = frozen[key(row)]
            expected = (original["predicted_category"], float(original["confidence"]),
                        original["audit_confidence_band"], int(original["audit_stratum_population"]),
                        int(original["audit_stratum_sample"]), evidence[key(row)])
            stored = (row["predicted_category"], row["confidence"], row["confidence_band"],
                      row["stratum_population"], row["stratum_sample"], audit.review_item(row["item"])["evidence"])
            if (stored != expected or not row["reviewer"].strip()
                    or not row["reviewed_at"] or row["reviewed_at"] > report["sealed_at"] or row["revision"] < 1):
                raise ValueError(f"Invalid finalized audit provenance for {key(row)}")
        data = {
            "audit_database.sql": ("\n".join(audit.db.iterdump()) + "\n").encode("utf-8"),
            "audit_evaluation.json": (directory / "audit_evaluation.json").read_bytes(),
            "audit_labels_and_predictions.csv": (directory / "audit_labels_and_predictions.csv").read_bytes(),
            "confident_audit.csv": (root / "full_processing" / "confident_audit.csv").read_bytes(),
            "verification.json": (directory / "verification.json").read_bytes(),
        }
        if json.loads(data["audit_evaluation.json"]) != report:
            raise ValueError("Saved audit evaluation differs from the sealed labels")
        exported = [{name: str(value) for name, value in row.items()} for row in rows]
        if csv_rows(directory / "audit_labels_and_predictions.csv") != exported:
            raise ValueError("Saved audit CSV differs from the sealed labels or frozen predictions")
        if json.loads(data["verification.json"]) != source:
            raise ValueError("The saved source receipt differs from the audit checkpoint")

    hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in data.items()}
    provenance = {
        "sealed_at": report["sealed_at"], "sample_sha256": report["sample_sha256"],
        "prediction_checkpoint_sha256": receipt["checkpoint_sha256_at_verification"],
        "full_report_commit": receipt["report_commit"], "full_report_sha256": receipt["report_sha256"],
        "files_sha256": hashes,
    }
    data["provenance.json"] = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snapshot.mkdir(exist_ok=True)
    for name, payload in data.items():
        path = snapshot / name
        try:
            with path.open("xb") as file:
                file.write(payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing finalized audit snapshot differs: {path}") from None
    return report, provenance
