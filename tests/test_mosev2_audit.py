import io
import json
import re
from contextlib import closing, contextmanager
from queue import Queue
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image, ImageDraw
import pytest

from src.mosev2_audit import Audit, evaluate
from src.mosev2_audit_inputs import priority_plan
from src.mosev2_audit_review import audit_server
from src.mosev2_data import Track, View


class FixtureFrames:
    @staticmethod
    def load_view(view, object_id):
        image = Image.new("RGB", (32, 24), (200, 20, 40))
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).rectangle((8, 6, 20, 18), fill=255)
        return image, mask


@contextmanager
def http_audit(directory):
    ready = Queue()

    def serve():
        with closing(Audit(directory)) as audit, audit_server(FixtureFrames(), audit, "synthetic-reviewer", 0) as server:
            ready.put(server)
            server.serve_forever()

    thread = Thread(target=serve, daemon=True)
    thread.start()
    server = ready.get(timeout=10)
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join(timeout=10)


def fetch(url, form=None):
    with urlopen(url, data=urlencode(form).encode() if form is not None else None, timeout=10) as response:
        return response.read()


def test_blind_review_persists_corrects_and_reveals_only_on_seal(tmp_path):
    labels = ["person", "non-person", "non-person", "non-person", "person", "unresolvable"]
    sample = []
    evidence = {}
    for i in range(len(labels)):
        person = i < 2
        video = f"synthetic-{i}"
        sample.append({
            "video_id": video, "object_id": 1, "predicted_category": "person" if person else "non-person",
            "confidence": 0.913 if person else 0.967, "audit_confidence_band": "medium" if person else "high",
            "audit_stratum_population": 80 if person else 20, "audit_stratum_sample": 2 if person else 4,
        })
        evidence[video, 1] = Track(1, 2, [
            View(f"{j:05}.jpg", f"{video}/{j}.jpg", f"{video}/{j}.png", 169) for j in range(2)
        ]).as_json()
    source = {"audit_targets": 6, "confident_population": 100, "report_sha256": "fixture-report",
              "artifact_sha256": {"full_processing/confident_audit.csv": "fixture-sample"}}
    with closing(Audit(tmp_path, create=True)) as audit:
        audit.initialize(source, {"fixture": True}, sample, evidence)
        order = {row["video_id"]: row["item"] for row in audit.db.execute("SELECT video_id,item FROM target")}
        assert audit.progress() == {"total": 6, "labeled": 0, "sealed_at": None}
        with pytest.raises(ValueError, match="locked"):
            evaluate(audit)
    first = order["synthetic-0"]
    with http_audit(tmp_path) as base:
        body = fetch(base + f"?item={first}").decode()
        assert "CLIP candidate" not in body and "0.913" not in body and "synthetic-0" not in body
        assert body.count("<img ") == 2
        assert "Previous" in body or first == 1
        assert "Next" in body or first == len(labels)
        for view in (0, 1):
            with Image.open(io.BytesIO(fetch(base + f"view?item={first}&view={view}"))) as image:
                assert image.size == (720, 320)
        token = re.search(r'name="token" value="([^"]+)"', body)[1]
        with pytest.raises(HTTPError) as prematurity:
            fetch(base + "finalize", {"token": token, "confirm": "yes"})
        assert prematurity.value.code == 400
        with pytest.raises(HTTPError) as denied:
            fetch(base + "results")
        assert denied.value.code == 403
        form = {"token": token, "item": first, "revision": 0, "label": "unresolvable"}
        with pytest.raises(HTTPError) as invalid_token:
            fetch(base + "label", {**form, "token": "invalid"})
        assert invalid_token.value.code == 403
        fetch(base + "label", form)

    with closing(Audit(tmp_path, create=True)) as audit:
        audit.initialize(source, {"fixture": True}, sample, evidence)
        assert audit.progress()["labeled"] == 1
        assert {row["video_id"]: row["item"] for row in audit.db.execute("SELECT video_id,item FROM target")} == order
    with http_audit(tmp_path) as base:
        body = fetch(base + f"?item={first}").decode()
        assert "Saved label: Unresolvable" in body and "CLIP candidate" not in body
        token = re.search(r'name="token" value="([^"]+)"', body)[1]
        with pytest.raises(HTTPError) as stale:
            fetch(base + "label", {**form, "token": token, "label": "person"})
        assert stale.value.code == 400
        for i, label in enumerate(labels):
            fetch(base + "label", {"token": token, "item": order[f"synthetic-{i}"],
                                   "revision": 1 if i == 0 else 0, "label": label})
        body = fetch(base).decode()
        assert "6 of 6 labels saved" in body and "Finalize and reveal results" in body
        assert "CLIP candidate" not in body
        assert not (tmp_path / "audit_evaluation.json").exists()
        assert b"Finalized confident audit" in fetch(base + "finalize", {"token": token, "confirm": "yes"})
        body = fetch(base + f"?item={first}").decode()
        assert "CLIP candidate: Person" in body and "0.913 confidence" in body
        assert "Saved label: Person" in body
        with pytest.raises(HTTPError) as sealed:
            fetch(base + "label", {**form, "token": token, "revision": 2, "label": "non-person"})
        assert sealed.value.code == 400

    report = json.loads((tmp_path / "audit_evaluation.json").read_bytes())
    observed, weighted = report["observed"], report["population_weighted_estimate"]
    assert (observed["true_positive"], observed["true_negative"], observed["false_positive"],
            observed["false_negative"], observed["unresolvable"]) == (1, 2, 1, 1, 1)
    assert observed["agreement_on_resolved"] == 3 / 5
    assert (weighted["targets"], weighted["resolved"], weighted["unresolvable"]) == (100, 95, 5)
    assert weighted["agreement_on_resolved"] == 50 / 95
    assert weighted["agreement_lower_all_targets"] == 0.5
    assert weighted["agreement_upper_all_targets"] == 0.55
    assert {row["outcome"] for row in report["errors"]} == {"false_positive", "false_negative"}
    assert (tmp_path / "audit_labels_and_predictions.csv").is_file()


def test_uncertainty_plan_prioritizes_each_predicted_category():
    cases = [
        ("near", "person", ["low_confidence"], 0.515),
        ("missing-view", "non-person", ["single_visible_view"], 0.40),
        ("switch-pos", "person", ["frame_disagreement"], 0.63),
        ("switch-neg", "non-person", ["frame_disagreement"], 0.38),
        ("tail", "non-person", ["low_confidence"], 0.20),
    ]
    rows = [{"video_id": v, "object_id": "1", "predicted_category": category, "review_reasons": json.dumps(reasons)}
            for v, category, reasons, _ in cases]
    targets = {(v, 1): {"person_score": score} for v, _, _, score in cases}
    plan = priority_plan(rows, targets)
    assert [row["video_id"] for row in plan] == ["switch-neg", "switch-pos", "missing-view", "near", "tail"]
    assert [row["review_rank"] for row in plan] == list(range(1, 6))
