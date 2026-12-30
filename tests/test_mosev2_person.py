import csv
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pytest
from PIL import Image

from src import mosev2_person
from src.mosev2_clip import summarize
from src.mosev2_data import Dataset, masked_crop
from src.mosev2_study import Study


def make_video(root, video_id, object_id=3, widths=(5, 0, 8, 9, 4), indexed=True):
    images = root / "JPEGImages" / video_id
    masks = root / "Annotations" / video_id
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    names = []
    for index, width in enumerate(widths):
        stem = f"{index:05d}"
        rgb = np.zeros((24, 24, 3), dtype=np.uint8)
        rgb[:, :, 2] = 255
        rgb[3:21, 3:3 + width] = [255, 0, 0]
        Image.fromarray(rgb).save(images / f"{stem}.png")
        labels = np.zeros((24, 24), dtype=np.uint8 if indexed else np.uint16)
        labels[3:21, 3:3 + width] = object_id
        labels[0, 0] = 7
        mask = Image.fromarray(labels)
        if indexed:
            # Two palette entries render to the same RGB color, but their object IDs differ.
            mask.putpalette([24] * 768)
        mask.save(masks / f"{stem}.png")
        names.append(f"{stem}.png")
    return {"frames": names, "objects": [object_id, 7, 13]}


def digest_tree(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_mask_ids_visibility_and_crop(tmp_path):
    indexed = make_video(tmp_path, "indexed", widths=(5, 1, 0, 8, 7, 9, 4))
    wide_ids = make_video(tmp_path, "uint16", object_id=1001, indexed=False)
    metadata = {"videos": {"indexed": indexed, "uint16": wide_ids}}
    (tmp_path / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    dataset = Dataset(tmp_path)
    target, other, absent = dataset.scan("indexed")
    assert (target.object_id, target.visible_frames, len(target.views)) == (3, 6, 4)
    assert [view.frame for view in target.views] == [
        "00000.png", "00003.png", "00004.png", "00005.png",
    ]
    assert (other.object_id, other.views[0].pixels) == (7, 1)
    assert (absent.object_id, absent.visible_frames, absent.views) == (13, 0, [])
    target16 = dataset.scan("uint16")[-1]
    assert target16.object_id == 1001 and target16.visible_frames == 4
    crop = masked_crop(*dataset.load_view(target16.views[0], target16.object_id))
    assert crop.size == (18, 18)
    pixels = np.asarray(crop)
    assert (pixels == [255, 0, 0]).all(axis=2).sum() == target16.views[0].pixels
    assert not (pixels == [0, 0, 255]).all(axis=2).any()
    result = summarize([0.9, 0.1, 0.7, 0.5], target.views, 0.8)
    assert result["predicted_category"] == "person"
    assert set(result["review_reasons"]) == {"low_confidence", "frame_disagreement", "small_masks"}


@pytest.fixture
def pilot(tmp_path):
    dataset_root = tmp_path / "source"
    train = dataset_root / "extracted" / "train" / "train"
    shared = make_video(train, "video-000", widths=(16,))
    metadata = {"videos": {f"video-{i:03d}": shared for i in range(101)}}
    source_images = train / "JPEGImages"
    source_masks = train / "Annotations"
    # Keep the synthetic fixtures portable on Windows and small on disk.
    for video_id in list(metadata["videos"])[1:]:
        for root in (source_images, source_masks):
            source = root / "video-000" / "00000.png"
            target = root / video_id / source.name
            target.parent.mkdir()
            target.write_bytes(source.read_bytes())
    archives = dataset_root / "archives"
    archives.mkdir()
    (archives / "meta_train.json").write_text(json.dumps(metadata), encoding="utf-8")
    output = tmp_path / "results"
    args = ["--dataset-root", str(dataset_root), "--output", str(output)]
    assert mosev2_person.main(args + ["prepare"]) == 0
    return args, dataset_root, output


def test_pilot_resume_blind_holdout_evaluation_and_manifests(pilot, monkeypatch, capsys):
    args, dataset_root, output = pilot
    source_files = digest_tree(dataset_root)
    plan = json.loads((output / "pilot_split.json").read_text(encoding="utf-8"))
    assert len(set(plan["development"])) == 80
    assert len(set(plan["holdout"])) == 20
    assert not set(plan["development"]) & set(plan["holdout"])
    assert mosev2_person.main(args + ["classify", "full"]) == 1
    assert mosev2_person.main(args + ["classify", "holdout"]) == 1
    assert mosev2_person.main(args + ["seal-holdout"]) == 1

    class Scorer:
        calls = 0
        stopped = False

        def __init__(self, *args):
            pass

        def score(self, crops):
            Scorer.calls += 1
            if Scorer.calls == 3 and not Scorer.stopped:
                Scorer.stopped = True
                raise KeyboardInterrupt
            # The large red target is a candidate person. The one-pixel target is not.
            return [0.95 if crop.width > 1 else 0.05 for crop in crops]

    monkeypatch.setattr(mosev2_person, "ClipScorer", Scorer)
    assert mosev2_person.main(args + ["classify", "development"]) == 130
    with closing(Study(output)) as study:
        assert study.completed("baseline", plan["development"][0])
        assert not study.completed("baseline", plan["development"][1])
    assert mosev2_person.main(args + ["classify", "development"]) == 0
    assert Scorer.calls == 161
    assert mosev2_person.main(args + ["classify", "development"]) == 0
    assert Scorer.calls == 161
    assert mosev2_person.main(args + ["classify", "holdout"]) == 1

    with closing(Study(output)) as study:
        for row in study.rows(None, "holdout"):
            # Deliberately assign known mismatches for verifying accounting.
            category = {3: "non-person", 7: "person", 13: "unresolvable"}[row["object_id"]]
            study.review(row["video_id"], row["object_id"], category, "synthetic-fixture", "")
    assert mosev2_person.main(args + ["seal-holdout"]) == 0
    targets = (output / "holdout_targets.csv").read_bytes()
    with closing(Study(output)) as study:
        with pytest.raises(ValueError, match="sealed"):
            study.review(plan["holdout"][0], 3, "person", "reviewer", "")
    assert mosev2_person.main(args + ["classify", "holdout"]) == 0
    assert mosev2_person.main(args + ["classify", "full"]) == 1
    assert mosev2_person.main(["--output", str(output), "evaluate", "holdout"]) == 0
    report = json.loads((output / "baseline" / "evaluation_holdout.json").read_text(encoding="utf-8"))
    assert (report["false_positive"], report["false_negative"], report["unresolvable_objects"]) == (20, 20, 20)
    assert len(report["errors_and_abstentions"]) == 40

    # Exercise the full-scope gate without touching any source data.
    assert mosev2_person.main(args + ["classify", "full"]) == 0
    capsys.readouterr()
    with monkeypatch.context() as patch:
        def unexpected_scan(*args):
            pytest.fail("A checkpointed video was scanned again")

        patch.setattr(Dataset, "scan", unexpected_scan)
        assert mosev2_person.main(args + ["prepare"]) == 0
    assert capsys.readouterr().out == "pilot evidence: 100 checkpointed, 0 newly scanned\n"
    assert mosev2_person.main(args + ["prepare", "--seed", "2"]) == 1
    assert mosev2_person.main(args + ["classify", "development", "--confidence-threshold", "0.9"]) == 1
    assert (output / "holdout_targets.csv").read_bytes() == targets
    assert digest_tree(dataset_root) == source_files
    with (output / "baseline" / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    report = json.loads((output / "baseline" / "manifest.json").read_text(encoding="utf-8"))
    assert len(report["objects"]) == len(rows) == 303
    assert {row["verification_status"] for row in rows} == {"verified", "unresolvable", "needs_review"}
    assert not list(output.rglob("*.png"))


def test_calibrated_run_resumes_cached_development_and_scores_holdout_separately(pilot, monkeypatch, capsys):
    args, _, output = pilot
    offline_args = ["--output", str(output), "--run", "calibrated"]
    plan = json.loads((output / "pilot_split.json").read_text(encoding="utf-8"))
    first, second = plan["development"][:2]
    holdout = plan["holdout"][0]

    class Scorer:
        calls = 0

        def __init__(self, *args):
            pass

        def score(self, crops):
            Scorer.calls += 1
            return [0.505 for _ in crops]

    monkeypatch.setattr(mosev2_person, "ClipScorer", Scorer)
    assert mosev2_person.main(args + ["classify", "development"]) == 0
    with closing(Study(output)) as study:
        assert study.run_config("baseline")["person_threshold"] == 0.50
        legacy = study.run_config("baseline")
        del legacy["person_threshold"]
        with study.db:
            study.db.execute("UPDATE run SET config = ? WHERE name = 'baseline'", (json.dumps(legacy),))
        study.review(first, 3, "non-person", "synthetic-fixture", "preserve this label")
        study.export("baseline")
        manual = [tuple(row) for row in study.db.execute("SELECT * FROM manual")]
        original_predictions = [tuple(row) for row in study.db.execute(
            "SELECT * FROM prediction WHERE run = 'baseline' ORDER BY video_id, object_id"
        )]
    baseline = digest_tree(output / "baseline")
    assert mosev2_person.main(args + ["classify", "development", "--person-threshold", "0.50"]) == 0
    assert Scorer.calls == 160
    assert digest_tree(output / "baseline") == baseline

    visited = []
    original_scores = Study.development_scores
    original_save = Study.save_predictions
    interrupted = False

    def track_scores(study, run, video):
        assert run == "baseline" and video in plan["development"]
        visited.append(video)
        return original_scores(study, run, video)

    def interrupt_save(study, run, video, predictions):
        nonlocal interrupted
        if video == second and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        original_save(study, run, video, predictions)

    def unexpected_inference(*args):
        pytest.fail("Cached development classification opened source inputs or loaded CLIP")

    with monkeypatch.context() as patch:
        patch.setattr(mosev2_person, "inputs", unexpected_inference)
        patch.setattr(mosev2_person, "ClipScorer", unexpected_inference)
        patch.setattr(Study, "development_scores", track_scores)
        patch.setattr(Study, "save_predictions", interrupt_save)
        assert mosev2_person.main(offline_args + [
            "classify", "development", "--reuse-scores-from", "baseline",
            "--person-threshold", "0.51", "--confidence-threshold", "0.85",
        ]) == 130
        with closing(Study(output)) as study:
            assert study.completed("calibrated", first)
            assert not study.completed("calibrated", second)
            assert study.run_config("calibrated") == {
                **legacy, "person_threshold": 0.51, "confidence_threshold": 0.85,
                "development_score_source": "baseline",
            }
        assert mosev2_person.main(offline_args + ["classify", "development"]) == 0
        assert visited == [first, second, *plan["development"][1:]]
        assert mosev2_person.main(offline_args + ["classify", "development"]) == 0
        assert len(visited) == 81
        assert mosev2_person.main(offline_args + ["classify", "development", "--person-threshold", "0.52"]) == 1

    with closing(Study(output)) as study:
        assert study.run_config("baseline") == legacy
        assert [tuple(row) for row in study.db.execute(
            "SELECT * FROM prediction WHERE run = 'baseline' ORDER BY video_id, object_id"
        )] == original_predictions
        assert [tuple(row) for row in study.db.execute("SELECT * FROM manual")] == manual
        assert original_scores(study, "calibrated", holdout) == {}
        assert study.setting("holdout_run") is None
        assert not list(study.rows("calibrated", "holdout", predictions_only=True))
    assert Scorer.calls == 160
    assert digest_tree(output / "baseline") == baseline
    manifest = json.loads((output / "calibrated" / "manifest.json").read_bytes())
    assert {row["split"] for row in manifest["objects"]} == {"development"}
    assert {row["predicted_category"] for row in manifest["objects"]} == {"non-person", None}
    assert next(row for row in manifest["objects"] if row["object_id"] == 3)["confidence"] == 0.495

    calibrated_args = args + ["--run", "calibrated"]
    assert mosev2_person.main(calibrated_args + ["classify", "holdout"]) == 1
    assert "run seal-holdout first" in capsys.readouterr().err
    assert Scorer.calls == 160
    with pytest.raises(SystemExit) as error:
        mosev2_person.main(calibrated_args + ["classify", "holdout", "--reuse-scores-from", "baseline"])
    assert error.value.code == 2
    with closing(Study(output)) as study:
        for row in study.rows(None, "holdout"):
            study.review(row["video_id"], row["object_id"], "non-person", "synthetic-fixture", "")
    assert mosev2_person.main(args + ["seal-holdout"]) == 0
    monkeypatch.setattr(Study, "development_scores", unexpected_inference)
    assert mosev2_person.main(calibrated_args + ["classify", "holdout"]) == 0
    assert Scorer.calls == 200
    assert mosev2_person.main(offline_args + ["evaluate", "holdout"]) == 0
    evaluation = json.loads((output / "calibrated" / "evaluation_holdout.json").read_bytes())
    assert (evaluation["true_negative"], evaluation["false_positive"]) == (40, 0)
    assert evaluation["config"]["person_threshold"] == 0.51
    assert evaluation["config"]["confidence_threshold"] == 0.85
    with closing(Study(output)) as study:
        assert study.completed("calibrated", holdout)
        assert original_scores(study, "calibrated", holdout) == {}
    assert mosev2_person.main(args + ["classify", "holdout"]) == 1
    assert mosev2_person.main(calibrated_args + ["classify", "holdout"]) == 0
    assert Scorer.calls == 200
    assert digest_tree(output / "baseline") == baseline


def test_review_http_shows_blind_evidence_and_saves_label(pilot):
    args, _, output = pilot
    process = subprocess.Popen(
        [sys.executable, "-m", "src.mosev2_person", *args, "review", "holdout",
         "--reviewer", "ui-test", "--port", "0"],
        cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        assert process.stdout is not None
        startup = process.stdout.readline()
        match = re.search(r"http://[^ ]+", startup)
        assert match, startup
        url = match.group()
        with urlopen(url, timeout=10) as response:
            body = response.read().decode("utf-8")
            assert response.headers["Cache-Control"] == "no-store"
        assert "Blind holdout review" in body and "CLIP candidate" not in body
        image = html.unescape(re.search(r'<img src="([^"]+)', body)[1])
        with urlopen(url.rstrip("/") + image, timeout=10) as response:
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        data = dict(re.findall(r'type="hidden" name="([^"]+)" value="([^"]+)"', body))
        bad = {**data, "token": "invalid", "label": "person"}
        with pytest.raises(HTTPError) as error:
            urlopen(url, urlencode(bad).encode(), timeout=10)
        assert error.value.code == 403
        with urlopen(url, urlencode({**data, "label": "person", "note": "test"}).encode(), timeout=10) as response:
            next_url = response.url
            next_body = response.read().decode("utf-8")
        next_data = dict(re.findall(r'type="hidden" name="([^"]+)" value="([^"]+)"', next_body))
        assert (next_data["video"], next_data["object"]) != (data["video"], data["object"])
        with urlopen(next_url, urlencode({**next_data, "label": "non-person"}).encode(), timeout=10):
            pass
        with closing(Study(output)) as study:
            records = study.db.execute("SELECT category, reviewer, note FROM manual").fetchall()
            assert [tuple(record) for record in records] == [
                ("person", "ui-test", "test"), ("non-person", "ui-test", ""),
            ]
    finally:
        process.terminate()
        process.communicate(timeout=10)
