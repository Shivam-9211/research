"""Freeze MOSEv2 video, occlusion, and smoke-test selections."""

from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

from .mosev2_audit_inputs import csv_rows, digest, key
from .mosev2_data import Dataset, IMAGE_SUFFIXES, Track, frame_order
from .mosev2_full_report import connect_read_only

STAGE_DIR = "tracking_verification"
BATCH_SIZE = 10
SELECTION_VERSION = 1
# Sampled RGB frames and indexed-mask overlays were visually screened. These
# smoke windows carry no additional human category or event adjudication.
SMOKE_WINDOWS = (
    ("3y94xk68", (1,), "Short single reference track with a visibility interruption"),
    ("cftszh8m", (1, 2), "Co-visible pedestrian reference tracks with a passing vehicle"),
    ("ojjqpt11", (1, 2, 3), "Small co-visible pedestrian references in a dense crossing"),
)
EVENT_QUOTAS = {
    ("complete_visibility_gap_proxy", "1–3"): 4,
    ("complete_visibility_gap_proxy", "4–10"): 4,
    ("complete_visibility_gap_proxy", ">10"): 4,
    ("partial_area_dip_proxy", "2–3"): 3,
    ("partial_area_dip_proxy", "4+"): 3,
}


def ranking(purpose, value):
    return hashlib.sha256(f"mosev2-tracking-v{SELECTION_VERSION}:{purpose}:{value}".encode()).hexdigest()


def group_targets(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_id"]].append(row)
    return groups


def select_videos(groups, excluded):
    selections = []
    for video, targets in groups.items():
        if video in excluded or any(row["split"] != "full" for row in targets):
            continue
        candidates = [row["object_id"] for row in targets if
                      row["disposition"] == "unverified_high_confidence_candidate"
                      and row["predicted_category"] == "person"]
        if len(candidates) >= 2:
            selections.append({
                "video_id": video, "object_ids": sorted(row["object_id"] for row in targets),
                "qualifying_unverified_person_candidates": len(candidates),
                "prior_category_labels": sum(row["human_label"] is not None for row in targets),
            })
    selections.sort(key=lambda row: ranking("video-review", row["video_id"]))
    return [
        {"batch": offset // BATCH_SIZE + 1, "videos": selections[offset:offset + BATCH_SIZE]}
        for offset in range(0, len(selections), BATCH_SIZE)
    ]


def reserve_tracking_videos(video_rows, events, groups, excluded):
    with_gaps = {row["video_id"] for row in events if row["event_type"] == "complete_visibility_gap_proxy"}
    eligible = [row for row in video_rows
                if row["video_id"] not in excluded and row["resolved_targets"] == row["annotated_targets"]
                and all(target["split"] == "full" and (
                    target["human_label"] != "person" or target["label_source"] == "confident_audit"
                ) for target in groups[row["video_id"]])]
    reserve = []
    for group, label, count in ((with_gaps, "with_gap_proxy", 5),
                                (set(groups) - with_gaps, "without_gap_proxy", 3)):
        pool = sorted((row["video_id"] for row in eligible if row["video_id"] in group),
                      key=lambda vid: ranking("tracking-evaluation", vid))
        if len(pool) < count:
            raise ValueError(f"Insufficient videos for the tracking reserve stratum {label}")
        reserve.extend({"video_id": video, "selection_stratum": label} for video in pool[:count])
    return reserve


def event_stratum(row):
    length = int(row["event_length_frames"])
    kind = row["event_type"]
    if kind == "complete_visibility_gap_proxy":
        return kind, "1–3" if length <= 3 else "4–10" if length <= 10 else ">10"
    if kind == "partial_area_dip_proxy":
        return kind, "2–3" if length <= 3 else "4+"
    raise ValueError(f"Unknown visibility event {kind}")


def select_events(events, excluded):
    grouped = defaultdict(list)
    for row in events:
        if row["video_id"] not in excluded:
            grouped[event_stratum(row)].append(row)
    selected = []
    used = set()
    # Select the smallest strata first to maximize video diversity across the sample.
    for stratum in sorted(EVENT_QUOTAS, key=lambda value: len(grouped[value])):
        pool = sorted(grouped[stratum], key=lambda row: ranking("proxy-event", event_id(row)))
        for _ in range(EVENT_QUOTAS[stratum]):
            if not pool:
                raise ValueError(f"Insufficient candidate events in stratum {stratum}")
            index = next((i for i, row in enumerate(pool) if row["video_id"] not in used), 0)
            row = pool.pop(index)
            selected.append({**row, "duration_stratum": stratum[1]})
            used.add(row["video_id"])
    selected.sort(key=lambda row: ranking("event-review-order", event_id(row)))
    return selected


def event_id(row):
    return f"{row['video_id']}/{row['object_id']}/{row['first_event_frame']}/{row['last_event_frame']}"


def timeline(dataset, video):
    rgb = defaultdict(list)
    for path in (dataset.images / video).iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            rgb[path.stem].append(path.name)
    masks = {path.stem for path in (dataset.masks / video).glob("*.png")}
    if (not rgb or set(rgb) != masks or any(len(names) != 1 for names in rgb.values())
            or len(masks) != dataset.videos[video].get("length", len(masks))):
        raise ValueError(f"RGB and mask timelines disagree for {video}")
    return [rgb[stem][0] for stem in sorted(masks, key=frame_order)]


def event_evidence(dataset, row):
    frames = timeline(dataset, row["video_id"])
    ordinal = {Path(frame).stem: index for index, frame in enumerate(frames)}
    start, end = (ordinal[row[field]] for field in ("first_event_frame", "last_event_frame"))
    if (ordinal[row["before_frame"]] != start - 1 or ordinal[row["after_frame"]] != end + 1
            or end - start + 1 != int(row["event_length_frames"])):
        raise ValueError(f"Candidate event disagrees with the annotated timeline: {event_id(row)}")
    first, stop = max(0, start - 3), min(len(frames), end + 4)
    return {"frames": frames[first:stop], "first_ordinal": first, "start": start - first, "end": end - first}


def prepare_plan(root):
    scope = root / "verified_person_scope"
    receipt = json.loads((scope / "summary.json").read_bytes())
    names = ("person_training_scope.json", "confirmed_person_videos.csv", "person_visibility_events.csv")
    source_hashes = {name: digest(scope / name) for name in names}
    if any(receipt["output_sha256"][name] != sha for name, sha in source_hashes.items()):
        raise ValueError("The verified person scope differs from its saved output hashes")
    manifest = json.loads((scope / names[0]).read_bytes())
    holdout_plan = set(json.loads((root / "pilot_split.json").read_bytes())["holdout"])
    holdout_path = root / "full_processing" / "holdout_exclusions.csv"
    source_hashes["holdout_exclusions.csv"] = digest(holdout_path)
    if manifest["config"]["person_threshold"] != 0.51 or manifest["config"]["confidence_threshold"] != 0.85:
        raise ValueError("Frozen person and confidence thresholds differ")
    if (len(holdout_plan) != 20 or set(manifest["holdout_excluded"]) != holdout_plan
            or {row["video_id"] for row in csv_rows(holdout_path)} != holdout_plan
            or manifest["input_sha256"]["holdout_exclusions.csv"] != source_hashes["holdout_exclusions.csv"]):
        raise ValueError("The 20 classification holdout IDs must match all sources")
    groups = group_targets(manifest["objects"])
    if set(groups) & holdout_plan or any(row["split"] == "holdout" for row in manifest["objects"]):
        raise ValueError("Classification holdout leaked into the verified person scope")
    batches = select_videos(groups, holdout_plan)
    review_videos = {row["video_id"] for batch in batches for row in batch["videos"]}
    if len(review_videos) != 43:
        raise ValueError("The frozen verified scope must contain exactly 43 eligible videos")

    source_hashes["prediction_checkpoint.sqlite3"] = digest(root / "checkpoints.sqlite3")
    if source_hashes["prediction_checkpoint.sqlite3"] != manifest["input_sha256"]["prediction_checkpoint.sqlite3"]:
        raise ValueError("The frozen prediction checkpoint changed")
    video_rows = csv_rows(scope / names[1])
    events = csv_rows(scope / names[2])
    if Counter(row["event_type"] for row in events) != {
            "complete_visibility_gap_proxy": 188, "partial_area_dip_proxy": 21}:
        raise ValueError("The frozen proxy inventory must contain 188 gaps and 21 area dips")
    people = {key(row) for row in manifest["objects"] if row["human_label"] == "person"}
    if len({event_id(row) for row in events}) != len(events) or any(key(row) not in people for row in events):
        raise ValueError("Proxy events must be distinct and refer to confirmed person targets")
    with closing(connect_read_only(root)) as db:
        identity = json.loads(db.execute("SELECT value FROM settings WHERE key = 'dataset'").fetchone()[0])
        review_evidence = {key(row): row["payload"] for row in db.execute(
            "SELECT video_id, object_id, payload FROM evidence") if row["video_id"] in review_videos}
    dataset = Dataset(*(Path(identity[name]) for name in ("train_dir", "metadata", "images", "masks")))
    if dataset.identity != identity or identity["metadata_sha256"] != manifest["input_sha256"]["dataset_metadata.json"]:
        raise ValueError("The dataset differs from the verified person scope")
    expected = {(video, object_id) for video in review_videos for object_id in dataset.object_frames(video)}
    selected = {key(row): row for video in review_videos for row in groups[video]}
    if set(selected) != expected or set(review_evidence) != expected:
        raise ValueError("Selected videos must cover every annotated object")
    for target, evidence in review_evidence.items():
        track = Track.from_json(evidence)
        row = selected[target]
        if (track.object_id != target[1] or track.visible_frames != row["visible_frames"]
                or [view.frame for view in track.views] != row["sampled_frames"]):
            raise ValueError(f"Frozen evidence differs for {target}")

    smoke = []
    for video, objects, reason in SMOKE_WINDOWS:
        if video in holdout_plan or not set(objects).issubset(
                row["object_id"] for row in groups[video] if row["human_label"] == "person"):
            raise ValueError("Smoke references must be confirmed tracks outside classification holdout")
        frames = timeline(dataset, video)[:24]
        if len(frames) != 24 or any(Path(frame).suffix.lower() not in {".jpg", ".jpeg"} for frame in frames):
            raise ValueError(f"Expected the screened 24 JPEG frames for {video}")
        smoke.append({"video_id": video, "start_frame": 0, "frame_count": len(frames), "frames": frames,
                      "reference_object_ids": list(objects), "screening_note": reason})
    smoke_ids = {row["video_id"] for row in smoke}
    reserve = reserve_tracking_videos(video_rows, events, groups, holdout_plan | smoke_ids | review_videos)
    reserve_ids = {row["video_id"] for row in reserve}
    chosen_events = select_events(events, holdout_plan | reserve_ids)
    event_windows = [event_evidence(dataset, row) for row in chosen_events]
    return {
        "version": SELECTION_VERSION, "source_sha256": source_hashes, "dataset": identity,
        "independent_classification_holdout": sorted(holdout_plan),
        "video_batches": batches, "occlusion_sample": chosen_events,
        "pretrained_smoke": smoke, "future_tracking_evaluation_reserve": reserve,
    }, review_evidence, event_windows
