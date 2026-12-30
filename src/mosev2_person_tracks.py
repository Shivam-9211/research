"""Measure mask visibility for human-confirmed MOSEv2 person tracks."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .mosev2_audit_inputs import key
from .mosev2_data import IMAGE_SUFFIXES, frame_order, mask_pixel_counts

PARTIAL_LOW = 0.50
PARTIAL_SHOULDER = 0.75
PARTIAL_MIN_FRAMES = 2


def distribution(values):
    if not values:
        return None
    return dict(zip(("min", "p25", "median", "p75", "max"),
                    np.percentile(values, [0, 25, 50, 75, 100]).tolist()))


def runs(values):
    """Yield start and inclusive end indices for contiguous true values."""
    start = None
    for index, active in enumerate([*values, False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            yield start, index - 1
            start = None


def describe_track(row, stems, areas):
    visible = [index for index, pixels in enumerate(areas) if pixels]
    if len(visible) != row["visible_frames"] or not visible:
        raise ValueError(f"Indexed visibility differs from the frozen evidence for {key(row)}")
    first, last = visible[0], visible[-1]
    span = last - first + 1
    positive_areas = [areas[index] for index in visible]
    stats = distribution(positive_areas)
    track = {
        "video_id": row["video_id"], "object_id": row["object_id"],
        "label_source": row["label_source"], "clip_frames": len(stems),
        "first_visible_frame": stems[first], "last_visible_frame": stems[last],
        "visible_span_frames": span, "visible_frames": len(visible),
        "clip_visibility_fraction": len(visible) / len(stems),
        "span_visibility_fraction": len(visible) / span,
        "leading_absence_frames": first, "trailing_absence_frames": len(stems) - last - 1,
        "longest_visible_run_frames": max(end - start + 1 for start, end in runs(areas)),
        "min_area_px": stats["min"], "p25_area_px": stats["p25"], "median_area_px": stats["median"],
        "p75_area_px": stats["p75"], "max_area_px": stats["max"],
        "max_to_min_area_ratio": stats["max"] / stats["min"],
    }
    events = []
    for start, end in runs([not area for area in areas]):
        if first < start and end < last:
            events.append(("complete_visibility_gap_proxy", start, end))
    for start, end in runs([0 < area <= PARTIAL_LOW * stats["median"] for area in areas]):
        if (first < start and end < last and end - start + 1 >= PARTIAL_MIN_FRAMES
                and min(areas[start - 1], areas[end + 1]) >= PARTIAL_SHOULDER * stats["median"]):
            events.append(("partial_area_dip_proxy", start, end))
    records = [{
        "video_id": row["video_id"], "object_id": row["object_id"], "event_type": kind,
        "before_frame": stems[start - 1], "first_event_frame": stems[start],
        "last_event_frame": stems[end], "after_frame": stems[end + 1],
        "event_length_frames": end - start + 1,
        "before_to_after_frame_steps": end - start + 2,
        "before_area_px": areas[start - 1], "after_area_px": areas[end + 1],
        "minimum_event_area_px": min(areas[start:end + 1]),
    } for kind, start, end in sorted(events, key=lambda event: event[1])]
    counts = Counter(event["event_type"] for event in records)
    track["internal_gap_count"] = counts["complete_visibility_gap_proxy"]
    track["partial_area_dip_count"] = counts["partial_area_dip_proxy"]
    return track, records


def inspect_tracks(dataset, manifest):
    confirmed = defaultdict(list)
    video_targets = defaultdict(list)
    for row in manifest:
        video_targets[row["video_id"]].append(row)
        if row["human_label"] == "person":
            confirmed[row["video_id"]].append(row)

    tracks, events, frame_records, videos = [], [], [], []
    for video_id, rows in sorted(confirmed.items()):
        object_frames = dataset.object_frames(video_id)
        mask_stems = {path.stem for path in (dataset.masks / video_id).glob("*.png")}
        frames = {Path(frame).stem for group in object_frames.values() for frame in group}
        rgb = Counter(path.stem for path in (dataset.images / video_id).iterdir()
                      if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if (frames != mask_stems or dict(rgb) != dict.fromkeys(frames, 1)
                or len(frames) != dataset.videos[video_id].get("length", len(frames))):
            raise ValueError(f"{video_id}: RGB, masks and metadata disagree on the annotation timeline")

        stems = sorted(frames, key=frame_order)
        series = {row["object_id"]: [] for row in rows}
        simultaneous = []
        for stem in stems:
            counts = mask_pixel_counts(dataset.masks / video_id / f"{stem}.png", series)
            for object_id, values in series.items():
                values.append(counts.get(object_id, 0))
            simultaneous.append(sum(values[-1] > 0 for values in series.values()))

        targets = video_targets[video_id]
        videos.append({
            "video_id": video_id, "annotated_frames": len(stems),
            "confirmed_person_tracks": len(rows), "annotated_targets": len(targets),
            "resolved_targets": sum(row["human_label"] in ("person", "non-person") for row in targets),
            "peak_concurrent_confirmed_people": max(simultaneous),
            "frames_with_multiple_confirmed_people": sum(count >= 2 for count in simultaneous),
        })
        for row in rows:
            areas = series[row["object_id"]]
            track, intervals = describe_track(row, stems, areas)
            tracks.append(track)
            events.extend(intervals)
            frame_records.extend({
                "video_id": video_id, "object_id": row["object_id"], "frame": stem,
                "frame_ordinal": index, "area_px": area,
            } for index, (stem, area) in enumerate(zip(stems, areas)))
    return tracks, events, frame_records, videos


def summarize_tracks(tracks, events, frames, videos):
    by_type = defaultdict(list)
    for row in events:
        by_type[row["event_type"]].append(row)
    return {
        "confirmed_person_tracks": len(tracks), "unique_videos": len(videos),
        "tracks_by_source": dict(Counter(row["label_source"] for row in tracks)),
        "videos_with_multiple_confirmed_tracks": sum(row["confirmed_person_tracks"] >= 2 for row in videos),
        "videos_with_simultaneously_visible_confirmed_people": sum(
            row["frames_with_multiple_confirmed_people"] > 0 for row in videos
        ),
        "videos_with_all_annotated_targets_resolved": sum(
            row["resolved_targets"] == row["annotated_targets"] for row in videos
        ),
        "mask_timeline_rows": len(frames),
        "visible_mask_rows": sum(row["area_px"] > 0 for row in frames),
        "pooled_clip_visibility_fraction": sum(row["area_px"] > 0 for row in frames) / len(frames),
        "pooled_span_visibility_fraction": (sum(row["visible_frames"] for row in tracks)
                                            / sum(row["visible_span_frames"] for row in tracks)),
        "tracks_with_leading_absence": sum(row["leading_absence_frames"] > 0 for row in tracks),
        "tracks_with_trailing_absence": sum(row["trailing_absence_frames"] > 0 for row in tracks),
        "track_distributions": {
            field: distribution([row[field] for row in tracks])
            for field in ("clip_frames", "visible_frames", "visible_span_frames", "clip_visibility_fraction",
                          "span_visibility_fraction", "longest_visible_run_frames", "median_area_px",
                          "max_to_min_area_ratio")
        },
        "occlusion_proxies": {
            kind: {
                "events": len(rows), "tracks": len({key(row) for row in rows}),
                "duration_frames": distribution([row["event_length_frames"] for row in rows]),
                "before_to_after_frame_steps": distribution([row["before_to_after_frame_steps"] for row in rows]),
            } for kind, rows in by_type.items()
        },
        "partial_area_rule": {"low_median_fraction": PARTIAL_LOW, "shoulder_median_fraction": PARTIAL_SHOULDER,
                              "min_consecutive_frames": PARTIAL_MIN_FRAMES},
        "confirmed_occlusion_annotation_source": None,
        "time_unit": "Frames on the annotated clip timeline. No conversion to seconds.",
    }
