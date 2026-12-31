"""Open independent blind MOSEv2 extent and occlusion review checkpoints."""

import argparse
from contextlib import closing
from html import escape
from http.server import HTTPServer
import io
import json
from pathlib import Path
import secrets
import sqlite3
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

from .mosev2_audit import BlindReviewStore, LABEL_SCHEMA, METADATA_SCHEMA
from .mosev2_audit_inputs import digest
from .mosev2_data import Track, annotated_view, read_mask
from .mosev2_review import LoopbackReviewHandler, document, view_png
from .mosev2_study import write_csv, write_json
from .mosev2_tracking_plan import STAGE_DIR, prepare_plan

SCHEMA = METADATA_SCHEMA + """
CREATE TABLE IF NOT EXISTS target (
    item INTEGER PRIMARY KEY, video_id TEXT NOT NULL, object_id INTEGER NOT NULL,
    evidence TEXT NOT NULL
);
""" + LABEL_SCHEMA
EXTENT = {
    "whole_person": "Whole person", "partially_visible_person": "Partially visible person",
    "isolated_body_part": "Isolated body part", "non_person": "Non-person", "unresolvable": "Unresolvable",
}
OCCLUSION = {
    "partial_occlusion": "Partial occlusion", "complete_occlusion": "Complete occlusion",
    "exit_reentry": "Exit and re-entry", "annotation_gap_or_mask_error": "Annotation gap or mask error",
    "unclear": "Unclear event",
}
EVENT_PAGE_SIZE = 8


class TrackingReview(BlindReviewStore):
    database_name = "review.sqlite3"
    schema = SCHEMA
    count_key = "targets"
    collection = "tracking review"
    kind = "extent"
    categories = EXTENT

    def initialize(self, source, dataset, targets):
        records = [(item, video, obj, evidence) for item, (video, obj, evidence) in enumerate(targets, 1)]
        if source["targets"] != len(records):
            raise ValueError("Review checkpoint size differs from the frozen selection")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            current = self.metadata("source")
            if current is not None:
                saved = [tuple(row) for row in self.db.execute("SELECT * FROM target ORDER BY item")]
                if current != source or self.metadata("dataset") != dataset or records != saved:
                    raise ValueError("The existing review differs from the frozen selection")
                return
            self.db.executemany("INSERT INTO target VALUES (?, ?, ?, ?)", records)
            self.db.executemany("INSERT INTO metadata VALUES (?, ?)", (
                ("source", json.dumps(source)), ("dataset", json.dumps(dataset)),
            ))

    def targets(self):
        return list(self.db.execute("""
            SELECT t.item, t.video_id, t.object_id, l.category FROM target t
            LEFT JOIN label l ON t.item = l.item ORDER BY t.item
        """))

    def finalized_rows(self):
        if self.metadata("sealed_at") is None:
            raise ValueError("Finalize all labels in this review before exporting")
        rows = [dict(row) for row in self.db.execute("""
            SELECT t.item, t.video_id, t.object_id, t.evidence, l.category AS human_label,
                   l.reviewer, l.note, l.reviewed_at, l.revision
            FROM target t JOIN label l ON l.item = t.item ORDER BY t.item
        """)]
        if len(rows) != self.metadata("source")["targets"]:
            raise ValueError("Finalized labels do not cover the selected targets")
        for row in rows:
            evidence = json.loads(row.pop("evidence"))
            if self.kind == "occlusion":
                row["first_event_frame"] = Path(evidence["frames"][evidence["start"]]).stem
                row["last_event_frame"] = Path(evidence["frames"][evidence["end"]]).stem
        return rows

    def export(self):
        rows = self.finalized_rows()
        path = self.directory / "labels.csv"
        write_csv(path, list(rows[0]), rows)
        receipt = {**self.metadata("source"), "sealed_at": self.metadata("sealed_at"), "labels_sha256": digest(path)}
        write_json(self.directory / "label_receipt.json", receipt)
        return receipt


class OcclusionReview(TrackingReview):
    kind = "occlusion"
    categories = OCCLUSION


def review_directory(stage, kind, batch=1):
    return stage / (f"extent_batch_{batch:02d}" if kind == "extent" else "occlusion")


def prepare(root):
    plan, evidence, windows = prepare_plan(root)
    stage = root / STAGE_DIR
    plan_path = stage / "selection.json"
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError("Existing frozen tracking selection differs from verified inputs")
    else:
        write_json(plan_path, plan)
    plan_sha256 = digest(plan_path)
    batch_reports = []
    for batch in plan["video_batches"]:
        videos = batch["videos"]
        targets = [(row["video_id"], oid, evidence[row["video_id"], oid])
                   for row in videos for oid in row["object_ids"]]
        number = batch["batch"]
        source = {"kind": "extent", "batch": number, "targets": len(targets), "selection_sha256": plan_sha256}
        with closing(TrackingReview(review_directory(stage, "extent", number), create=True)) as store:
            store.initialize(source, plan["dataset"], targets)
            progress = store.progress()
        previously_labeled = sum(row["prior_category_labels"] for row in videos)
        batch_reports.append({"batch": number, "videos": len(videos), "objects": len(targets),
                              "prior_category_labels": previously_labeled, "extent_labels": progress["labeled"]})
    targets = [(row["video_id"], int(row["object_id"]), json.dumps(window))
               for row, window in zip(plan["occlusion_sample"], windows, strict=True)]
    source = {"kind": "occlusion", "targets": len(targets), "selection_sha256": plan_sha256}
    with closing(OcclusionReview(review_directory(stage, "occlusion"), create=True)) as store:
        store.initialize(source, plan["dataset"], targets)
        event_progress = store.progress()
    return {"selection_sha256": plan_sha256, "batches": batch_reports, "occlusion": event_progress,
            "smoke_videos": len(plan["pretrained_smoke"]),
            "reserved_tracking_evaluation_videos": len(plan["future_tracking_evaluation_reserve"])}


def label_controls(store, item, row, token, page=0):
    current = store.categories.get(row["category"], "Pending")
    if store.metadata("sealed_at"):
        return f'<p>Saved label: <strong>{current}</strong> · Finalized</p>'
    buttons = " ".join(f'<button name="label" value="{code}">{label}</button>'
                       for code, label in store.categories.items())
    controls = f"""
    <form method="post" action="/label">
      <input type="hidden" name="token" value="{token}">
      <input type="hidden" name="item" value="{item}">
      <input type="hidden" name="page" value="{page}">
      <input type="hidden" name="revision" value="{row["revision"]}">
      <p>Saved label: <strong>{current}</strong></p>
      <p><label>Evidence note <input name="note" maxlength="500" value="{escape(row["note"] or "")}"></label></p>
      {buttons}
    </form>"""
    if store.next_pending() is None:
        controls += f"""
        <form method="post" action="/finalize">
          <input type="hidden" name="token" value="{token}">
          <input type="hidden" name="item" value="{item}">
          <p>All labels are saved. Finalization locks and exports this review.</p>
          <button name="confirm" value="yes">Finalize labels</button>
        </form>"""
    return controls


def item_nav(item, total, noun):
    previous = f'<a href="/?item={item - 1}">Previous {noun}</a>' if item > 1 else ""
    following = f'<a href="/?item={item + 1}">Next {noun}</a>' if item < total else ""
    return f'<nav aria-label="{noun} navigation">{previous}{following}<a href="/">Resume pending</a></nav>'


def extent_page(store, item, reviewer, token):
    row = store.review_item(item)
    track = Track.from_json(row["evidence"])
    targets = store.targets()
    video = targets[item - 1]["video_id"]
    videos = {}
    for target in targets:
        videos.setdefault(target["video_id"], []).append(target)
    members = videos[video]
    group = list(videos).index(video)
    jumps = []
    for index, (vid, records) in enumerate(videos.items(), 1):
        pending = next((record for record in records if record["category"] is None), records[0])
        saved = sum(record["category"] is not None for record in records)
        active = ' aria-current="page"' if vid == video else ""
        jumps.append(f'<a href="/?item={pending["item"]}"{active}>Video {index} · {saved}/{len(records)}</a>')
    objects = " ".join(f'<a href="/?item={target["item"]}"'
                       f'{" aria-current=page" if target["item"] == item else ""}>'
                       f'Object {target["object_id"]} · {"saved" if target["category"] else "pending"}</a>'
                       for target in members)
    pictures = "".join(
        f'<figure><img src="/view?item={item}&amp;frame={index}" width="720" height="320" loading="lazy" '
        'alt="Original frame with the selected mask highlighted and isolated crop">'
        f'<figcaption>Frame {escape(view.frame)}</figcaption></figure>'
        for index, view in enumerate(track.views)
    )
    progress = store.progress()
    batch = store.metadata("source")["batch"]
    return document(f"""
    <h1>Blind person extent review · Batch {batch}</h1>
    <p>{progress["labeled"]} of {progress["total"]} objects saved · Reviewer {escape(reviewer)}</p>
    <progress max="{progress["total"]}" value="{progress["labeled"]}" aria-label="Objects saved"></progress>
    <nav aria-label="Videos">{" ".join(jumps)}</nav>
    <h2>Video {group + 1} of {len(videos)} · {escape(video)} · Object {track.object_id}</h2>
    <nav aria-label="Objects in this video">{objects}</nav>
    {item_nav(item, len(targets), "object")}
    <section>
      <p>Use Whole person if a view shows the person substantially in full. Choose Partially visible person
      when the views identify the person but show only part of their extent. Choose Isolated body part
      for a limb or other part that is itself the annotated target. Evaluate the highlighted mask.</p>
      {label_controls(store, item, row, token)}
    </section>
    <div class="grid">{pictures or "<p>No indexed mask view is available. Use Unresolvable.</p>"}</div>
    """, "Blind person extent review")


def event_page(store, item, page, reviewer, token):
    row = store.review_item(item)
    evidence = json.loads(row["evidence"])
    frames = evidence["frames"]
    pages = (len(frames) + EVENT_PAGE_SIZE - 1) // EVENT_PAGE_SIZE
    if not 0 <= page < pages:
        raise IndexError("Event frame page is unavailable")
    progress = store.progress()
    first = page * EVENT_PAGE_SIZE
    last = min(len(frames), first + EVENT_PAGE_SIZE)
    pictures = []
    for index in range(first, last):
        phase = "Before" if index < evidence["start"] else "After" if index > evidence["end"] else "During"
        url = f"/view?item={item}&amp;frame={index}"
        pictures.append(f'<figure><a href="{url}"><img src="{url}" loading="lazy" width="1200" height="380" '
                        'alt="RGB at left and indexed-mask overlay at right"></a>'
                        f'<figcaption>{phase} · {escape(frames[index])} · sequence frame '
                        f'{evidence["first_ordinal"] + index + 1}</figcaption></figure>')
    blocks = "".join(f'<a href="/?item={item}&amp;page={index}"'
                     f'{" aria-current=page" if index == page else ""}>{index + 1}</a>'
                     for index in range(pages))
    in_event, after = evidence["start"] // EVENT_PAGE_SIZE, (evidence["end"] + 1) // EVENT_PAGE_SIZE
    target = store.targets()[item - 1]
    return document(f"""
    <h1>Occlusion event review</h1>
    <p>{progress["labeled"]} of {progress["total"]} events saved · Reviewer {escape(reviewer)}</p>
    <progress max="{progress["total"]}" value="{progress["labeled"]}" aria-label="Events saved"></progress>
    <h2>Event {item} of {progress["total"]} · {escape(target["video_id"])} · Object {target["object_id"]}</h2>
    {item_nav(item, progress["total"], "event")}
    <section>
      <p>Use the RGB view to judge what happened to the person. Use the overlay to check the indexed mask.
      A missing mask alone does not establish occlusion. Choose Unclear if several causes fit without
      enough visual evidence. Note any changes in cause or visibility during the interval.</p>
      {label_controls(store, item, row, token, page)}
    </section>
    <nav aria-label="Event phases">
      <a href="/?item={item}">Before</a>
      <a href="/?item={item}&amp;page={in_event}">First during</a>
      <a href="/?item={item}&amp;page={after}">First after</a>
    </nav>
    <p>Consecutive annotated frames {first + 1}–{last} of {len(frames)} in this window.</p>
    <nav aria-label="Consecutive frame pages">{blocks}</nav>
    <div class="grid">{"".join(pictures)}</div>
    """, "Occlusion event review")


def event_png(dataset, target, frame):
    video, object_id = target["video_id"], target["object_id"]
    with Image.open(dataset.images / video / frame) as file:
        rgb = file.convert("RGB")
    labels = read_mask(dataset.masks / video / (Path(frame).stem + ".png"))
    if labels.shape != (rgb.height, rgb.width):
        raise ValueError(f"RGB and mask dimensions differ for {frame}")
    mask = Image.fromarray(labels == object_id).convert("L")
    overlay = annotated_view(rgb, mask) if mask.getbbox() else ImageOps.grayscale(rgb).convert("RGB")
    output = Image.new("RGB", (1200, 380), (23, 30, 42))
    for index, panel in enumerate((rgb, overlay)):
        panel = ImageOps.contain(panel, (594, 380), Image.Resampling.LANCZOS)
        output.paste(panel, (index * 600 + (600 - panel.width) // 2, (380 - panel.height) // 2))
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return buffer.getvalue()


def review_server(dataset, store, reviewer, port):
    token = secrets.token_urlsafe(32)

    class Handler(LoopbackReviewHandler):
        def do_GET(self):
            if not self.trusted_host():
                return
            route = urlsplit(self.path)
            params = parse_qs(route.query)
            try:
                item = int(params.get("item", [store.next_pending() or 1])[0])
                if route.path == "/":
                    page = int(params.get("page", [0])[0])
                    body = (extent_page(store, item, reviewer, token) if store.kind == "extent"
                            else event_page(store, item, page, reviewer, token))
                    self.reply(body.encode(), "text/html; charset=utf-8")
                elif route.path == "/view":
                    index = int(params["frame"][0])
                    if index < 0:
                        raise IndexError
                    evidence = store.review_item(item)["evidence"]
                    if store.kind == "extent":
                        picture = view_png(dataset, Track.from_json(evidence), index)
                    else:
                        frame = json.loads(evidence)["frames"][index]
                        picture = event_png(dataset, store.targets()[item - 1], frame)
                    self.reply(picture, "image/png")
                else:
                    self.send_error(404)
            except (IndexError, KeyError):
                self.send_error(404, "Review item or frame unavailable")
            except (OSError, ValueError) as error:
                self.send_error(400, str(error))

        def do_POST(self):
            if not self.trusted_host():
                return
            route = urlsplit(self.path).path
            if route not in {"/label", "/finalize"}:
                self.send_error(404)
                return
            try:
                data = self.read_form(token)
                if data is None:
                    return
                item = int(data["item"][0])
                store.review_item(item)
                page = int(data.get("page", [0])[0])
                if route == "/finalize":
                    if data.get("confirm") != ["yes"]:
                        raise ValueError("Explicit finalization is required")
                    store.seal()
                    store.export()
                else:
                    revision = int(data["revision"][0])
                    store.save_label(item, data["label"][0], reviewer, data.get("note", [""])[0], revision)
                    if revision == 0:
                        item, page = store.next_pending(after=item) or item, 0
                self.send_response(303)
                self.send_header("Location", f"/?item={item}&page={page}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            except (KeyError, OSError, ValueError, sqlite3.Error) as error:
                self.send_error(400, str(error))

    return HTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mosev2_person"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    for command in ("review-videos", "review-occlusion"):
        review = commands.add_parser(command)
        review.add_argument("--reviewer", required=True)
        review.add_argument("--port", type=int, default=8768 if command == "review-videos" else 8769)
        if command == "review-videos":
            review.add_argument("--batch", type=int, choices=range(1, 6), default=1)
    export = commands.add_parser("export")
    export.add_argument("kind", choices=("extent", "occlusion"))
    export.add_argument("--batch", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    try:
        if args.command == "prepare":
            print(json.dumps(prepare(root), indent=2))
            return 0
        extent = args.command == "review-videos" or (args.command == "export" and args.kind == "extent")
        kind = "extent" if extent else "occlusion"
        stage = root / STAGE_DIR
        store_type = TrackingReview if extent else OcclusionReview
        with closing(store_type(review_directory(stage, kind, getattr(args, "batch", 1)),
                                read_only=args.command == "export")) as store:
            if store.metadata("source")["selection_sha256"] != digest(stage / "selection.json"):
                raise ValueError("The review checkpoint does not match the frozen tracking selection")
            if args.command == "export":
                print(json.dumps(store.export(), indent=2))
                return 0
            if not args.reviewer.strip() or not 0 <= args.port <= 65535:
                raise ValueError("Provide a nonempty reviewer ID and a valid port")
            with review_server(store.dataset(), store, args.reviewer, args.port) as server:
                print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MOSEv2 tracking review: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
