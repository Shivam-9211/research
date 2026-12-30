"""Local browser review of MOSEv2 evidence and manual verification."""

from contextlib import closing
import csv
import html
import io
import json
import secrets
import sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import islice
from urllib.parse import parse_qs, urlencode, urlsplit

from PIL import Image, ImageOps

from .mosev2_data import Track, annotated_view, masked_crop

STYLE = """
:root {color-scheme: dark; font: 16px system-ui; background: #151a22; color: #edf0f6;}
body {max-width: 1150px; margin: 0 auto; padding: 32px 24px;}
a {color: #9ad7ff;} nav {display: flex; flex-wrap: wrap; gap: 18px; margin: 14px 0;}
h1 {margin-bottom: 8px;} h2 {margin: 0 0 12px;} p {line-height: 1.5;}
.muted, figcaption {color: #b2bed2;} .grid {display: grid; gap: 14px;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 350px), 1fr));}
figure, section {background: #222a37; border: 1px solid #404c60; border-radius: 8px;
    padding: 14px; margin: 0 0 14px;}
img {display: block; width: 100%; height: auto; margin-bottom: 8px;}
input, button {font: inherit; padding: 8px; border-radius: 5px; border: 1px solid #71819b;}
input {width: min(100%, 420px); box-sizing: border-box;} button {cursor: pointer;}
form p {margin: 12px 0;} button[value="person"] {background: #9ad7ff; color: #101921;}
progress {width: min(100%, 400px); accent-color: #9ad7ff;}
table {border-collapse: collapse; margin: 12px 0;} th, td {text-align: left; padding: 8px 12px;
    border-bottom: 1px solid #404c60;}
@media (max-width: 450px) { th, td {padding: 6px;} }
"""


def page_link(index, queue):
    return "?" + urlencode({"item": index, "queue": queue})


def review_page(rows, index, queue, scope, token, sealed, browse_queues):
    escape = html.escape
    heading = "Blind holdout review" if scope == "holdout" else f"{scope.title()} review"
    tabs = " ".join(
        f'<a href="{escape(page_link(0, name))}" {"aria-current=true" if name == queue else ""}>'
        f'{label}</a>'
        for name, label in browse_queues.items()
    )
    header = f'<h1>{heading}</h1><nav aria-label="Review queues">{tabs}</nav>'
    if not rows:
        return document(header + '<p>No targets in this queue. Open All targets to revisit saved labels.</p>')
    row = rows[index]
    track = Track.from_json(row["evidence"])
    video_id = row["video_id"]
    next_link = escape(page_link((index + 1) % len(rows), queue))
    previous_link = escape(page_link((index - 1) % len(rows), queue))
    reviewer = f'<p>Saved label: <strong>{escape(row["manual"] or "Pending")}</strong></p>'
    model = ""
    frame_scores = []
    if scope != "holdout" and row["prediction"]:
        pred = json.loads(row["prediction"])
        frame_scores = pred["frame_scores"]
        category = escape(pred["predicted_category"] or "Abstained")
        confidence = pred["confidence"]
        score = f" · {confidence:.3f} confidence" if confidence is not None else ""
        reasons = escape(", ".join(reason.replace("_", " ") for reason in pred["review_reasons"]))
        model = f"<p>CLIP candidate: <strong>{category}</strong>{score}. {reasons}</p>"
    pictures = []
    for i, view in enumerate(track.views):
        query = escape(urlencode({"video": video_id, "object": track.object_id, "view": i}))
        score = f" · CLIP person score {frame_scores[i]:.3f}" if i < len(frame_scores) else ""
        pictures.append(
            f'<figure><img src="/view?{query}" width="720" height="320" '
            f'alt="Target highlighted in the frame, with its isolated crop on the right">'
            f'<figcaption>{escape(view.frame)} · {view.pixels:,} target pixels{score}</figcaption></figure>'
        )
    frames = "".join(pictures) or "<p>No metadata frame contains this mask ID.</p>"
    form = '<p>Holdout labels are sealed.</p>'
    if not sealed:
        form = f"""
        <form method="post" action="/">
          <input type="hidden" name="token" value="{token}">
          <input type="hidden" name="video" value="{escape(video_id)}">
          <input type="hidden" name="object" value="{track.object_id}">
          <input type="hidden" name="item" value="{index}">
          <input type="hidden" name="queue" value="{queue}">
          <p><label>Review note <input name="note" maxlength="500"
             value="{escape(row["note"] or "")}"></label></p>
          <button name="label" value="person">Person</button>
          <button name="label" value="non-person">Non-person</button>
          <button name="label" value="unresolvable">Unresolvable</button>
        </form>"""
    return document(header + f"""
        <nav aria-label="Target navigation">
          <a href="{previous_link}">Previous</a>
          <span>{index + 1} of {len(rows)} in this queue</span>
          <a href="{next_link}">Next</a>
        </nav>
        <section>
          <h2>{escape(video_id)} · Object {track.object_id}</h2>
          <p class="muted">{track.visible_frames:,} visible frames · mask overlay and isolated crop</p>
          {model}{reviewer}{form}
        </section>
        <div class="grid">{frames}</div>""")


def document(body, title="MOSEv2 person review"):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{html.escape(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>"""


def view_png(dataset, track, view_index):
    view = track.views[view_index]
    rgb, mask = dataset.load_view(view, track.object_id)
    annotated = ImageOps.contain(annotated_view(rgb, mask), (420, 320), Image.Resampling.LANCZOS)
    crop = ImageOps.contain(masked_crop(rgb, mask), (290, 320), Image.Resampling.LANCZOS)
    output = Image.new("RGB", (720, 320), (23, 30, 42))
    output.paste(annotated, ((420 - annotated.width) // 2, (320 - annotated.height) // 2))
    output.paste(crop, (430 + (290 - crop.width) // 2, (320 - crop.height) // 2))
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return buffer.getvalue()


class LoopbackReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; "
                         "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def trusted_host(self):
        if self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
            return True
        self.send_error(403, "Open the loopback address printed by the review command")
        return False

    def read_form(self, token):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 8192:
            raise ValueError("Invalid form size")
        data = parse_qs(self.rfile.read(length).decode("utf-8"))
        if not secrets.compare_digest(data.get("token", [""])[0].encode("utf-8"), token.encode("utf-8")):
            self.send_error(403, "Reload the review page and retry")
            return None
        return data


def review_server(dataset, study, scope, run, reviewer, port):
    queues = {"pending": "Pending", "all": "All targets"}
    if scope == "holdout":
        study.require_scanned(scope)
    else:
        study.run_config(run)
        queues["uncertain"] = "Uncertain"
    token = secrets.token_urlsafe(32)
    protected = {}
    sample = study.directory / "full_processing" / "confident_audit.csv"
    quality = study.directory / "quality_review"
    if scope == "full":
        if sample.is_file():
            with sample.open(newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    protected[row["video_id"], int(row["object_id"])] = ("confident audit", quality / "audit.sqlite3")
        plan = quality / "uncertain_review_plan.csv"
        if plan.is_file():
            with plan.open(newline="", encoding="utf-8-sig") as file:
                for row in islice(csv.DictReader(file), 100):
                    protected[row["video_id"], int(row["object_id"])] = (
                        "uncertainty batch", quality / "uncertain_batch_01" / "batch.sqlite3",
                    )

    def pending_review(video_id, object_id):
        lock = protected.get((video_id, object_id))
        if lock is None:
            return None
        name, path = lock
        if not path.is_file():
            return name
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                return name if db.execute("SELECT 1 FROM metadata WHERE key = 'sealed_at'").fetchone() is None else None
        except sqlite3.Error:
            return name

    class Handler(LoopbackReviewHandler):
        def do_GET(self):
            if not self.trusted_host():
                return
            route = urlsplit(self.path)
            query = parse_qs(route.query)
            try:
                if route.path == "/view":
                    video_id = query["video"][0]
                    object_id, view_index = int(query["object"][0]), int(query["view"][0])
                    locked = pending_review(video_id, object_id)
                    if locked:
                        self.send_error(403, f"Open this target in the blind {locked}")
                        return
                    record = study.db.execute("""
                        SELECT e.payload FROM evidence e JOIN video v ON v.id = e.video_id
                        WHERE v.scope = ? AND e.video_id = ? AND e.object_id = ?
                    """, (scope, video_id, object_id)).fetchone()
                    if not record or view_index < 0:
                        raise KeyError("view")
                    self.reply(view_png(dataset, Track.from_json(record[0]), view_index), "image/png")
                    return
                if route.path != "/":
                    self.send_error(404)
                    return
                queue = query.get("queue", ["pending"])[0]
                if queue not in queues:
                    raise KeyError("queue")
                rows = list(study.rows(None if scope == "holdout" else run, scope, scope != "holdout"))
                if queue != "all":
                    rows = [row for row in rows if not row["manual"]]
                if queue == "uncertain":
                    rows = [row for row in rows if json.loads(row["prediction"])["review_reasons"]]
                index = int(query.get("item", ["0"])[0]) % max(1, len(rows))
                sealed = scope == "holdout" and study.setting("holdout_sealed") is not None
                locked = pending_review(rows[index]["video_id"], rows[index]["object_id"]) if rows else None
                if locked:
                    previous = html.escape(page_link((index - 1) % len(rows), queue))
                    following = html.escape(page_link((index + 1) % len(rows), queue))
                    body = document(f"""
                        <h1>Blind {locked} target</h1>
                        <p>Open the dedicated blind review interface to review this target.</p>
                        <nav aria-label="Target navigation"><a href="{previous}">Previous</a>
                          <a href="{following}">Next</a><a href="?queue=uncertain">Uncertain</a></nav>
                    """)
                else:
                    body = review_page(rows, index, queue, scope, token, sealed, queues)
                self.reply(body.encode("utf-8"), "text/html; charset=utf-8")
            except (KeyError, IndexError):
                self.send_error(404, "Review target or queue unavailable")
            except (OSError, ValueError) as error:
                self.send_error(400, str(error))

        def do_POST(self):
            if not self.trusted_host():
                return
            if urlsplit(self.path).path != "/":
                self.send_error(404)
                return
            try:
                data = self.read_form(token)
                if data is None:
                    return
                video_id = data["video"][0]
                object_id = int(data["object"][0])
                video = study.db.execute("SELECT scope FROM video WHERE id = ?", (video_id,)).fetchone()
                if not video or video[0] != scope:
                    raise ValueError("Target is outside the selected review scope")
                locked = pending_review(video_id, object_id)
                if locked:
                    raise ValueError(f"Open this target in the blind {locked}")
                queue = data["queue"][0]
                index = int(data["item"][0])
                if queue not in queues:
                    raise ValueError("Unknown queue")
                study.review(video_id, object_id, data["label"][0], reviewer, data.get("note", [""])[0][:500])
                self.send_response(303)
                self.send_header("Location", "/" + page_link(index + (queue == "all"), queue))
                self.end_headers()
            except (KeyError, ValueError) as error:
                self.send_error(400, str(error))

    return HTTPServer(("127.0.0.1", port), Handler)
