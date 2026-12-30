"""Dedicated loopback UI for human labeling of the blinded confident audit."""

from html import escape
from http.server import HTTPServer
import secrets
from urllib.parse import parse_qs, urlsplit

from .mosev2_audit import evaluate
from .mosev2_data import Track
from .mosev2_review import LoopbackReviewHandler, document, view_png

TITLE = "MOSEv2 confident audit"
HUMAN_LABELS = {"person": "Person", "non-person": "Non-person", "unresolvable": "Unresolvable"}


def review_page(audit, item, reviewer, token, *, title=TITLE, blocks=()):
    progress = audit.progress()
    row = audit.review_item(item)
    total = progress["total"]
    labeled = progress["labeled"]
    sealed = progress["sealed_at"] is not None
    track = Track.from_json(row["evidence"])
    previous = f'<a href="/?item={item - 1}">Previous</a>' if item > 1 else ""
    next_item = f'<a href="/?item={item + 1}">Next</a>' if item < total else ""
    label = HUMAN_LABELS.get(row["category"], "Pending")
    model = ""
    controls = ""
    block_nav = ""
    if blocks:
        block_nav = '<nav aria-label="Progress by block">' + " ".join(
            f'<a href="/?item={b["resume"]}"'
            f'{ " aria-current=true" if b["start"] <= item <= b["end"] else ""}>'
            f'Block {b["block"]} · {b["labeled"]}/{b["total"]}</a>'
            for b in blocks
        ) + "</nav>"
    if sealed:
        if blocks:
            controls = '<p>Labels finalized. <a href="/results">View batch completion</a></p>'
        else:
            model_row = next(record for record in audit.finalized_rows() if record["item"] == item)
            model = (f'<p>CLIP candidate: {HUMAN_LABELS[model_row["predicted_category"]]} '
                     f'· {model_row["confidence"]:.3f} confidence</p>')
            controls = '<p>Labels finalized. <a href="/results">View audited classification results</a></p>'
    else:
        controls = f"""
        <form method="post" action="/label">
          <input type="hidden" name="token" value="{token}">
          <input type="hidden" name="item" value="{item}">
          <input type="hidden" name="revision" value="{row["revision"]}">
          <p><label>Review note <input name="note" maxlength="500" value="{escape(row["note"] or "")}"></label></p>
          <button name="label" value="person">Person</button>
          <button name="label" value="non-person">Non-person</button>
          <button name="label" value="unresolvable">Unresolvable</button>
        </form>"""
        if labeled == total:
            detail = "Finalizing locks and exports the batch labels." if blocks else "Finalizing locks them and reveals model outputs."
            button = "Finalize batch labels" if blocks else "Finalize and reveal results"
            controls += f"""
            <form method="post" action="/finalize">
              <input type="hidden" name="token" value="{token}">
              <p>All labels are saved. {detail}</p>
              <button name="confirm" value="yes">{button}</button>
            </form>"""
    pictures = "".join(
        f'<figure><img src="/view?item={item}&amp;view={index}" width="720" height="320" '
        'alt="Original frame with the target highlighted at left and its isolated mask crop at right">'
        f'<figcaption>Frame {escape(view.frame)} · {view.pixels:,} target pixels</figcaption></figure>'
        for index, view in enumerate(track.views)
    )
    return document(f"""
    <h1>{escape(title)}</h1>
    <p>{labeled} of {total} labels saved · Reviewer {escape(reviewer)}</p>
    <progress max="{total}" value="{labeled}" aria-label="Labels saved"></progress>
    {block_nav}
    <nav aria-label="Target navigation">
      {previous}<span>Target {item} of {total}</span>{next_item}<a href="/">Resume pending</a>
    </nav>
    <section>
      <h2>Saved label: {label}</h2>
      <p>Use the highlighted target across frames. Choose Unresolvable if the views are insufficient.</p>
      {model}{controls}
    </section>
    <div class="grid">{pictures or "<p>No visible mask evidence for this target.</p>"}</div>
    """, title)


def results_page(report):
    def pct(value):
        return f"{value:.1%}" if value is not None else "Undetermined"

    raw = report["observed"]
    estimated = report["population_weighted_estimate"]
    metric_rows = "".join(
        f"<tr><th scope='row'>{name}</th><td>{pct(raw[key])}</td><td>{pct(estimated[key])}</td></tr>"
        for name, key in (
            ("Agreement among resolved targets", "agreement_on_resolved"),
            ("Error rate among resolved targets", "error_rate_on_resolved"),
            ("Person precision", "person_precision"),
            ("Person recall", "person_recall"),
            ("Person F1", "person_f1"),
            ("Unresolvable share", "unresolvable_share"),
        )
    )
    return document(f"""
    <h1>Finalized confident audit</h1>
    <p><a href="/">Browse audited targets</a></p>
    <section>
      <p>{raw["resolved"]} resolved · {raw["unresolvable"]} unresolvable out of {raw["targets"]} audited</p>
      <p>{raw["true_positive"]} TP · {raw["true_negative"]} TN · {raw["false_positive"]} FP · {raw["false_negative"]} FN</p>
      <table>
        <thead><tr><th>Metric</th><th>Observed sample</th><th>Weighted confident population</th></tr></thead>
        <tbody>{metric_rows}</tbody>
      </table>
      <p>The weighted column estimates the confident population of {estimated["targets"]:,.0f} targets.</p>
    </section>
    """, TITLE)


def blind_server(dataset, audit, reviewer, port, render_review, render_results):
    token = secrets.token_urlsafe(32)

    class Handler(LoopbackReviewHandler):
        def html(self, body):
            self.reply(body.encode("utf-8"), "text/html; charset=utf-8")

        def redirect(self, url):
            self.send_response(303)
            self.send_header("Location", url)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_GET(self):
            if not self.trusted_host():
                return
            route = urlsplit(self.path)
            query = parse_qs(route.query)
            try:
                if route.path == "/":
                    item = int(query["item"][0]) if "item" in query else audit.next_pending() or 1
                    self.html(render_review(audit, item, reviewer, token))
                elif route.path == "/view":
                    view_index = int(query["view"][0])
                    if view_index < 0:
                        raise IndexError
                    row = audit.review_item(int(query["item"][0]))
                    self.reply(view_png(dataset, Track.from_json(row["evidence"]), view_index), "image/png")
                elif route.path == "/results":
                    if audit.metadata("sealed_at") is None:
                        self.send_error(403, "Results unlock after all human labels are finalized")
                        return
                    self.html(render_results(audit))
                else:
                    self.send_error(404)
            except (IndexError, KeyError):
                self.send_error(404, "Audit target or view unavailable")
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
                if route == "/finalize":
                    if data.get("confirm") != ["yes"]:
                        raise ValueError("Explicit finalization is required")
                    audit.seal()
                    self.redirect("/results")
                    return
                item, revision = int(data["item"][0]), int(data["revision"][0])
                audit.save_label(item, data["label"][0], reviewer, data.get("note", [""])[0], revision)
                next_item = (audit.next_pending(after=item) or item) if revision == 0 else item
                self.redirect(f"/?item={next_item}")
            except (KeyError, ValueError) as error:
                self.send_error(400, str(error))

    return HTTPServer(("127.0.0.1", port), Handler)


def audit_server(dataset, audit, reviewer, port):
    return blind_server(dataset, audit, reviewer, port, review_page, lambda store: results_page(evaluate(store)))
