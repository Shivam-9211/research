"""Pinned, resumable MOSEv2 transfer worker. Uses only the Python standard library."""

import argparse
import contextlib
import datetime
import hashlib
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request

MANIFEST = Path(__file__).with_name("dataset_manifest.json")
CHUNK = 1024 * 1024
RESERVE = 5 * 1024**3
CHECKPOINT_INTERVAL = 5


class Blocked(Exception):
    """An issue requiring attention. Preserve all existing bytes."""


class Paused(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows readers and antivirus can briefly hold the old file open.
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1)


@contextlib.contextmanager
def worker_lock(root):
    """OS-owned byte lock; automatically released on process termination."""
    import msvcrt

    with (root / "worker.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise Blocked("Another worker holds the download lock") from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def sha256_file(path, check=lambda: None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * CHUNK):
            check()
            digest.update(chunk)
    return digest.hexdigest()


def source_response(item, revision, offset):
    """Validate the pinned origin before following a freshly issued redirect."""
    headers = {"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}
    request = urllib.request.Request(item["url"], headers=headers)
    opener = urllib.request.build_opener(NoRedirect())
    try:
        response = opener.open(request, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            exc.close()
            raise
        response = exc
    try:
        if response.headers.get("X-Repo-Commit") != revision:
            raise Blocked("Source revision differs from the pinned manifest")
        etag = response.headers.get("X-Linked-ETag", response.headers.get("ETag", ""))
        if etag.strip('"') != item["source_etag"]:
            raise Blocked("Source object ETag differs from the pinned manifest")
        linked_size = response.headers.get("X-Linked-Size")
        if linked_size is not None and linked_size != str(item["size"]):
            raise Blocked("Source object size differs from the pinned manifest")
        if response.status in (301, 302, 303, 307, 308):
            from urllib.parse import urljoin, urlsplit

            target = urljoin(item["url"], response.headers["Location"])
            if urlsplit(target).scheme != urlsplit(item["url"]).scheme:
                raise Blocked("Unexpected redirect scheme")
            response.close()
            response = urllib.request.urlopen(
                urllib.request.Request(target, headers=headers), timeout=30
            )
        return response
    except BaseException:
        response.close()
        raise


def response_length(response, offset, size):
    """A resumed transfer must explicitly acknowledge the requested byte offset."""
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise Blocked("Unexpected response content encoding")
    if response.status == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                             response.headers.get("Content-Range", ""))
        if not match:
            raise Blocked("Missing or invalid Content-Range")
        start, end, total = map(int, match.groups())
        if start != offset or total != size or not start <= end < size:
            raise Blocked("Content-Range does not match the requested file range")
        length = end - start + 1
    elif response.status == 200 and offset == 0:
        length = size
    else:
        raise Blocked(f"Server rejected byte-level resume (HTTP {response.status}); partial preserved")
    if response.headers.get("Content-Length") != str(length):
        raise Blocked("Response Content-Length does not match the expected range")
    return length


class Downloader:
    def __init__(self, root, manifest, reserve=RESERVE):
        self.root = root
        self.manifest = manifest
        self.reserve = reserve
        self.archives = root / "archives"
        self.archives.mkdir(parents=True, exist_ok=True)
        self.checkpoint = root / "checkpoint.json"
        if self.checkpoint.exists():
            self.state = json.loads(self.checkpoint.read_text(encoding="utf-8"))
            if self.state["revision"] != manifest["revision"]:
                raise Blocked("Checkpoint revision differs from manifest")
        else:
            if any(self.archives.iterdir()):
                raise Blocked("Existing archives have no revision checkpoint; preserve them for review")
            self.state = {"revision": manifest["revision"], "files": {}}
        for item in manifest["files"]:
            name = item["name"]
            if Path(name).name != name:
                raise Blocked("Invalid manifest filename")
            final, partial = self.paths(item)
            if name not in self.state["files"] and (final.exists() or partial.exists()):
                raise Blocked(f"Existing file lacks a pinned checkpoint: {name}")
            entry = self.state["files"].setdefault(name, {
                "name": name, "expected_size": item["size"], "sha256": item["sha256"],
                "downloaded_bytes": 0, "percentage": 0, "status": "pending",
                "last_successful_checkpoint": utc_now(), "retry_count": 0, "latest_error": None,
            })
            if (entry["expected_size"], entry["sha256"]) != (item["size"], item["sha256"]):
                raise Blocked("Manifest file identity differs from checkpoint")
            path = final if final.exists() else partial
            size = path.stat().st_size if path.exists() else 0
            if entry["status"] == "complete" and (
                    not final.exists() or size != item["size"]
                    or entry.get("verified_mtime_ns") != path.stat().st_mtime_ns):
                entry["status"] = "pending"
            entry.update(downloaded_bytes=size, percentage=round(100 * size / item["size"], 6),
                         last_successful_checkpoint=utc_now())
        self.save()

    def save(self):
        atomic_json(self.checkpoint, self.state)

    def check_armed(self):
        if not (self.root / "armed").is_file():
            raise Paused()

    def paths(self, item):
        final = self.archives / item["name"]
        return final, final.with_name(final.name + ".part")

    def record(self, item, path, status, error=None, retry=False):
        entry = self.state["files"][item["name"]]
        size = path.stat().st_size if path.exists() else 0
        entry.update(downloaded_bytes=size, percentage=round(100 * size / item["size"], 6),
                     status=status, last_successful_checkpoint=utc_now())
        if error is not None:
            entry["latest_error"] = error
        if status == "complete":
            entry["verified_mtime_ns"] = path.stat().st_mtime_ns
        if retry:
            entry["retry_count"] += 1
        self.save()

    def check_space(self):
        remaining = 0
        for item in self.manifest["files"]:
            final, partial = self.paths(item)
            path = final if final.exists() else partial
            remaining += max(0, item["size"] - (path.stat().st_size if path.exists() else 0))
        free = shutil.disk_usage(self.root).free
        if free < remaining + self.reserve:
            raise Blocked(f"Insufficient disk space: {free} free; {remaining + self.reserve} required")

    def transfer(self, item, partial):
        offset = partial.stat().st_size if partial.exists() else 0
        self.check_armed()
        self.check_space()
        with source_response(item, self.manifest["revision"], offset) as response:
            remaining = response_length(response, offset, item["size"])
            self.check_armed()
            with partial.open("ab") as stream:
                last_checkpoint = time.monotonic()
                try:
                    while remaining:
                        self.check_armed()
                        if shutil.disk_usage(self.root).free < min(CHUNK, remaining) + self.reserve:
                            raise Blocked("Disk space fell below the reserved minimum")
                        chunk = response.read1(min(CHUNK, remaining))
                        if not chunk:
                            raise ConnectionError("Connection ended before the advertised range")
                        stream.write(chunk)
                        remaining -= len(chunk)
                        if time.monotonic() - last_checkpoint >= CHECKPOINT_INTERVAL:
                            stream.flush()
                            os.fsync(stream.fileno())
                            self.record(item, partial, "downloading")
                            last_checkpoint = time.monotonic()
                finally:
                    stream.flush()
                    os.fsync(stream.fileno())
                    self.record(item, partial, "downloading")

    def verify(self, item, path):
        self.record(item, path, "verifying")
        if path.stat().st_size != item["size"] or sha256_file(path, self.check_armed) != item["sha256"]:
            raise Blocked("Size or SHA-256 mismatch; file preserved for inspection")

    def download(self, item):
        final, partial = self.paths(item)
        entry = self.state["files"][item["name"]]
        delay = 2
        while True:
            path = final if final.exists() else partial
            try:
                self.check_armed()
                if final.exists() and partial.exists():
                    raise Blocked("Both final and partial files exist; manual inspection needed")
                if path.exists() and path.stat().st_size > item["size"]:
                    raise Blocked("Existing file exceeds manifest size")
                if final.exists():
                    if (entry["status"] != "complete" or final.stat().st_size != item["size"]
                            or entry.get("verified_mtime_ns") != final.stat().st_mtime_ns):
                        self.verify(item, final)
                    self.record(item, final, "complete")
                    return
                self.record(item, partial, "downloading")
                if not partial.exists() or partial.stat().st_size < item["size"]:
                    self.transfer(item, partial)
                    delay = 2
                if partial.stat().st_size == item["size"]:
                    self.verify(item, partial)
                    self.check_armed()
                    os.replace(partial, final)
                    self.record(item, final, "complete")
                    logging.info("Verified %s", item["name"])
                    return
            except Paused:
                self.record(item, path, "paused")
                raise
            except Blocked as exc:
                self.record(item, path, "blocked", str(exc))
                raise
            except (OSError, http.client.HTTPException, urllib.error.URLError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    # Signed CDN URLs can expire; always resolve through the pinned origin again.
                    message = f"HTTP {exc.code}"
                    if exc.code not in (401, 403, 408, 416, 425, 429) and not 500 <= exc.code < 600:
                        self.record(item, path, "blocked", message)
                        raise Blocked(message) from None
                else:
                    # Do not persist signed redirect URLs or request credentials.
                    message = f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})"
                self.record(item, path, "retrying", message, retry=True)
                logging.warning("%s: %s; retry in %ss", item["name"], message, delay)
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    if not (self.root / "armed").is_file():
                        self.record(item, path, "paused")
                        raise Paused()
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
                delay = min(300, delay * 2)

    def run(self):
        self.check_armed()
        for item in self.manifest["files"]:
            self.download(item)
        logging.info("All manifest files verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--initialize", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.initialize and not (args.root / "armed").is_file():
        return 0
    try:
        with worker_lock(args.root):
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                                handlers=[RotatingFileHandler(args.root / "download.log",
                                                              maxBytes=5 * CHUNK, backupCount=3)])
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            worker = Downloader(args.root, manifest)
            if not args.initialize:
                worker.run()
    except Paused:
        logging.info("Paused")
    except Blocked as exc:
        logging.warning("%s", exc)
        return 2
    except Exception:
        logging.exception("Worker failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
