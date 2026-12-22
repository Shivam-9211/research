"""Local-only recovery and extraction tests for the MOSEv2 worker."""
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "dataset"
sys.path.insert(0, str(SCRIPTS))
import download_mosev2 as download
import extract_mosev2 as extraction

PAYLOAD = bytes(range(256)) * 16384
REV = "local-test-revision"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        offset = int(self.headers["Range"].split("=")[1].rstrip("-"))
        server = self.server
        if self.path == "/resolve":
            self.send_response(302)
            self.send_header("X-Repo-Commit", server.revision)
            self.send_header("X-Linked-ETag", '"' + server.etag + '"')
            self.send_header("X-Linked-Size", str(len(PAYLOAD)))
            self.send_header("Location", "/blob")
            self.end_headers()
            return
        server.offsets.append(offset)
        if server.expire:
            server.expire = False
            self.send_error(403)
            return
        if server.errors:
            self.send_error(server.errors.pop(0))
            return
        self.send_response(200 if server.ignore_range else 206)
        if not server.ignore_range:
            self.send_header("Content-Range", f"bytes {offset}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
        self.send_header("Content-Length", str(len(PAYLOAD) - offset))
        self.end_headers()
        content = PAYLOAD[offset:]
        if server.corrupt:
            content = b"X" + content[1:]
        if server.interrupt:
            server.interrupt = False
            self.wfile.write(content[:download.CHUNK])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        stall = server.stall_next
        server.stall_next = False
        try:
            for i in range(0, len(content), 65536):
                self.wfile.write(content[i:i+65536])
                self.wfile.flush()
                if stall and i == 0:
                    server.release_stall.wait(timeout=45)
                if server.slow:
                    time.sleep(server.chunk_delay)
        except OSError:
            pass


@unittest.skipUnless(sys.platform == "win32", "Windows worker lock and recovery")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.offsets = []
        self.server.revision = REV
        self.server.etag = DIGEST
        self.server.errors = []
        self.server.chunk_delay = 0.04
        self.server.stall_next = False
        self.server.release_stall = threading.Event()
        self.server.interrupt = self.server.corrupt = self.server.slow = False
        self.server.ignore_range = self.server.expire = False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.item = {"name": "dummy.bin", "size": len(PAYLOAD), "sha256": DIGEST,
                     "source_etag": DIGEST,
                     "url": f"http://127.0.0.1:{self.server.server_port}/resolve"}
        self.manifest = {"revision": REV, "files": [self.item]}
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.gate = self.root / "armed"
        self.gate.touch()
        self.worker = download.Downloader(self.root, self.manifest)
        self.final, self.partial = self.worker.paths(self.item)
        self.command = [sys.executable, str(SCRIPTS / "download_mosev2.py"),
                        "--root", str(self.root), "--manifest", str(self.manifest_path)]

    def checkpoint(self):
        return json.loads((self.root / "checkpoint.json").read_text())["files"]["dummy.bin"]

    def start(self):
        process = subprocess.Popen(self.command)
        self.addCleanup(self.stop, process)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)

    def await_partial(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.partial.exists() and 0 < self.partial.stat().st_size < len(PAYLOAD):
                return
            time.sleep(0.02)
        self.fail("Worker did not create partial bytes")

    def assert_complete(self):
        self.assertEqual(self.final.read_bytes(), PAYLOAD)
        self.assertFalse(self.partial.exists())
        self.assertEqual(self.checkpoint()["status"], "complete")
        self.assertEqual(self.checkpoint()["downloaded_bytes"], len(PAYLOAD))

    def test_network_interruption_expired_url_and_resume(self):
        self.server.interrupt = True
        self.server.expire = True
        self.assertEqual(self.start().wait(timeout=25), 0)
        self.assertEqual(self.server.offsets[:2], [0, 0])
        self.assertIn(download.CHUNK, self.server.offsets)
        self.assertGreaterEqual(self.checkpoint()["retry_count"], 2)
        self.assert_complete()

    def test_killed_worker_and_duplicate_execution(self):
        self.server.slow = True
        first = self.start()
        self.await_partial()
        self.assertEqual(self.start().wait(timeout=10), 2)
        first.kill()
        first.wait(timeout=10)
        saved = self.partial.read_bytes()
        self.assertTrue(saved)
        self.assertEqual(saved, PAYLOAD[:len(saved)])
        self.assertLess(self.checkpoint()["downloaded_bytes"], len(saved))
        self.server.slow = False
        self.assertEqual(self.start().wait(timeout=15), 0)
        self.assertEqual(self.server.offsets[-1], len(saved))
        self.assert_complete()

    def test_pause_blocks_automatic_launch_then_resumes(self):
        self.server.slow = True
        first = self.start()
        self.await_partial()
        self.gate.unlink()
        self.assertEqual(first.wait(timeout=10), 0)
        saved = self.partial.read_bytes()
        self.assertEqual(self.checkpoint()["status"], "paused")
        count = len(self.server.offsets)
        self.assertEqual(self.start().wait(timeout=10), 0)
        self.assertEqual(len(self.server.offsets), count)
        self.assertEqual(self.partial.read_bytes(), saved)
        self.gate.touch()
        self.server.slow = False
        self.assertEqual(self.start().wait(timeout=15), 0)
        self.assertEqual(self.server.offsets[-1], len(saved))
        self.assert_complete()

    def test_corrupted_file_not_promoted_or_overwritten(self):
        self.server.corrupt = True
        self.assertEqual(self.start().wait(timeout=15), 2)
        self.assertFalse(self.final.exists())
        saved = self.partial.read_bytes()
        self.assertEqual(len(saved), len(PAYLOAD))
        self.assertEqual(self.checkpoint()["status"], "blocked")
        self.assertEqual(self.start().wait(timeout=15), 2)
        self.assertEqual(self.partial.read_bytes(), saved)
        self.assertEqual(self.server.offsets, [0])

    def test_insufficient_disk_preserves_partial(self):
        self.partial.write_bytes(PAYLOAD[:12345])
        with patch.object(download.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(100, 99, 1)):
            with self.assertRaisesRegex(download.Blocked, "Insufficient disk space"):
                self.worker.run()
        self.assertEqual(self.partial.read_bytes(), PAYLOAD[:12345])
        self.assertEqual(self.checkpoint()["status"], "blocked")
        self.assertEqual(self.server.offsets, [])

    def test_reject_wrong_revision_and_missing_range(self):
        saved = PAYLOAD[:12345]
        self.partial.write_bytes(saved)
        self.server.revision = "different"
        self.assertEqual(self.start().wait(timeout=10), 2)
        self.assertEqual(self.server.offsets, [])
        self.server.revision = REV
        self.server.etag = "different"
        self.assertEqual(self.start().wait(timeout=10), 2)
        self.assertEqual(self.server.offsets, [])
        self.server.etag = DIGEST
        self.server.ignore_range = True
        self.assertEqual(self.start().wait(timeout=10), 2)
        self.assertEqual(self.partial.read_bytes(), saved)
        self.assertEqual(self.checkpoint()["downloaded_bytes"], len(saved))

    def test_temporary_server_errors_retry(self):
        self.server.errors = [429, 503, 520]
        self.assertEqual(self.start().wait(timeout=30), 0)
        self.assertEqual(self.server.offsets, [0, 0, 0, 0])
        self.assertEqual(self.checkpoint()["retry_count"], 3)
        self.assert_complete()

    def test_modified_final_file_fails_reverification(self):
        self.assertEqual(self.start().wait(timeout=15), 0)
        self.assert_complete()
        old_mtime = self.final.stat().st_mtime_ns
        self.final.write_bytes(b"X" + PAYLOAD[1:])
        os.utime(self.final, ns=(old_mtime, old_mtime + 1_000_000_000))
        self.assertEqual(self.start().wait(timeout=15), 2)
        self.assertEqual(self.checkpoint()["status"], "blocked")
        self.assertEqual(self.server.offsets, [0])
        self.assertEqual(self.final.read_bytes(), b"X" + PAYLOAD[1:])

    @unittest.skipUnless(os.environ.get("MOSEV2_TEST_SCHEDULER") == "1",
                         "Opt in to a temporary Windows Task Scheduler task")
    def test_windows_task_scheduler_controls_and_periodic_recovery(self):
        # Run the actual PowerShell controls against an isolated copy. The
        # production task, manifest, data root and arm file are never modified.
        task_name = "Research-MOSEv2-Dummy-" + uuid.uuid4().hex[:8]
        scripts = self.root / "dummy-repo" / "scripts" / "dataset"
        shutil.copytree(SCRIPTS, scripts, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(self.manifest_path, scripts / "dataset_manifest.json")
        common = scripts / "download_common.ps1"
        common.write_text(common.read_text().replace(
            "'Research-MOSEv2-Download'", "'" + task_name + "'"), encoding="utf-8")
        setup = scripts / "setup_download.ps1"
        setup.write_text(setup.read_text().replace("PT5M", "PT1M"), encoding="utf-8")
        env = os.environ.copy()
        env.update(MOSE_TEST_TASK=task_name, MOSE_TEST_SCRIPTS=str(scripts),
                   MOSE_TEST_ROOT=str(self.root), MOSE_TEST_PYTHON=sys.executable)

        def powershell(command):
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "$ErrorActionPreference='Stop'; " + command],
                env=env, capture_output=True, text=True, timeout=65)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return result.stdout

        def run_script(name):
            return powershell(f"& (Join-Path $env:MOSE_TEST_SCRIPTS '{name}')")

        def wait_for(predicate, seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if predicate():
                    return
                time.sleep(0.1)
            self.fail("Timed out waiting for scheduled dummy worker")

        self.gate.unlink()
        self.server.slow = True
        self.server.chunk_delay = 0.2
        try:
            powershell("& (Join-Path $env:MOSE_TEST_SCRIPTS 'setup_download.ps1') "
                       "-DataRoot $env:MOSE_TEST_ROOT -Python $env:MOSE_TEST_PYTHON")
            self.assertIn("Disabled", run_script("download_status.ps1"))
            self.assertFalse(self.gate.exists())
            run_script("start_download.ps1")
            self.await_partial()
            run_script("pause_download.ps1")
            self.assertFalse(self.gate.exists())
            self.assertIn("Disabled", run_script("download_status.ps1"))
            saved = self.partial.read_bytes()
            self.assertEqual(saved, PAYLOAD[:len(saved)])
            self.assertGreater(len(saved), 0)
            self.assertLess(len(saved), len(PAYLOAD))
            count = len(self.server.offsets)
            self.assertEqual(self.start().wait(timeout=10), 0)
            self.assertEqual(len(self.server.offsets), count)
            self.assertEqual(self.partial.read_bytes(), saved)

            self.server.stall_next = True
            run_script("resume_download.ps1")
            wait_for(lambda: len(self.server.offsets) > count, 20)
            self.assertEqual(self.server.offsets[count], len(saved))
            # Kill only the Python process belonging to this temporary script
            # directory. A scheduler stop request alone may return before exit.
            powershell("$p=@(Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | "
                       "Where-Object {$_.CommandLine -and "
                       "$_.CommandLine.Contains($env:MOSE_TEST_SCRIPTS) -and "
                       "$_.CommandLine.Contains($env:MOSE_TEST_ROOT)}); "
                       "if($p.Count -ne 1){throw 'Expected exactly one isolated dummy worker'}; "
                       "Stop-Process -Id $p[0].ProcessId -Force; "
                       "Wait-Process -Id $p[0].ProcessId -Timeout 15 -ErrorAction SilentlyContinue")
            with download.worker_lock(self.root):
                saved = self.partial.read_bytes()
            self.assertEqual(saved, PAYLOAD[:len(saved)])
            self.assertLess(len(saved), len(PAYLOAD))
            count = len(self.server.offsets)
            self.server.slow = False
            self.server.release_stall.set()
            # The temporary task's real one-minute recovery trigger must relaunch it.
            wait_for(lambda: self.checkpoint()["status"] == "complete", 90)
            self.assertEqual(self.server.offsets[count], len(saved))
            self.assert_complete()
            run_script("pause_download.ps1")
            self.assertFalse(self.gate.exists())
        finally:
            self.server.release_stall.set()
            powershell("Stop-ScheduledTask -TaskName $env:MOSE_TEST_TASK -ErrorAction SilentlyContinue; "
                       "Unregister-ScheduledTask -TaskName $env:MOSE_TEST_TASK "
                       "-Confirm:$false -ErrorAction SilentlyContinue")


class ExtractionTests(unittest.TestCase):
    def test_split_archive_stream_and_path_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w:gz") as archive:
                info = tarfile.TarInfo("JPEGImages/example/00000.jpg")
                info.size = len(PAYLOAD)
                archive.addfile(info, io.BytesIO(PAYLOAD))
            data = stream.getvalue()
            paths = [root / "aa", root / "ab", root / "ac"]
            for path, chunk in zip(paths, (data[:50], data[50:100], data[100:])):
                path.write_bytes(chunk)
            self.assertGreaterEqual(extraction.walk_archive(paths), len(PAYLOAD))
            target = root / "stage"
            target.mkdir()
            extraction.walk_archive(paths, target)
            self.assertEqual((target / "JPEGImages/example/00000.jpg").read_bytes(), PAYLOAD)
            for name in ("../outside", "C:/outside", "file:stream", "CON"):
                with self.assertRaises(ValueError):
                    extraction.validate_member(tarfile.TarInfo(name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
