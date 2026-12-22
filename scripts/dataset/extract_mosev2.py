"""Verify and extract MOSEv2 without materializing a combined training archive."""

import argparse
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tarfile

from download_mosev2 import MANIFEST, RESERVE, sha256_file, worker_lock


class JoinedParts(io.RawIOBase):
    """Present sequential split files as one continuous compressed stream."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.current = path.open("rb")
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def validate_member(member):
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or (not path.parts and not member.isdir()):
        raise ValueError(f"Unsafe archive path: {member.name}")
    for component in path.parts:
        if ("\\" in component or ":" in component or component.endswith((" ", "."))
                or getattr(os.path, "isreserved", lambda name: PureWindowsPath(name).is_reserved())(component)):
            raise ValueError(f"Unsafe Windows archive path: {member.name}")
    if not (member.isdir() or member.isfile()):
        raise ValueError(f"Unsupported archive entry: {member.name}")
    return path


def walk_archive(parts, destination=None):
    allocated = 0
    with io.BufferedReader(JoinedParts(parts)) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                path = validate_member(member)
                # Budget against a conservative 64 KiB allocation unit per entry.
                allocated += max(65536, ((member.size + 65535) // 65536) * 65536)
                if destination is None:
                    continue
                target = destination.joinpath(*path.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    if shutil.disk_usage(destination).free < member.size + RESERVE:
                        raise OSError("Extraction reserve reached")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
    return allocated


def extract(root, manifest):
    if (root / "armed").exists():
        raise RuntimeError("Pause the downloader before extracting.")
    archives = root / "archives"
    for item in manifest["files"]:
        if item["kind"] != "archive":
            continue
        path = archives / item["name"]
        print(f"Verifying {path.name}", flush=True)
        if path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Archive integrity check failed: {path.name}")
    splits = {
        "train": [archives / f"train.tar.gz.{suffix}" for suffix in ("aa", "ab", "ac")],
        "valid": [archives / "valid.tar.gz"],
    }
    output = root / "extracted"
    output.mkdir(exist_ok=True)
    planned = {}
    for split, parts in splits.items():
        destination = output / split
        marker = destination / ".mosev2-revision"
        if marker.exists() and marker.read_text(encoding="utf-8") == manifest["revision"]:
            print(f"{split} already extracted at pinned revision", flush=True)
            continue
        if destination.exists() or (output / f"{split}.extracting").exists():
            raise FileExistsError(f"Existing incomplete or unrecognized extraction for {split}; inspect first")
        print(f"Scanning {split} tar headers for disk requirements", flush=True)
        planned[split] = walk_archive(parts)
    required = sum(planned.values()) + RESERVE
    free = shutil.disk_usage(output).free
    print(f"Extraction allocation budget: {required:,} bytes; available: {free:,} bytes", flush=True)
    if required > free:
        raise OSError("Insufficient space for extracted dataset and reserve")
    for split in planned:
        staging = output / f"{split}.extracting"
        staging.mkdir()
        try:
            walk_archive(splits[split], staging)
            (staging / ".mosev2-revision").write_text(manifest["revision"], encoding="utf-8")
            staging.rename(output / split)
            print(f"Extracted {split} into {output / split}", flush=True)
        except BaseException:
            print(f"Incomplete extraction retained at {staging}", flush=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ["LOCALAPPDATA"]) / "Research" / "MOSEv2")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    with worker_lock(args.root):
        extract(args.root, json.loads(args.manifest.read_text(encoding="utf-8")))
