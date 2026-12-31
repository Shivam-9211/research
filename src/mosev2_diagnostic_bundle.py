"""Pack or verify the RGB-only diagnostic transfer, without a dataset install on Colab."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def frame_paths(clips):
    paths = []
    videos = set()
    for clip in clips:
        video, frames = clip["video_id"], clip["frames"]
        if (not re.fullmatch(r"[a-z0-9]+", video) or video in videos or not frames
                or any(not re.fullmatch(r"[0-9]+\.jpe?g", frame) for frame in frames)
                or frames != sorted(set(frames), key=lambda frame: int(Path(frame).stem))):
            raise ValueError("Expected distinct clip IDs and ordered numeric JPEG names")
        videos.add(video)
        paths.extend(f"frames/{video}/{frame}" for frame in frames)
    if not paths:
        raise ValueError("Expected at least one diagnostic frame")
    return paths


def archive_bytes(archive, name, content):
    member = ZipInfo(name)
    member.create_system = 3
    member.external_attr = 0o100644 << 16
    archive.writestr(member, content)


def pack(path, rgb_root, clips):
    paths = frame_paths(clips)
    metadata = {
        "version": 1,
        "clips": [{"video_id": row["video_id"], "frames": row["frames"]} for row in clips],
        "frame_sha256": {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        with ZipFile(pending, "w") as archive:
            for name in paths:
                _, video, frame = name.split("/")
                content = (rgb_root / video / frame).read_bytes()
                metadata["frame_sha256"][name] = hashlib.sha256(content).hexdigest()
                archive_bytes(archive, name, content)
            archive_bytes(archive, "manifest.json", (json.dumps(metadata, indent=2) + "\n").encode())
        pending.replace(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path), "frames": len(paths),
            "clips": len(clips)}


def unpack(path, destination, sha256):
    if digest(path) != sha256:
        raise ValueError("The diagnostic ZIP differs from the recorded SHA-256")
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        paths = frame_paths(manifest["clips"])
        expected = set(paths) | {"manifest.json"}
        members = archive.namelist()
        if (manifest["version"] != 1 or set(manifest["frame_sha256"]) != set(paths)
                or len(members) != len(expected) or set(members) != expected):
            raise ValueError("Unexpected files, duplicate filenames, or format in the diagnostic ZIP")
        _extract_verified(archive, destination, manifest, paths)
    return manifest


def _extract_verified(archive, destination, manifest, paths):
    if destination.exists():
        existing = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
        if (existing != set(paths) | {"manifest.json"}
                or json.loads((destination / "manifest.json").read_bytes()) != manifest
                or any(digest(destination / name) != sha for name, sha in manifest["frame_sha256"].items())):
            raise ValueError("The existing diagnostic directory differs. Choose a new extraction directory.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "verified"
        for name in paths:
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != manifest["frame_sha256"][name]:
                raise ValueError(f"Diagnostic frame SHA-256 differs: {name}")
            output = staging / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
        (staging / "manifest.json").write_bytes(archive.read("manifest.json"))
        staging.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(unpack(args.archive, args.destination, args.sha256), indent=2))
        return 0
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"MOSEv2 diagnostic transfer: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
