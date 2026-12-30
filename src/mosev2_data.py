"""Read-only access to MOSEv2 training metadata, RGB frames and indexed masks."""

import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MASK_MODES = {"1", "P", "L", "I", "I;16", "I;16B", "I;16L"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
BACKGROUND = (123, 117, 104)
CROPS_PER_TRACK = 4


def filename(value):
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError(f"Invalid video ID or filename {value!r}")
    if any(ch in value for ch in '/\\:\0') or value.endswith((" ", ".")):
        raise ValueError(f"Expected a single video ID or filename, got {value!r}")
    return value


def frames(value):
    if not isinstance(value, list):
        raise ValueError("Expected a list of frame filenames")
    return tuple(dict.fromkeys(filename(frame) for frame in value))


def frame_order(stem):
    return (0, int(stem), stem) if stem.isascii() and stem.isdecimal() else (1, stem, stem)


@dataclass(frozen=True)
class View:
    frame: str
    image: str
    mask: str
    pixels: int


@dataclass(frozen=True)
class Track:
    object_id: int
    visible_frames: int
    views: list[View]

    def as_json(self):
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw):
        track = json.loads(raw)
        return cls(track["object_id"], track["visible_frames"], [View(**v) for v in track["views"]])


class Dataset:
    def __init__(self, train_dir, metadata=None, images=None, masks=None):
        self.root = train_dir.resolve()
        if not self.root.is_dir():
            raise ValueError(f"Training directory does not exist: {self.root}")
        self.metadata = (metadata or self.root / "meta.json").resolve()
        self.images = (images or self.root / "JPEGImages").resolve()
        self.masks = (masks or self.root / "Annotations").resolve()
        for folder in (self.images, self.masks):
            if not folder.is_dir():
                raise ValueError(f"Directory does not exist: {folder}")
        raw = self.metadata.read_bytes()
        self.identity = {
            "train_dir": str(self.root),
            "metadata": str(self.metadata),
            "images": str(self.images),
            "masks": str(self.masks),
            "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        }
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("videos"), dict):
            raise ValueError("Training metadata must contain a videos mapping")
        self.videos = data["videos"]
        for video_id in self.videos:
            filename(video_id)

    def object_frames(self, video_id):
        """Map video-local positive instance IDs to candidate annotation filenames."""
        video = self.videos[video_id]
        if not isinstance(video, dict):
            raise ValueError(f"{video_id}: expected a video metadata mapping")
        objects = video.get("objects")
        if isinstance(objects, list):
            entries = ((object_id, None) for object_id in objects)
        elif isinstance(objects, dict):
            entries = objects.items()
        else:
            raise ValueError(f"{video_id}: expected an objects mapping or list of IDs")
        shared_frames = video.get("frames")
        result = {}
        for raw_id, details in entries:
            if not re.fullmatch(r"[0-9]+", str(raw_id)) or int(raw_id) <= 0:
                raise ValueError(f"{video_id}: invalid positive instance ID {raw_id!r}")
            object_id = int(raw_id)
            if object_id in result:
                raise ValueError(f"{video_id}: duplicate instance ID {object_id}")
            candidates = details.get("frames") if isinstance(details, dict) else details
            if candidates is None:
                if shared_frames is None:
                    shared_frames = [
                        path.name for path in (self.masks / video_id).iterdir()
                        if path.is_file() and path.suffix.lower() == ".png"
                    ]
                    if not shared_frames or video.get("length", len(shared_frames)) != len(shared_frames):
                        raise ValueError(f"{video_id}: annotation frame count does not match metadata")
                candidates = shared_frames
            result[object_id] = frames(candidates)
        return result

    def scan(self, video_id):
        """Read each referenced mask once and select the largest visible mask in each time bin."""
        object_frames = self.object_frames(video_id)
        if not object_frames:
            return []
        mask_ids = defaultdict(set)
        for object_id, candidates in object_frames.items():
            for candidate in candidates:
                mask_ids[Path(candidate).stem].add(object_id)

        image_files = defaultdict(list)
        for path in (self.images / video_id).iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                image_files[path.stem].append(path.name)

        visible = defaultdict(list)
        for stem in sorted(mask_ids, key=frame_order):
            files = image_files[stem]
            if len(files) != 1:
                raise ValueError(f"{video_id}/{stem}: expected one matching RGB frame, found {files}")
            image_file = f"{video_id}/{files[0]}"
            mask_file = f"{video_id}/{stem}.png"
            counts = mask_pixel_counts(self.masks / mask_file, mask_ids[stem])
            for object_id in mask_ids[stem]:
                if pixels := counts.get(object_id, 0):
                    visible[object_id].append(View(files[0], image_file, mask_file, pixels))

        tracks = []
        for object_id in sorted(object_frames):
            candidates = visible[object_id]
            count = len(candidates)
            bins = min(count, CROPS_PER_TRACK)
            selected = [
                max(candidates[i * count // bins:(i + 1) * count // bins], key=lambda view: view.pixels)
                for i in range(bins)
            ]
            tracks.append(Track(object_id, count, selected))
        return tracks

    def load_view(self, view, object_id):
        with Image.open(self.images / view.image) as file:
            rgb = file.convert("RGB")
        labels = read_mask(self.masks / view.mask)
        if labels.shape != (rgb.height, rgb.width):
            raise ValueError(f"{view.mask}: mask and RGB dimensions differ")
        selected = Image.fromarray(labels == object_id).convert("L")
        if selected.getbbox() is None:
            raise ValueError(f"{view.mask}: saved view no longer contains object {object_id}")
        return rgb, selected


@contextmanager
def indexed_png(path):
    with Image.open(path) as mask:
        if mask.format != "PNG" or mask.mode not in MASK_MODES:
            raise ValueError(f"{path}: expected an indexed or integer PNG, got {mask.format}/{mask.mode}")
        yield mask


def read_mask(path):
    with indexed_png(path) as mask:
        return np.array(mask)


def mask_pixel_counts(path, object_ids):
    with indexed_png(path) as mask:
        if mask.mode in {"P", "L"}:
            # Pillow counts indices directly and avoids a frame-sized integer conversion.
            histogram = mask.histogram()
            return {obj: histogram[obj] for obj in object_ids if obj < len(histogram)}
        labels = np.array(mask)
    if labels.dtype.kind == "u" and labels.dtype.itemsize <= 2:
        histogram = np.bincount(labels.ravel()).tolist()
        return {obj: histogram[obj] for obj in object_ids if obj < len(histogram)}
    ids, pixels = np.unique(labels, return_counts=True)
    return dict(zip(ids.tolist(), pixels.tolist()))


def masked_crop(rgb, mask):
    """Isolate the target and pad its bounding box to a square without stretching."""
    box = mask.getbbox()
    crop = rgb.crop(box)
    foreground = mask.crop(box)
    side = max(crop.size)
    output = Image.new("RGB", (side, side), BACKGROUND)
    output.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2), foreground)
    return output


def annotated_view(rgb, mask):
    """Keep the target in color and provide context with a dimmed grayscale frame."""
    background = ImageOps.grayscale(rgb).convert("RGB")
    background = Image.blend(background, Image.new("RGB", rgb.size), 0.55)
    return Image.composite(rgb, background, mask)
