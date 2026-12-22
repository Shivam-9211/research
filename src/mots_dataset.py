"""MOTSChallenge dataset adapter, pure-Python COCO RLE decoder, and split definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

from .geometry import Box, mask_box

TRAIN_SEQS: tuple[str, ...] = ("0005", "0002")
VAL_SEQS: tuple[str, ...] = ("0009",)
TEST_SEQS: tuple[str, ...] = ("0011",)
ALL_SEQS: tuple[str, ...] = ("0002", "0005", "0009", "0011")

PEDESTRIAN_CLASS_ID = 2
IGNORE_CLASS_ID = 10
IGNORE_PIXEL_VALUE = 10000
PEDESTRIAN_ID_MIN = 2000
PEDESTRIAN_ID_MAX = 3000

BENCHMARK_CLIPS: dict[str, list[dict[str, int | str]]] = {
    "train": [
        {"seq": "0005", "start_frame": 0, "max_frames": 30},
        {"seq": "0005", "start_frame": 100, "max_frames": 30},
    ],
    "val": [
        {"seq": "0009", "start_frame": 0, "max_frames": 30},
        {"seq": "0009", "start_frame": 0, "max_frames": 50},
    ],
    "test": [
        {"seq": "0011", "start_frame": 0, "max_frames": 60},
    ],
}


@dataclass
class MOTSFrameGT:
    """Ground-truth annotations for a single MOTSChallenge frame."""

    frame_index: int
    frame_num_1based: int
    image_path: Path | None
    instances: dict[int, np.ndarray]
    boxes: dict[int, Box]
    ignore_mask: np.ndarray


def decode_coco_rle(rle_str: str, height: int, width: int) -> np.ndarray:
    """Decode a COCO compressed RLE string into a (height, width) boolean mask.

    Matches ``pycocotools.mask.decode`` / MOTSChallenge 16-bit PNGs pixel-for-pixel
    using pure Python and NumPy (column-major / Fortran order).
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Mask dimensions must be positive, got ({height}, {width})")
    total_pixels = height * width
    if not rle_str:
        return np.zeros((height, width), dtype=bool)

    cnts: list[int] = []
    pos = 0
    length = len(rle_str)
    while pos < length:
        x = 0
        k = 0
        more = 1
        while more:
            if pos >= length:
                raise ValueError("Truncated COCO RLE string")
            c = ord(rle_str[pos]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            pos += 1
            k += 1
            if not more and (c & 0x10):
                x |= -(1 << (5 * k))
        if len(cnts) > 2:
            x += cnts[-2]
        if x < 0:
            raise ValueError(f"Invalid negative run length in COCO RLE: {x}")
        cnts.append(x)

    if sum(cnts) != total_pixels:
        raise ValueError(
            f"COCO RLE pixel count mismatch: decoded {sum(cnts)} pixels, expected {total_pixels}"
        )

    flat = np.zeros(total_pixels, dtype=bool)
    cursor = 0
    foreground = False
    for cnt in cnts:
        if foreground and cnt > 0:
            flat[cursor : cursor + cnt] = True
        cursor += cnt
        foreground = not foreground
    return flat.reshape((height, width), order="F")


def encode_coco_rle(mask: np.ndarray) -> str:
    """Encode a 2D boolean mask into a COCO compressed RLE string."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    flat = arr.reshape(-1, order="F")
    if flat.size == 0:
        return ""

    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    runs = (ends - starts).tolist()
    if flat[0]:
        runs.insert(0, 0)

    out: list[str] = []
    for idx, cnt in enumerate(runs):
        val = cnt - runs[idx - 2] if idx > 2 else cnt
        more = True
        while more:
            chunk = val & 0x1F
            val >>= 5
            if val == 0 and (chunk & 0x10) == 0:
                more = False
            elif val == -1 and (chunk & 0x10) != 0:
                more = False
            else:
                chunk |= 0x20
            out.append(chr(chunk + 48))
    return "".join(out)


def load_mots_png(path: Path) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Load a 16-bit MOTS instance PNG into class-2 pedestrian masks and ignore mask."""
    if not path.is_file():
        raise FileNotFoundError(f"MOTS PNG not found: {path}")
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(f"Invalid 16-bit MOTS PNG: {path}")

    ignore_mask = raw == IGNORE_PIXEL_VALUE
    instances: dict[int, np.ndarray] = {}
    for val in np.unique(raw):
        pid = int(val)
        if PEDESTRIAN_ID_MIN <= pid < PEDESTRIAN_ID_MAX:
            instances[pid] = raw == pid
    return instances, ignore_mask


def _resolve_mots_base(root: Path) -> Path:
    root = Path(root)
    if (root / "train").is_dir():
        return root / "train"
    return root


def _parse_mots_txt(
    txt_path: Path,
) -> tuple[dict[int, list[tuple[int, int, int, int, str]]], tuple[int, int] | None]:
    """Parse MOTSChallenge ``instances_txt/<seq>.txt`` lines without decoding RLEs."""
    if not txt_path.is_file():
        raise FileNotFoundError(f"MOTS annotation file not found: {txt_path}")
    by_frame: dict[int, list[tuple[int, int, int, int, str]]] = {}
    shape_hw: tuple[int, int] | None = None
    with txt_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=5)
            if len(parts) != 6:
                raise ValueError(f"Malformed MOTS line {line_no} in {txt_path}: {line!r}")
            frame_num = int(parts[0])
            obj_id = int(parts[1])
            class_id = int(parts[2])
            height = int(parts[3])
            width = int(parts[4])
            rle_str = parts[5]
            if shape_hw is None:
                shape_hw = (height, width)
            by_frame.setdefault(frame_num, []).append((obj_id, class_id, height, width, rle_str))
    return by_frame, shape_hw


def _infer_image_shape(image_path: Path | None) -> tuple[int, int] | None:
    if image_path is None or not image_path.is_file():
        return None
    img = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return int(img.shape[0]), int(img.shape[1])


class MOTSSequenceDataset:
    """Frame-indexed MOTSChallenge ground-truth sequence loader supporting PNG and RLE."""

    def __init__(
        self,
        root: Path,
        seq: str,
        start_frame: int = 0,
        max_frames: int | None = None,
        source: str = "png",
        txt_path: Path | None = None,
    ) -> None:
        if source not in ("png", "rle"):
            raise ValueError(f"Unsupported MOTS source {source!r}; expected 'png' or 'rle'")
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {max_frames}")

        self.root = Path(root)
        self.base_dir = _resolve_mots_base(self.root)
        self.seq = str(seq)
        self.start_frame = int(start_frame)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.source = source

        self.images_dir = self.base_dir / "images" / self.seq
        self.instances_dir = self.base_dir / "instances" / self.seq
        self.txt_path = Path(txt_path) if txt_path is not None else (
            self.base_dir / "instances_txt" / f"{self.seq}.txt"
        )

        self._rle_by_frame: dict[int, list[tuple[int, int, int, int, str]]] = {}
        self._default_shape_hw: tuple[int, int] | None = None
        if self.source == "rle":
            self._rle_by_frame, self._default_shape_hw = _parse_mots_txt(self.txt_path)
        elif not self.instances_dir.is_dir():
            raise FileNotFoundError(f"MOTS PNG instances directory not found: {self.instances_dir}")

        self._image_paths_by_num: dict[int, Path] = {}
        if self.images_dir.is_dir():
            image_files = sorted(
                (
                    p
                    for p in self.images_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
                ),
                key=lambda p: int(p.stem),
            )
            self._image_paths_by_num = {int(p.stem): p for p in image_files}
            all_frame_nums = [int(p.stem) for p in image_files]
        elif self.instances_dir.is_dir():
            png_files = sorted(self.instances_dir.glob("*.png"), key=lambda p: int(p.stem))
            all_frame_nums = [int(p.stem) for p in png_files]
        elif self._rle_by_frame:
            max_f = max(self._rle_by_frame.keys())
            all_frame_nums = list(range(1, max_f + 1))
        else:
            raise FileNotFoundError(
                f"Could not find images, PNG instances, or RLE annotations for sequence {self.seq!r} under {self.base_dir}"
            )

        if not all_frame_nums:
            raise ValueError(f"No frames found for MOTS sequence {self.seq!r}")

        self.total_sequence_frames = len(all_frame_nums)
        end_frame = (
            self.start_frame + self.max_frames if self.max_frames is not None else len(all_frame_nums)
        )
        self.frame_numbers = all_frame_nums[self.start_frame : end_frame]

        if self._default_shape_hw is None and self.frame_numbers:
            first_img = self._image_paths_by_num.get(
                self.frame_numbers[0], self.images_dir / f"{self.frame_numbers[0]:06d}.jpg"
            )
            self._default_shape_hw = _infer_image_shape(first_img)

    def __len__(self) -> int:
        return len(self.frame_numbers)

    def __iter__(self) -> Iterator[MOTSFrameGT]:
        for idx in range(len(self)):
            yield self[idx]

    def __getitem__(self, idx: int) -> MOTSFrameGT:
        if idx < 0:
            idx += len(self.frame_numbers)
        if idx < 0 or idx >= len(self.frame_numbers):
            raise IndexError(f"Frame index {idx} out of range for dataset of length {len(self)}")

        frame_num = self.frame_numbers[idx]
        image_path = self._image_paths_by_num.get(
            frame_num, self.images_dir / f"{frame_num:06d}.jpg"
        )
        resolved_image_path = image_path if image_path.is_file() else None

        if self.source == "png":
            instances, ignore_mask = load_mots_png(self.instances_dir / f"{frame_num:06d}.png")
        else:
            entries = self._rle_by_frame.get(frame_num, [])
            if entries:
                h, w = entries[0][2], entries[0][3]
            elif self._default_shape_hw is not None:
                h, w = self._default_shape_hw
            else:
                inferred = _infer_image_shape(resolved_image_path)
                if inferred is None:
                    raise ValueError(
                        f"Cannot determine frame resolution for sequence {self.seq} frame {frame_num}"
                    )
                h, w = inferred
                self._default_shape_hw = (h, w)

            instances = {}
            ignore_mask = np.zeros((h, w), dtype=bool)
            for obj_id, class_id, eh, ew, rle_str in entries:
                if class_id == IGNORE_CLASS_ID or obj_id == IGNORE_PIXEL_VALUE:
                    ignore_mask |= decode_coco_rle(rle_str, eh, ew)
                elif class_id == PEDESTRIAN_CLASS_ID and PEDESTRIAN_ID_MIN <= obj_id < PEDESTRIAN_ID_MAX:
                    mask = decode_coco_rle(rle_str, eh, ew)
                    if obj_id in instances:
                        instances[obj_id] |= mask
                    else:
                        instances[obj_id] = mask

        boxes: dict[int, Box] = {}
        for pid, mask in instances.items():
            box = mask_box(mask)
            if box is not None:
                boxes[pid] = box

        return MOTSFrameGT(
            frame_index=idx,
            frame_num_1based=frame_num,
            image_path=resolved_image_path,
            instances=instances,
            boxes=boxes,
            ignore_mask=ignore_mask,
        )


class ManifestSequenceDataset:
    """In-memory ground-truth sequence adapter loaded from CSV or JSON manifests."""

    def __init__(
        self,
        frames: list[MOTSFrameGT],
        seq: str,
        start_frame: int = 0,
        total_sequence_frames: int | None = None,
    ) -> None:
        self.frames = frames
        self.seq = seq
        self.start_frame = int(start_frame)
        self.total_sequence_frames = (
            int(total_sequence_frames) if total_sequence_frames is not None else len(frames)
        )

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[MOTSFrameGT]:
        return iter(self.frames)

    def __getitem__(self, idx: int) -> MOTSFrameGT:
        return self.frames[idx]


def _load_manifest_csv(
    csv_path: Path, seq: str | None, start_frame: int, max_frames: int | None
) -> ManifestSequenceDataset:
    df = pd.read_csv(csv_path)
    required = {"frame_index", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Ground-truth CSV {csv_path} missing columns: {sorted(missing)}")

    all_indices = sorted(int(v) for v in df["frame_index"].unique()) if not df.empty else []
    total_frames = (max(all_indices) + 1) if all_indices else 0
    end_frame = start_frame + max_frames if max_frames is not None else total_frames

    frames: list[MOTSFrameGT] = []
    for rel_idx, orig_idx in enumerate(range(start_frame, end_frame)):
        sub = df[df["frame_index"] == orig_idx]
        instances: dict[int, np.ndarray] = {}
        boxes: dict[int, Box] = {}
        ignore_mask = np.zeros((1, 1), dtype=bool)
        for _, row in sub.iterrows():
            if pd.isna(row["track_id"]):
                continue
            tid = int(row["track_id"])
            box = (int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
            if box[2] > box[0] and box[3] > box[1]:
                boxes[tid] = box
            mask_path = row.get("mask_path")
            if pd.notna(mask_path) and str(mask_path).strip():
                mp = csv_path.parent / str(mask_path)
                raw = cv2.imdecode(
                    np.frombuffer(mp.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
                )
                if raw is None:
                    raise ValueError(f"Invalid mask image: {mp}")
                if raw.dtype == np.uint16 and np.any(raw == tid):
                    instances[tid] = raw == tid
                else:
                    instances[tid] = raw > 0
                if ignore_mask.shape != raw.shape:
                    ignore_mask = np.zeros(raw.shape[:2], dtype=bool)
        frames.append(
            MOTSFrameGT(
                frame_index=rel_idx,
                frame_num_1based=orig_idx + 1,
                image_path=None,
                instances=instances,
                boxes=boxes,
                ignore_mask=ignore_mask,
            )
        )
    return ManifestSequenceDataset(
        frames=frames,
        seq=seq or csv_path.stem,
        start_frame=start_frame,
        total_sequence_frames=total_frames,
    )


def _load_manifest_json(
    json_path: Path, seq: str | None, start_frame: int, max_frames: int | None
) -> ManifestSequenceDataset:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw_frames = payload["frames"] if isinstance(payload, dict) else payload
    by_idx = {int(item["frame_index"]): item for item in raw_frames}
    total_frames = (max(by_idx.keys()) + 1) if by_idx else 0
    end_frame = start_frame + max_frames if max_frames is not None else total_frames

    frames: list[MOTSFrameGT] = []
    for rel_idx, orig_idx in enumerate(range(start_frame, end_frame)):
        entry = by_idx.get(orig_idx, {})
        boxes: dict[int, Box] = {}
        instances: dict[int, np.ndarray] = {}
        for tr in entry.get("tracks", []):
            tid = int(tr["track_id"])
            box = (int(tr["x1"]), int(tr["y1"]), int(tr["x2"]), int(tr["y2"]))
            if box[2] > box[0] and box[3] > box[1]:
                boxes[tid] = box
        frames.append(
            MOTSFrameGT(
                frame_index=rel_idx,
                frame_num_1based=orig_idx + 1,
                image_path=None,
                instances=instances,
                boxes=boxes,
                ignore_mask=np.zeros((1, 1), dtype=bool),
            )
        )
    return ManifestSequenceDataset(
        frames=frames,
        seq=seq or json_path.stem,
        start_frame=start_frame,
        total_sequence_frames=total_frames,
    )


def load_mots_ground_truth(
    ground_truth: Path,
    seq: str | None = None,
    start_frame: int = 0,
    max_frames: int | None = None,
    source: str = "png",
) -> MOTSSequenceDataset | ManifestSequenceDataset:
    """Load MOTS ground truth from a dataset root, sequence folder, instances_txt, CSV, or JSON."""
    gt_path = Path(ground_truth)
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth path does not exist: {gt_path}")

    if gt_path.is_file():
        suffix = gt_path.suffix.lower()
        if suffix == ".txt":
            resolved_seq = seq or gt_path.stem
            base_dir = gt_path.parent.parent
            if source == "png" and (base_dir / "instances" / resolved_seq).is_dir():
                return MOTSSequenceDataset(
                    root=base_dir,
                    seq=resolved_seq,
                    start_frame=start_frame,
                    max_frames=max_frames,
                    source="png",
                    txt_path=gt_path,
                )
            return MOTSSequenceDataset(
                root=base_dir,
                seq=resolved_seq,
                start_frame=start_frame,
                max_frames=max_frames,
                source="rle",
                txt_path=gt_path,
            )
        if suffix == ".csv":
            return _load_manifest_csv(gt_path, seq=seq, start_frame=start_frame, max_frames=max_frames)
        if suffix == ".json":
            return _load_manifest_json(gt_path, seq=seq, start_frame=start_frame, max_frames=max_frames)
        raise ValueError(f"Unsupported ground-truth file format: {gt_path}")

    # Directory input: either MOTS root/train dir or a sequence folder (images/<seq> or instances/<seq>)
    if gt_path.parent.name in ("images", "instances"):
        resolved_seq = seq or gt_path.name
        base_dir = gt_path.parent.parent
        return MOTSSequenceDataset(
            root=base_dir,
            seq=resolved_seq,
            start_frame=start_frame,
            max_frames=max_frames,
            source=source,
        )

    if seq is None:
        raise ValueError("--seq is required when <ground_truth> is a MOTS root directory")
    return MOTSSequenceDataset(
        root=gt_path,
        seq=seq,
        start_frame=start_frame,
        max_frames=max_frames,
        source=source,
    )
