"""Official SAM 3.1 Object Multiplex video predictor backend, preflight, and frame source.

This module isolates all SAM 3.1 runtime dependencies (``sam3``, ``build_sam3_predictor``
with ``version="sam3.1"``, CUDA PyTorch >= 2.7, and gated checkpoint verification).
It strictly forbids silent fallback to SAM 2.1, base SAM 3, or YOLOv8.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import types
import typing
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .geometry import Box, mask_box
from .video import VideoInfo

logger = logging.getLogger(__name__)

REQUIRED_SAM31_KEYS: tuple[str, ...] = (
    "out_binary_masks",
    "out_boxes_xywh",
    "out_probs",
    "out_obj_ids",
)
VALID_OBSERVATION_SOURCES: tuple[str, ...] = (
    "sam31_prompt",
    "sam31_propagate",
    "sam31_reseed",
    "sam31_cache",
)
SETUP_REMEDIATION_MSG = (
    "See requirements-sam31.txt, docs/sam31_setup.md, and "
    "notebooks/sam31_colab_setup.ipynb for isolated CUDA/Python >=3.12 setup "
    "and gated facebook/sam3.1 checkpoint instructions. "
    "Silent fallback to SAM 2.1 or YOLOv8 is disabled."
)


class Sam31UnavailableError(RuntimeError):
    """Raised when SAM 3.1 prerequisites, API contracts, or hardware are unavailable."""


@dataclass
class Sam31Config:
    """Configuration for SAM 3.1 Object Multiplex person discovery and propagation."""

    version: str = "sam3.1"
    checkpoint_path: str = "models/sam3.1_multiplex.pt"
    bpe_path: str | None = None
    text_prompt: str = "person"
    min_score: float = 0.25
    min_mask_area: int = 16
    dup_mask_iou_thresh: float = 0.50
    dup_containment_thresh: float = 0.70
    rediscovery_interval: int = 0
    use_cpu_offload: bool = False
    use_fa3: bool | None = None
    max_objects: int | None = None
    default_fps: float = 30.0

    def __post_init__(self) -> None:
        if self.version != "sam3.1":
            raise Sam31UnavailableError(
                f"Only version='sam3.1' is supported (got {self.version!r}). "
                f"{SETUP_REMEDIATION_MSG}"
            )
        if not str(self.text_prompt).strip():
            raise ValueError("sam31.text_prompt must be a non-empty string")
        if not (0.0 <= float(self.min_score) <= 1.0):
            raise ValueError(f"min_score must be in [0, 1], got {self.min_score}")
        if int(self.min_mask_area) < 1:
            raise ValueError(f"min_mask_area must be >= 1, got {self.min_mask_area}")
        if not (0.0 < float(self.dup_mask_iou_thresh) <= 1.0):
            raise ValueError(
                f"dup_mask_iou_thresh must be in (0, 1], got {self.dup_mask_iou_thresh}"
            )
        if not (0.0 < float(self.dup_containment_thresh) <= 1.0):
            raise ValueError(
                f"dup_containment_thresh must be in (0, 1], got {self.dup_containment_thresh}"
            )
        if int(self.rediscovery_interval) < 0:
            raise ValueError(
                f"rediscovery_interval must be >= 0, got {self.rediscovery_interval}"
            )
        if self.max_objects is not None and int(self.max_objects) < 1:
            raise ValueError(f"max_objects must be >= 1 or None, got {self.max_objects}")
        if float(self.default_fps) <= 0 or not math.isfinite(float(self.default_fps)):
            raise ValueError(f"default_fps must be finite and > 0, got {self.default_fps}")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any] | None) -> "Sam31Config":
        if cfg is None:
            return cls()
        section = cfg.get("sam31", cfg)
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise TypeError(f"Expected mapping for sam31 config, got {type(section).__name__}")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in section.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class Sam31Observation:
    """Validated single-frame SAM 3.1 person observation."""

    frame_index: int
    timestamp: float
    sam_obj_id: int
    box: Box
    mask: np.ndarray
    mask_area: int
    confidence: float
    source: str = "sam31_propagate"

    def __post_init__(self) -> None:
        if self.source not in VALID_OBSERVATION_SOURCES:
            raise ValueError(
                f"Invalid observation source {self.source!r}; expected one of {VALID_OBSERVATION_SOURCES}"
            )


@dataclass(frozen=True)
class Sam31PreflightReport:
    """Structured readiness report for SAM 3.1 GPU inference."""

    python_version: str
    python_ok: bool
    torch_version: str
    torch_ok: bool
    cuda_available: bool
    cuda_build: str | None
    cuda_version_ok: bool
    gpu_name: str | None
    vram_total_mb: int | None
    vram_free_mb: int | None
    bf16_supported: bool
    fp16_supported: bool
    sam3_installed: bool
    sam3_revision: str | None
    sam31_supported: bool
    checkpoint_path: str
    checkpoint_exists: bool
    checkpoint_sha256: str | None
    hf_token_configured: bool
    ready_for_gpu_inference: bool
    missing_prerequisites: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_major_minor(version_str: str | None) -> tuple[int, int] | None:
    if not version_str:
        return None
    clean = str(version_str).strip().split("+", 1)[0].split("-", 1)[0]
    parts = clean.split(".")
    if len(parts) < 2:
        return None
    digits = []
    for part in parts[:2]:
        prefix = ""
        for ch in part:
            if ch.isdigit():
                prefix += ch
            else:
                break
        if not prefix:
            return None
        digits.append(int(prefix))
    return digits[0], digits[1]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_checkpoint_path(config: Mapping[str, Any] | Sam31Config | None) -> str:
    if isinstance(config, Sam31Config):
        return config.checkpoint_path
    if isinstance(config, Mapping):
        sub = config.get("sam31", config)
        if isinstance(sub, Mapping) and sub.get("checkpoint_path"):
            return str(sub["checkpoint_path"])
        if config.get("checkpoint_path"):
            return str(config["checkpoint_path"])
    return Sam31Config.checkpoint_path


def _extract_literal_strings_from_ast(node: ast.AST) -> list[str] | None:
    """Return literal string choices if an AST annotation constrains via Literal[...]."""
    if isinstance(node, ast.Subscript):
        val = node.value
        name = (
            val.id
            if isinstance(val, ast.Name)
            else (val.attr if isinstance(val, ast.Attribute) else None)
        )
        if name == "Literal":
            sl = node.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            return [
                e.value
                for e in elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
        if name == "Optional":
            return _extract_literal_strings_from_ast(node.slice)
        if name == "Union":
            sl = node.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            collected: list[str] = []
            for elt in elts:
                sub = _extract_literal_strings_from_ast(elt)
                if sub is None:
                    return None
                collected.extend(sub)
            return collected
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _extract_literal_strings_from_ast(node.left)
        right = _extract_literal_strings_from_ast(node.right)
        if left is not None and isinstance(node.right, ast.Constant) and node.right.value is None:
            return left
        if right is not None and isinstance(node.left, ast.Constant) and node.left.value is None:
            return right
        if left is not None and right is not None:
            return left + right
        return None
    return None


def _version_annotation_allows_sam31(ann: Any, builder: Any) -> bool:
    if ann is inspect.Parameter.empty:
        return True
    resolved_ann = ann
    if isinstance(ann, str):
        try:
            hints = typing.get_type_hints(builder)
            if "version" in hints:
                resolved_ann = hints["version"]
        except Exception:
            resolved_ann = ann

    if isinstance(resolved_ann, str):
        try:
            expr = ast.parse(resolved_ann.strip(), mode="eval").body
        except SyntaxError:
            return True
        vals = _extract_literal_strings_from_ast(expr)
        if vals is not None and "sam3.1" not in vals:
            return False
        return True

    origin = typing.get_origin(resolved_ann)
    args = typing.get_args(resolved_ann)
    if origin is typing.Literal:
        return "sam3.1" in args
    if origin in (typing.Union, getattr(types, "UnionType", object)):
        literal_vals: list[str] = []
        for arg in args:
            if arg is type(None):
                continue
            if typing.get_origin(arg) is typing.Literal:
                literal_vals.extend(v for v in typing.get_args(arg) if isinstance(v, str))
            else:
                return True
        if literal_vals:
            return "sam3.1" in literal_vals
    return True


def _inspect_sam3_package() -> tuple[bool, str | None, bool]:
    """Check if ``sam3`` and ``build_sam3_predictor(version='sam3.1')`` are available."""
    try:
        sam3_mod = importlib.import_module("sam3")
    except Exception:
        return False, None, False

    revision: str | None = None
    mod_ver = getattr(sam3_mod, "__version__", None)
    if mod_ver:
        revision = str(mod_ver)
    else:
        try:
            dist = importlib.metadata.distribution("sam3")
            direct_url = dist.read_text("direct_url.json")
            if direct_url:
                info = json.loads(direct_url)
                vcs = info.get("vcs_info") or {}
                revision = vcs.get("commit_id") or dist.version
            else:
                revision = dist.version
        except Exception:
            revision = None

    try:
        builder_mod = importlib.import_module("sam3.model_builder")
        builder = getattr(builder_mod, "build_sam3_predictor", None)
    except Exception:
        return True, revision, False

    if builder is None or not callable(builder):
        return True, revision, False

    try:
        sig = inspect.signature(builder)
    except (TypeError, ValueError):
        return True, revision, False

    if "version" not in sig.parameters:
        return True, revision, False

    param = sig.parameters["version"]
    if not _version_annotation_allows_sam31(param.annotation, builder):
        return True, revision, False

    return True, revision, True


def _resolve_cuda_device_index(device: str) -> int:
    if device.startswith("cuda:"):
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def preflight_sam31(
    config: Mapping[str, Any] | Sam31Config | None = None,
    *,
    device: str = "auto",
    compute_checksum: bool = False,
) -> Sam31PreflightReport:
    """Verify Python, PyTorch, CUDA, ``sam3``, checkpoint, and HF token readiness.

    Secret environment variables (``HF_TOKEN``, ``HUGGINGFACE_HUB_TOKEN``) are
    checked strictly as booleans and never stored or emitted.
    """
    py_major, py_minor, py_micro = (
        int(sys.version_info[0]),
        int(sys.version_info[1]),
        int(sys.version_info[2]),
    )
    py_ver = f"{py_major}.{py_minor}.{py_micro}"
    python_ok = (py_major, py_minor) >= (3, 12)

    torch_version = "not installed"
    torch_ok = False
    cuda_available = False
    cuda_build: str | None = None
    cuda_version_ok = False
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    bf16_supported = False
    fp16_supported = False

    try:
        torch = importlib.import_module("torch")
        torch_version = str(getattr(torch, "__version__", "unknown"))
        parsed_torch = _parse_major_minor(torch_version)
        torch_ok = parsed_torch is not None and parsed_torch >= (2, 7)

        cuda_build_raw = getattr(getattr(torch, "version", None), "cuda", None)
        cuda_build = str(cuda_build_raw) if cuda_build_raw else None
        parsed_cuda = _parse_major_minor(cuda_build)
        cuda_version_ok = parsed_cuda is not None and parsed_cuda >= (12, 6)

        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and bool(cuda_mod.is_available()):
            cuda_available = True
            idx = _resolve_cuda_device_index(device)
            try:
                gpu_name = str(cuda_mod.get_device_name(idx))
            except Exception:
                gpu_name = None
            try:
                free_bytes, total_bytes = cuda_mod.mem_get_info(idx)
                vram_free_mb = int(free_bytes // (1024 * 1024))
                vram_total_mb = int(total_bytes // (1024 * 1024))
            except Exception:
                try:
                    props = cuda_mod.get_device_properties(idx)
                    vram_total_mb = int(props.total_memory // (1024 * 1024))
                except Exception:
                    pass
            try:
                bf16_fn = getattr(cuda_mod, "is_bf16_supported", None)
                bf16_supported = bool(bf16_fn()) if callable(bf16_fn) else False
            except Exception:
                bf16_supported = False
            try:
                cap = cuda_mod.get_device_capability(idx)
                fp16_supported = tuple(cap) >= (5, 3)
            except Exception:
                fp16_supported = True
    except Exception:
        pass

    sam3_installed, sam3_revision, sam31_supported = _inspect_sam3_package()

    checkpoint_path = _resolve_checkpoint_path(config)
    ckpt_file = Path(checkpoint_path)
    checkpoint_exists = ckpt_file.is_file()
    checkpoint_sha256 = (
        _sha256_file(ckpt_file) if (compute_checksum and checkpoint_exists) else None
    )

    hf_token_configured = bool(
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
    )

    missing: list[str] = []
    if not python_ok:
        missing.append(f"Python >= 3.12 required (found {py_ver})")
    if not torch_ok:
        missing.append(f"PyTorch >= 2.7 required (found {torch_version})")
    if not cuda_available:
        missing.append("CUDA GPU runtime unavailable (torch.cuda.is_available() is False)")
    if not cuda_version_ok:
        missing.append(f"PyTorch CUDA build >= 12.6 required (found {cuda_build or 'none'})")
    if not sam3_installed:
        missing.append("Package 'sam3' (facebookresearch/sam3) is not installed")
    elif not sam31_supported:
        missing.append(
            "Installed 'sam3' does not support build_sam3_predictor(version='sam3.1')"
        )
    if not checkpoint_exists:
        missing.append(f"SAM 3.1 checkpoint not found at {checkpoint_path!r}")
        if not hf_token_configured:
            missing.append(
                "HF_TOKEN or HUGGINGFACE_HUB_TOKEN not configured for gated facebook/sam3.1 download"
            )

    ready = (
        python_ok
        and torch_ok
        and cuda_available
        and cuda_version_ok
        and sam3_installed
        and sam31_supported
        and checkpoint_exists
    )

    return Sam31PreflightReport(
        python_version=py_ver,
        python_ok=python_ok,
        torch_version=torch_version,
        torch_ok=torch_ok,
        cuda_available=cuda_available,
        cuda_build=cuda_build,
        cuda_version_ok=cuda_version_ok,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        bf16_supported=bf16_supported,
        fp16_supported=fp16_supported,
        sam3_installed=sam3_installed,
        sam3_revision=sam3_revision,
        sam31_supported=sam31_supported,
        checkpoint_path=checkpoint_path,
        checkpoint_exists=checkpoint_exists,
        checkpoint_sha256=checkpoint_sha256,
        hf_token_configured=hf_token_configured,
        ready_for_gpu_inference=ready,
        missing_prerequisites=missing,
    )


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def _mask_iou_and_containment(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    area_a = int(a.sum())
    area_b = int(b.sum())
    if area_a <= 0 or area_b <= 0:
        return 0.0, 0.0
    inter = int(np.logical_and(a, b).sum())
    if inter <= 0:
        return 0.0, 0.0
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    containment = inter / min(area_a, area_b)
    return float(iou), float(containment)


def _xywh_to_clipped_xyxy(
    xywh: Sequence[float] | np.ndarray,
    frame_shape: tuple[int, int],
) -> Box | None:
    height, width = frame_shape
    if len(xywh) < 4:
        return None
    bx, by, bw, bh = (float(xywh[0]), float(xywh[1]), float(xywh[2]), float(xywh[3]))
    if not (
        math.isfinite(bx)
        and math.isfinite(by)
        and math.isfinite(bw)
        and math.isfinite(bh)
    ):
        return None
    if bw <= 0.0 or bh <= 0.0:
        return None

    # Normalized [0, 1] detection vs pixel-scale xywh.
    is_normalized = (
        width > 2
        and height > 2
        and max(abs(bx), abs(by), abs(bw), abs(bh)) <= 1.0 + 1e-3
        and bx >= -1e-3
        and by >= -1e-3
    )
    if is_normalized:
        x1_f = bx * width
        y1_f = by * height
        x2_f = (bx + bw) * width
        y2_f = (by + bh) * height
    else:
        x1_f = bx
        y1_f = by
        x2_f = bx + bw
        y2_f = by + bh

    x1 = max(0, min(width, int(round(x1_f))))
    y1 = max(0, min(height, int(round(y1_f))))
    x2 = max(0, min(width, int(round(x2_f))))
    y2 = max(0, min(height, int(round(y2_f))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _coerce_binary_mask(raw_mask: Any, frame_shape: tuple[int, int]) -> np.ndarray:
    height, width = frame_shape
    arr = _to_numpy(raw_mask)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise Sam31UnavailableError(
            f"Expected 2D per-instance mask, got shape {arr.shape}"
        )
    if arr.dtype == np.bool_:
        mask = arr
    elif np.issubdtype(arr.dtype, np.floating):
        mask = arr > 0.5
    else:
        mask = arr > 0
    if mask.shape != (height, width):
        resized = cv2.resize(
            mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        )
        mask = resized > 0
    return np.ascontiguousarray(mask, dtype=bool)


def decode_sam31_outputs(
    outputs: Mapping[str, Any],
    frame_idx: int,
    timestamp: float,
    frame_shape: tuple[int, int],
    *,
    min_mask_area: int = 16,
    min_score: float = 0.25,
    dup_mask_iou_thresh: float = 0.50,
    dup_containment_thresh: float = 0.70,
    source: str = "sam31_propagate",
    preferred_obj_ids: set[int] | frozenset[int] | None = None,
) -> list[Sam31Observation]:
    """Validate and decode SAM 3.1 ``outputs`` into deduplicated ``Sam31Observation`` items."""
    if not isinstance(outputs, Mapping):
        raise Sam31UnavailableError(
            f"Expected dict-like SAM 3.1 outputs, got {type(outputs).__name__}"
        )
    missing_keys = [k for k in REQUIRED_SAM31_KEYS if k not in outputs]
    if missing_keys:
        raise Sam31UnavailableError(
            f"SAM 3.1 predictor output schema mismatch: missing keys {missing_keys}; "
            f"present keys={sorted(outputs.keys())}"
        )

    height, width = int(frame_shape[0]), int(frame_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"frame_shape must be positive, got {frame_shape}")

    masks_raw = _to_numpy(outputs["out_binary_masks"])
    if masks_raw.size == 0:
        return []
    if masks_raw.ndim == 2:
        masks_raw = masks_raw[None, ...]
    elif masks_raw.ndim == 4 and masks_raw.shape[1] == 1:
        masks_raw = masks_raw[:, 0, :, :]
    elif masks_raw.ndim != 3:
        raise Sam31UnavailableError(
            f"Unexpected out_binary_masks shape {masks_raw.shape}; expected (N, H, W)"
        )

    num_instances = int(masks_raw.shape[0])
    if num_instances == 0:
        return []

    probs_raw = _to_numpy(outputs["out_probs"]).reshape(-1)
    obj_ids_raw = _to_numpy(outputs["out_obj_ids"]).reshape(-1)
    if probs_raw.shape[0] != num_instances or obj_ids_raw.shape[0] != num_instances:
        raise Sam31UnavailableError(
            "SAM 3.1 output length mismatch: "
            f"masks={num_instances}, probs={probs_raw.shape[0]}, obj_ids={obj_ids_raw.shape[0]}"
        )

    boxes_raw_val = outputs["out_boxes_xywh"]
    boxes_raw = _to_numpy(boxes_raw_val) if boxes_raw_val is not None else None
    if boxes_raw is not None and boxes_raw.size > 0:
        if boxes_raw.ndim == 1 and num_instances == 1 and boxes_raw.shape[0] == 4:
            boxes_raw = boxes_raw[None, :]
        elif boxes_raw.ndim != 2 or boxes_raw.shape[0] != num_instances or boxes_raw.shape[1] < 4:
            boxes_raw = None

    candidates: list[Sam31Observation] = []
    for idx in range(num_instances):
        score = float(probs_raw[idx])
        if not math.isfinite(score) or score < float(min_score):
            continue

        raw_id = float(obj_ids_raw[idx])
        if not math.isfinite(raw_id):
            continue
        sam_obj_id = int(round(raw_id))

        mask = _coerce_binary_mask(masks_raw[idx], (height, width))
        area = int(mask.sum())
        if area <= 0 or area < int(min_mask_area):
            continue

        box: Box | None = None
        if boxes_raw is not None:
            box = _xywh_to_clipped_xyxy(boxes_raw[idx], (height, width))
        if box is None:
            box = mask_box(mask)
        if box is None:
            continue

        candidates.append(
            Sam31Observation(
                frame_index=int(frame_idx),
                timestamp=float(timestamp),
                sam_obj_id=sam_obj_id,
                box=box,
                mask=mask,
                mask_area=area,
                confidence=score,
                source=source,
            )
        )

    # Suppress duplicate instances; prioritize active preferred_obj_ids when provided,
    # otherwise sort strictly in descending confidence order.
    if preferred_obj_ids:
        candidates.sort(
            key=lambda o: (
                0 if o.sam_obj_id in preferred_obj_ids else 1,
                -o.confidence,
                -o.mask_area,
                o.sam_obj_id,
            )
        )
    else:
        candidates.sort(key=lambda o: (-o.confidence, -o.mask_area, o.sam_obj_id))
    kept: list[Sam31Observation] = []
    for cand in candidates:
        is_dup = False
        for existing in kept:
            iou, containment = _mask_iou_and_containment(cand.mask, existing.mask)
            if iou >= dup_mask_iou_thresh or containment >= dup_containment_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


class Sam31FrameSource:
    """Standalone clip-sliced reader for MP4 videos and integer-stem JPEG directories."""

    def __init__(
        self,
        path: Path,
        start_frame: int = 0,
        max_frames: int | None = None,
        default_fps: float = 30.0,
    ) -> None:
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0 or None, got {max_frames}")
        if default_fps <= 0 or not math.isfinite(default_fps):
            raise ValueError(f"default_fps must be finite and > 0, got {default_fps}")

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Input path does not exist: {self.path}")

        self.start_frame = int(start_frame)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.default_fps = float(default_fps)
        self._cap: cv2.VideoCapture | None = None
        self._frame_paths: list[Path] = []
        self._total_source_frames: int = 0
        self.is_directory = self.path.is_dir()

        if self.is_directory:
            jpeg_files = [
                p
                for p in self.path.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
            ]
            if not jpeg_files:
                raise ValueError(f"No .jpg/.jpeg frames found in directory: {self.path}")
            try:
                jpeg_files.sort(key=lambda p: int(p.stem))
            except ValueError as exc:
                raise ValueError(
                    f"JPEG directory must use integer-stem filenames: {self.path}"
                ) from exc

            self._total_source_frames = len(jpeg_files)
            end_frame = (
                self.start_frame + self.max_frames
                if self.max_frames is not None
                else len(jpeg_files)
            )
            self._frame_paths = jpeg_files[self.start_frame : end_frame]

            probe_path = self._frame_paths[0] if self._frame_paths else jpeg_files[0]
            probe_img = self._decode_image_file(probe_path)
            height, width = int(probe_img.shape[0]), int(probe_img.shape[1])
            self._fps = self.default_fps
            self._frame_shape = (height, width)
            self._info = VideoInfo(
                fps=self._fps,
                width=width,
                height=height,
                frame_count=len(self._frame_paths),
            )
        elif self.path.is_file():
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"Could not open video file: {self.path}")
            try:
                raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                self._fps = (
                    raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else self.default_fps
                )
                raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                total_count = (
                    int(raw_count) if (math.isfinite(raw_count) and raw_count > 0) else None
                )
                self._total_source_frames = total_count or 0

                if self.start_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.start_frame))
                ok, first_frame = cap.read()
                if not ok or first_frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                    for idx in range(self.start_frame + 1):
                        ok, first_frame = cap.read()
                        if not ok or first_frame is None:
                            if idx < self.start_frame:
                                first_frame = None
                            break
                if first_frame is None and self.max_frames != 0:
                    raise ValueError(
                        f"Could not decode frame at start_frame={self.start_frame} from {self.path}"
                    )

                if first_frame is not None:
                    height, width = int(first_frame.shape[0]), int(first_frame.shape[1])
                else:
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    if height <= 0 or width <= 0:
                        raise ValueError(f"Invalid video dimensions in {self.path}")

                if total_count is not None:
                    avail = max(0, total_count - self.start_frame)
                    clip_count = (
                        min(avail, self.max_frames) if self.max_frames is not None else avail
                    )
                else:
                    clip_count = self.max_frames

                self._frame_shape = (height, width)
                self._info = VideoInfo(
                    fps=self._fps,
                    width=width,
                    height=height,
                    frame_count=clip_count,
                )
            finally:
                cap.release()
        else:
            raise ValueError(f"Unsupported input path: {self.path}")

    @staticmethod
    def _decode_image_file(path: Path) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image frame: {path}")
        return img

    @property
    def info(self) -> VideoInfo:
        return self._info

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self._frame_shape

    @property
    def frame_paths(self) -> list[Path]:
        return list(self._frame_paths)

    @property
    def total_source_frames(self) -> int:
        return self._total_source_frames

    def __len__(self) -> int:
        return int(self._info.frame_count) if self._info.frame_count is not None else 0

    def __enter__(self) -> "Sam31FrameSource":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read_frame(self, clip_frame_idx: int) -> np.ndarray:
        if clip_frame_idx < 0:
            raise IndexError(f"clip_frame_idx must be >= 0, got {clip_frame_idx}")
        if self._info.frame_count is not None and clip_frame_idx >= self._info.frame_count:
            raise IndexError(
                f"clip_frame_idx {clip_frame_idx} out of range [0, {self._info.frame_count})"
            )

        if self.is_directory:
            frame = self._decode_image_file(self._frame_paths[clip_frame_idx])
        else:
            if self._cap is None:
                self._cap = cv2.VideoCapture(str(self.path))
                if not self._cap.isOpened():
                    self._cap.release()
                    self._cap = None
                    raise ValueError(f"Could not open video file: {self.path}")
            abs_idx = self.start_frame + int(clip_frame_idx)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(abs_idx))
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise IndexError(
                    f"Could not read frame {clip_frame_idx} (absolute {abs_idx}) from {self.path}"
                )

        if frame.shape[:2] != self._frame_shape:
            raise ValueError(
                f"Resolution changed at clip frame {clip_frame_idx}: "
                f"expected {self._frame_shape}, got {frame.shape[:2]}"
            )
        return frame

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self.max_frames == 0:
            return
        if self.is_directory:
            for clip_idx, img_path in enumerate(self._frame_paths):
                frame = self._decode_image_file(img_path)
                if frame.shape[:2] != self._frame_shape:
                    raise ValueError(
                        f"Resolution changed at clip frame {clip_idx}: "
                        f"expected {self._frame_shape}, got {frame.shape[:2]}"
                    )
                yield clip_idx, clip_idx / self._fps, frame
            return

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Could not open video file: {self.path}")
        try:
            if self.start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.start_frame))
            clip_idx = 0
            limit = self._info.frame_count
            while limit is None or clip_idx < limit:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[:2] != self._frame_shape:
                    raise ValueError(
                        f"Resolution changed at clip frame {clip_idx}: "
                        f"expected {self._frame_shape}, got {frame.shape[:2]}"
                    )
                yield clip_idx, clip_idx / self._fps, frame
                clip_idx += 1
        finally:
            cap.release()


class Sam31VideoBackend:
    """Official SAM 3.1 Object Multiplex video predictor wrapper."""

    def __init__(
        self,
        config: Mapping[str, Any] | Sam31Config | None = None,
        device: str = "auto",
        *,
        predictor: Any | None = None,
    ) -> None:
        self.config = (
            config if isinstance(config, Sam31Config) else Sam31Config.from_dict(config)
        )
        self.device = device

        if predictor is not None:
            if not hasattr(predictor, "handle_request") or not hasattr(
                predictor, "handle_stream_request"
            ):
                raise Sam31UnavailableError(
                    "Injected SAM 3.1 predictor must expose 'handle_request' and "
                    "'handle_stream_request' methods."
                )
            self.predictor = predictor
            return

        report = preflight_sam31(self.config, device=device, compute_checksum=False)
        if not report.ready_for_gpu_inference:
            details = "; ".join(report.missing_prerequisites)
            raise Sam31UnavailableError(
                f"SAM 3.1 GPU inference prerequisites are missing: {details}. "
                f"{SETUP_REMEDIATION_MSG}"
            )

        try:
            builder_mod = importlib.import_module("sam3.model_builder")
            build_sam3_predictor = getattr(builder_mod, "build_sam3_predictor")
        except Exception as exc:
            raise Sam31UnavailableError(
                f"Failed to import sam3.model_builder.build_sam3_predictor: {exc}. "
                f"{SETUP_REMEDIATION_MSG}"
            ) from exc

        sig = inspect.signature(build_sam3_predictor)
        if "version" not in sig.parameters:
            raise Sam31UnavailableError(
                "Installed build_sam3_predictor does not accept a 'version' parameter "
                f"for version='sam3.1'. {SETUP_REMEDIATION_MSG}"
            )

        kwargs: dict[str, Any] = {"version": "sam3.1"}
        if "checkpoint_path" in sig.parameters:
            kwargs["checkpoint_path"] = self.config.checkpoint_path
        if "bpe_path" in sig.parameters and self.config.bpe_path is not None:
            kwargs["bpe_path"] = self.config.bpe_path
        if "use_fa3" in sig.parameters and self.config.use_fa3 is not None:
            kwargs["use_fa3"] = self.config.use_fa3
        if "gpus_to_use" in sig.parameters and device.startswith("cuda"):
            kwargs["gpus_to_use"] = [_resolve_cuda_device_index(device)]

        try:
            self.predictor = build_sam3_predictor(**kwargs)
        except Sam31UnavailableError:
            raise
        except Exception as exc:
            raise Sam31UnavailableError(
                f"Failed to build SAM 3.1 predictor with version='sam3.1': {exc}. "
                f"{SETUP_REMEDIATION_MSG}"
            ) from exc

    def _stage_clip_if_needed(
        self,
        resource_path: Path,
        frame_source: Sam31FrameSource,
        start_frame: int,
        max_frames: int | None,
    ) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
        """Stage a 0-based clip directory when slicing an MP4 or JPEG sequence."""
        num_frames = len(frame_source)
        needs_slicing = start_frame > 0 or (
            max_frames is not None
            and (
                frame_source.total_source_frames == 0
                or num_frames < frame_source.total_source_frames
            )
        )
        if not needs_slicing:
            return resource_path, None

        temp_dir = tempfile.TemporaryDirectory(prefix="sam31_clip_")
        staged_root = Path(temp_dir.name)
        if frame_source.is_directory:
            for clip_idx, src_path in enumerate(frame_source.frame_paths):
                dst_path = staged_root / f"{clip_idx:06d}{src_path.suffix.lower()}"
                try:
                    os.link(src_path, dst_path)
                except OSError:
                    shutil.copy2(src_path, dst_path)
        else:
            for clip_idx, _, bgr_frame in frame_source:
                dst_path = staged_root / f"{clip_idx:06d}.jpg"
                ok, encoded = cv2.imencode(".jpg", bgr_frame)
                if not ok:
                    temp_dir.cleanup()
                    raise RuntimeError(f"Failed to encode sliced clip frame {clip_idx}")
                dst_path.write_bytes(encoded.tobytes())
        return staged_root, temp_dir

    def remove_object(self, session_id: str, obj_id: int) -> Any:
        """Issue an optional ``remove_object`` request to the active SAM 3.1 session."""
        return self.predictor.handle_request(
            {
                "type": "remove_object",
                "session_id": session_id,
                "obj_id": int(obj_id),
            }
        )

    def reseed_object(
        self,
        session_id: str,
        frame_index: int,
        *,
        bounding_boxes: Sequence[Sequence[float]] | None = None,
        box_labels: Sequence[int] | None = None,
        masks: np.ndarray | None = None,
        obj_id: int | None = None,
    ) -> Any:
        """Issue an optional visual ``add_prompt`` reseed request."""
        req: dict[str, Any] = {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": int(frame_index),
        }
        if bounding_boxes is not None:
            req["bounding_boxes"] = [list(b) for b in bounding_boxes]
        if box_labels is not None:
            req["box_labels"] = [int(v) for v in box_labels]
        if masks is not None:
            req["masks"] = masks
        if obj_id is not None:
            req["obj_id"] = int(obj_id)
        return self.predictor.handle_request(req)

    def _deduplicate_rediscovered(
        self,
        raw_outputs: Mapping[str, Any],
        frame_idx: int,
        timestamp: float,
        frame_shape: tuple[int, int],
        known_active_ids: set[int],
        suppressed_obj_ids: set[int],
        reference_obs: list[Sam31Observation],
        session_id: str,
        source: str,
    ) -> list[Sam31Observation]:
        """Decode rediscovery frame while preferring active SAM IDs and removing duplicates."""
        decoded = decode_sam31_outputs(
            raw_outputs,
            frame_idx,
            timestamp,
            frame_shape,
            min_mask_area=self.config.min_mask_area,
            min_score=self.config.min_score,
            dup_mask_iou_thresh=self.config.dup_mask_iou_thresh,
            dup_containment_thresh=self.config.dup_containment_thresh,
            source=source,
            preferred_obj_ids=known_active_ids,
        )
        filtered = [obs for obs in decoded if obs.sam_obj_id not in suppressed_obj_ids]
        kept: list[Sam31Observation] = []
        active_refs = list(reference_obs)
        for obs in sorted(
            filtered,
            key=lambda o: (0 if o.sam_obj_id in known_active_ids else 1, -o.confidence, -o.mask_area),
        ):
            if obs.sam_obj_id not in known_active_ids and active_refs:
                dup_of_active = False
                for active in active_refs:
                    iou, containment = _mask_iou_and_containment(obs.mask, active.mask)
                    if (
                        iou >= self.config.dup_mask_iou_thresh
                        or containment >= self.config.dup_containment_thresh
                    ):
                        dup_of_active = True
                        break
                if dup_of_active:
                    suppressed_obj_ids.add(obs.sam_obj_id)
                    continue
            kept.append(obs)
            active_refs.append(obs)

        kept_ids = {obs.sam_obj_id for obs in kept}
        # Only remove newly spawned SAM IDs that actually duplicated an active/kept mask.
        masks_raw = _to_numpy(raw_outputs["out_binary_masks"])
        if masks_raw.ndim == 2:
            masks_raw = masks_raw[None, ...]
        elif masks_raw.ndim == 4 and masks_raw.shape[1] == 1:
            masks_raw = masks_raw[:, 0, :, :]
        probs_raw = _to_numpy(raw_outputs["out_probs"]).reshape(-1)
        obj_ids_raw = _to_numpy(raw_outputs["out_obj_ids"]).reshape(-1)
        if masks_raw.ndim == 3 and len(obj_ids_raw) == masks_raw.shape[0]:
            for idx, raw_val in enumerate(obj_ids_raw):
                if not math.isfinite(float(raw_val)):
                    continue
                cand_id = int(round(float(raw_val)))
                if cand_id in known_active_ids or cand_id in kept_ids or cand_id in suppressed_obj_ids:
                    continue
                if idx < len(probs_raw) and (
                    not math.isfinite(float(probs_raw[idx]))
                    or float(probs_raw[idx]) < float(self.config.min_score)
                ):
                    continue
                cand_mask = _coerce_binary_mask(masks_raw[idx], frame_shape)
                if int(cand_mask.sum()) < int(self.config.min_mask_area):
                    continue
                if any(
                    (
                        _mask_iou_and_containment(cand_mask, ref.mask)[0]
                        >= self.config.dup_mask_iou_thresh
                        or _mask_iou_and_containment(cand_mask, ref.mask)[1]
                        >= self.config.dup_containment_thresh
                    )
                    for ref in active_refs
                ):
                    suppressed_obj_ids.add(cand_id)
                    try:
                        self.remove_object(session_id, cand_id)
                    except Exception as exc:
                        logger.debug(
                            "Could not remove redundant rediscovered SAM obj_id=%s: %s",
                            cand_id,
                            exc,
                        )
        return kept

    def _apply_object_cap(
        self, observations: list[Sam31Observation], frame_idx: int
    ) -> list[Sam31Observation]:
        cap = self.config.max_objects
        if cap is not None and len(observations) > cap:
            logger.warning(
                "Frame %d returned %d SAM 3.1 objects exceeding max_objects=%d; truncating lowest-confidence detections.",
                frame_idx,
                len(observations),
                cap,
            )
            observations = sorted(
                observations, key=lambda o: (-o.confidence, -o.mask_area, o.sam_obj_id)
            )[:cap]
        return observations

    def run_video_session(
        self,
        resource_path: Path,
        *,
        fps: float = 30.0,
        start_frame: int = 0,
        max_frames: int | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> Iterator[tuple[int, float, list[Sam31Observation]]]:
        """Run forward-only SAM 3.1 video session and yield clip-relative ``(frame_idx, timestamp, obs)``."""
        src_path = Path(resource_path)
        with Sam31FrameSource(
            src_path,
            start_frame=start_frame,
            max_frames=max_frames,
            default_fps=fps,
        ) as frame_source:
            num_frames = len(frame_source)
            if num_frames == 0:
                return
            resolved_fps = frame_source.fps
            resolved_shape = frame_shape if frame_shape is not None else frame_source.frame_shape

            temp_dir: tempfile.TemporaryDirectory[str] | None = None
            session_id: str | None = None
            try:
                session_resource, temp_dir = self._stage_clip_if_needed(
                    src_path, frame_source, start_frame, max_frames
                )
                start_resp = self.predictor.handle_request(
                    {
                        "type": "start_session",
                        "resource_path": str(session_resource),
                    }
                )
                if not isinstance(start_resp, Mapping) or "session_id" not in start_resp:
                    raise Sam31UnavailableError(
                        "SAM 3.1 start_session response missing 'session_id'."
                    )
                session_id = str(start_resp["session_id"])

                interval = int(self.config.rediscovery_interval)
                if interval > 0:
                    windows = [
                        (w_start, min(num_frames, w_start + interval))
                        for w_start in range(0, num_frames, interval)
                    ]
                else:
                    windows = [(0, num_frames)]

                known_active_ids: set[int] = set()
                suppressed_obj_ids: set[int] = set()
                last_observations: list[Sam31Observation] = []
                emitted_frames: set[int] = set()

                for w_start, w_end in windows:
                    prompt_resp = self.predictor.handle_request(
                        {
                            "type": "add_prompt",
                            "session_id": session_id,
                            "frame_index": int(w_start),
                            "text": self.config.text_prompt,
                        }
                    )
                    prompt_outputs = (
                        prompt_resp.get("outputs") if isinstance(prompt_resp, Mapping) else None
                    )

                    w_len = w_end - w_start
                    stream_req = {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": "forward",
                        "start_frame_index": int(w_start),
                        "max_frame_num_to_track": int(w_len),
                    }

                    window_emitted_start = False

                    def _emit_prompt_frame() -> tuple[int, float, list[Sam31Observation]]:
                        nonlocal last_observations, window_emitted_start
                        if prompt_outputs is None:
                            raise Sam31UnavailableError(
                                f"SAM 3.1 predictor did not yield frame {w_start} or return 'outputs' from add_prompt."
                            )
                        pts = w_start / resolved_fps
                        if w_start > 0:
                            p_decoded = self._deduplicate_rediscovered(
                                prompt_outputs,
                                w_start,
                                pts,
                                resolved_shape,
                                known_active_ids,
                                suppressed_obj_ids,
                                last_observations,
                                session_id,
                                "sam31_prompt",
                            )
                        else:
                            p_decoded = decode_sam31_outputs(
                                prompt_outputs,
                                w_start,
                                pts,
                                resolved_shape,
                                min_mask_area=self.config.min_mask_area,
                                min_score=self.config.min_score,
                                dup_mask_iou_thresh=self.config.dup_mask_iou_thresh,
                                dup_containment_thresh=self.config.dup_containment_thresh,
                                source="sam31_prompt",
                            )
                        p_decoded = self._apply_object_cap(p_decoded, w_start)
                        for o in p_decoded:
                            known_active_ids.add(o.sam_obj_id)
                        last_observations = p_decoded
                        emitted_frames.add(w_start)
                        window_emitted_start = True
                        return w_start, pts, p_decoded

                    for out in self.predictor.handle_stream_request(stream_req):
                        if not isinstance(out, Mapping) or "frame_index" not in out or "outputs" not in out:
                            raise Sam31UnavailableError(
                                "SAM 3.1 propagate_in_video response must include 'frame_index' and 'outputs'."
                            )
                        f_idx = int(out["frame_index"])
                        if f_idx < w_start or f_idx >= w_end or f_idx in emitted_frames:
                            continue

                        if f_idx > w_start and not window_emitted_start and w_start not in emitted_frames:
                            yield _emit_prompt_frame()

                        ts = f_idx / resolved_fps
                        obs_source = "sam31_prompt" if f_idx == w_start else "sam31_propagate"
                        if w_start > 0 and f_idx == w_start:
                            decoded = self._deduplicate_rediscovered(
                                out["outputs"],
                                f_idx,
                                ts,
                                resolved_shape,
                                known_active_ids,
                                suppressed_obj_ids,
                                last_observations,
                                session_id,
                                obs_source,
                            )
                        else:
                            decoded = decode_sam31_outputs(
                                out["outputs"],
                                f_idx,
                                ts,
                                resolved_shape,
                                min_mask_area=self.config.min_mask_area,
                                min_score=self.config.min_score,
                                dup_mask_iou_thresh=self.config.dup_mask_iou_thresh,
                                dup_containment_thresh=self.config.dup_containment_thresh,
                                source=obs_source,
                            )
                            decoded = [
                                o for o in decoded if o.sam_obj_id not in suppressed_obj_ids
                            ]
                        decoded = self._apply_object_cap(decoded, f_idx)
                        for o in decoded:
                            known_active_ids.add(o.sam_obj_id)
                        last_observations = decoded
                        emitted_frames.add(f_idx)
                        if f_idx == w_start:
                            window_emitted_start = True
                        yield f_idx, ts, decoded

                    # Fallback if a predictor yields no frames at all for a 1-frame window.
                    if not window_emitted_start and w_start not in emitted_frames:
                        yield _emit_prompt_frame()
            finally:
                if session_id is not None:
                    try:
                        self.predictor.handle_request(
                            {"type": "close_session", "session_id": session_id}
                        )
                    except Exception as close_exc:
                        logger.warning(
                            "Failed to close SAM 3.1 session %s cleanly: %s",
                            session_id,
                            close_exc,
                        )
                if temp_dir is not None:
                    temp_dir.cleanup()


class Sam31ObservationCache:
    """Compressed ``.npz`` + JSON cache for SAM 3.1 observations (CPU-only readable)."""

    @staticmethod
    def save(
        path: Path,
        observations_by_frame: Mapping[int, Sequence[Sam31Observation]],
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        target = Path(path)
        npz_path = target if target.suffix.lower() == ".npz" else target.with_suffix(".npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        frame_indices = sorted(int(k) for k in observations_by_frame.keys())
        records: list[dict[str, Any]] = []
        arrays: dict[str, Any] = {}
        mask_counter = 0

        for f_idx in frame_indices:
            for obs in observations_by_frame[f_idx]:
                mask_key = f"mask_{mask_counter}"
                mask_counter += 1
                arrays[mask_key] = np.asarray(obs.mask, dtype=bool)
                records.append(
                    {
                        "frame_index": int(obs.frame_index),
                        "timestamp": float(obs.timestamp),
                        "sam_obj_id": int(obs.sam_obj_id),
                        "box": [int(v) for v in obs.box],
                        "mask_area": int(obs.mask_area),
                        "confidence": float(obs.confidence),
                        "source": str(obs.source),
                        "mask_key": mask_key,
                    }
                )

        meta_payload: dict[str, Any] = {
            "schema_version": "1.0",
            "frame_indices": frame_indices,
            "num_observations": len(records),
            "metadata": dict(metadata) if metadata is not None else {},
            "records": records,
        }
        meta_json = json.dumps(meta_payload, indent=2)
        arrays["metadata_json"] = np.array(meta_json)

        np.savez_compressed(npz_path, **arrays)
        npz_path.with_suffix(".json").write_text(meta_json, encoding="utf-8")
        return npz_path

    @staticmethod
    def load(path: Path) -> tuple[dict[int, list[Sam31Observation]], dict[str, Any]]:
        target = Path(path)
        npz_path = target if target.suffix.lower() == ".npz" else target.with_suffix(".npz")
        if not npz_path.is_file():
            raise FileNotFoundError(f"SAM 3.1 observation cache not found: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as data:
            if "metadata_json" in data:
                meta_payload = json.loads(str(data["metadata_json"].item()))
            else:
                json_sidecar = npz_path.with_suffix(".json")
                if not json_sidecar.is_file():
                    raise ValueError(f"Cache metadata missing in {npz_path}")
                meta_payload = json.loads(json_sidecar.read_text(encoding="utf-8"))

            observations_by_frame: dict[int, list[Sam31Observation]] = {
                int(f_idx): [] for f_idx in meta_payload.get("frame_indices", [])
            }
            for rec in meta_payload.get("records", []):
                f_idx = int(rec["frame_index"])
                mask = np.asarray(data[rec["mask_key"]], dtype=bool)
                box_vals = rec["box"]
                obs = Sam31Observation(
                    frame_index=f_idx,
                    timestamp=float(rec["timestamp"]),
                    sam_obj_id=int(rec["sam_obj_id"]),
                    box=(int(box_vals[0]), int(box_vals[1]), int(box_vals[2]), int(box_vals[3])),
                    mask=mask,
                    mask_area=int(rec["mask_area"]),
                    confidence=float(rec["confidence"]),
                    source=str(rec.get("source", "sam31_cache")),
                )
                observations_by_frame.setdefault(f_idx, []).append(obs)

        user_metadata = dict(meta_payload.get("metadata", {}))
        return observations_by_frame, user_metadata
