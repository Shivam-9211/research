"""Pretrained Torchvision ViT-B/16 768-D appearance extraction and memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

EMBEDDING_DIM = 768
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP_MODES = ("direct_resize", "aspect_pad", "weights_transform")

Box = tuple[int, int, int, int]


@dataclass
class ViTFeatureConfig:
    """Configuration for ViT-B/16 crop preparation and appearance memory."""

    crop_mode: str = "direct_resize"
    min_crop_w: int = 8
    min_crop_h: int = 8
    min_mask_area: int = 16
    batch_size: int = 16
    ema_alpha: float = 0.15
    gallery_size: int = 8
    overlap_freeze_thresh: float = 0.20
    min_update_confidence: float = 0.50
    min_area_ratio: float = 0.55
    baseline_area_ema_alpha: float = 0.10

    def __post_init__(self) -> None:
        if self.crop_mode not in CROP_MODES:
            raise ValueError(
                f"ViTFeatureConfig.crop_mode must be one of {CROP_MODES}, got {self.crop_mode!r}"
            )
        for int_name, min_val in (
            ("min_crop_w", 1),
            ("min_crop_h", 1),
            ("min_mask_area", 0),
            ("batch_size", 1),
            ("gallery_size", 1),
        ):
            val = int(getattr(self, int_name))
            if val < min_val:
                raise ValueError(
                    f"ViTFeatureConfig.{int_name} must be >= {min_val}, got {val!r}"
                )
            setattr(self, int_name, val)

        for frac_name, low_open in (
            ("ema_alpha", True),
            ("overlap_freeze_thresh", False),
            ("min_update_confidence", False),
            ("min_area_ratio", False),
            ("baseline_area_ema_alpha", False),
        ):
            val = float(getattr(self, frac_name))
            valid_low = val > 0.0 if low_open else val >= 0.0
            if not math.isfinite(val) or not valid_low or val > 1.0:
                raise ValueError(f"ViTFeatureConfig.{frac_name} out of valid range: {val!r}")
            setattr(self, frac_name, val)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ViTFeatureConfig:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError(f"ViTFeatureConfig.from_dict expects a mapping or None, got {type(data)}")
        valid_names = {f.name for f in fields(cls)}
        int_fields = {"min_crop_w", "min_crop_h", "min_mask_area", "batch_size", "gallery_size"}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in valid_names or value is None:
                continue
            if key == "crop_mode":
                kwargs[key] = str(value)
            elif key in int_fields:
                kwargs[key] = int(value)
            else:
                kwargs[key] = float(value)
        return cls(**kwargs)


def unit_vector_768(vec: np.ndarray | None) -> np.ndarray | None:
    """Validate a 1D 768-D finite non-zero vector and return a `float32` unit vector."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != EMBEDDING_DIM:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    unit = (arr.astype(np.float64) / norm).astype(np.float32)
    if not np.all(np.isfinite(unit)):
        return None
    return unit


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Compute cosine similarity between two finite non-zero 1D vectors."""
    if a is None or b is None:
        return None
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.ndim != 1 or vb.ndim != 1 or va.shape != vb.shape or va.size == 0:
        return None
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        return None
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if not (math.isfinite(na) and math.isfinite(nb)) or na <= 0.0 or nb <= 0.0:
        return None
    sim = float(np.dot(va, vb) / (na * nb))
    if not math.isfinite(sim):
        return None
    return float(max(-1.0, min(1.0, sim)))


def extract_masked_rgb_crop(
    bgr_frame: np.ndarray,
    box: Box,
    mask: np.ndarray | None = None,
    *,
    min_w: int = 8,
    min_h: int = 8,
    min_mask_area: int = 16,
) -> np.ndarray | None:
    """Clip `box`, validate `mask` alignment, zero background pixels, and return RGB `uint8` crop."""
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR frame, got shape {bgr_frame.shape}")
    height, width = bgr_frame.shape[:2]

    if mask is not None and mask.shape != (height, width):
        raise ValueError(
            f"Mask shape {mask.shape} does not match frame resolution {(height, width)}"
        )

    if len(box) != 4:
        raise ValueError(f"Expected 4-element box, got {box!r}")
    x1 = max(0, min(width, int(round(box[0]))))
    y1 = max(0, min(height, int(round(box[1]))))
    x2 = max(0, min(width, int(round(box[2]))))
    y2 = max(0, min(height, int(round(box[3]))))

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w < min_w or crop_h < min_h:
        return None

    crop_bgr = bgr_frame[y1:y2, x1:x2].copy()
    if mask is not None:
        crop_mask = np.asarray(mask[y1:y2, x1:x2], dtype=bool)
        if int(np.count_nonzero(crop_mask)) < min_mask_area:
            return None
        crop_bgr[~crop_mask] = 0

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(crop_rgb, dtype=np.uint8)


def prepare_vit_tensor(
    rgb_crop: np.ndarray,
    crop_mode: str = "direct_resize",
    weights_transform: Any = None,
) -> torch.Tensor:
    """Convert an RGB `uint8` crop `(H, W, 3)` into a normalized `[3, 224, 224]` `float32` tensor."""
    if rgb_crop.ndim != 3 or rgb_crop.shape[2] != 3 or rgb_crop.size == 0:
        raise ValueError(f"Expected non-empty HxWx3 RGB crop, got shape {rgb_crop.shape}")
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {CROP_MODES}, got {crop_mode!r}")

    rgb_contig = np.ascontiguousarray(rgb_crop, dtype=np.uint8)

    if crop_mode == "weights_transform":
        if weights_transform is None:
            from torchvision.models import ViT_B_16_Weights

            weights_transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()
        tensor_uint8 = torch.from_numpy(rgb_contig).permute(2, 0, 1)
        out = weights_transform(tensor_uint8)
        return out.to(dtype=torch.float32)

    if crop_mode == "aspect_pad":
        h, w = rgb_contig.shape[:2]
        side = max(h, w)
        padded = np.zeros((side, side, 3), dtype=np.uint8)
        y_off = (side - h) // 2
        x_off = (side - w) // 2
        padded[y_off : y_off + h, x_off : x_off + w] = rgb_contig
        source = padded
    else:
        source = rgb_contig

    tensor = torch.from_numpy(source).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    resized = F.interpolate(
        tensor.unsqueeze(0),
        size=(INPUT_SIZE, INPUT_SIZE),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (resized - mean) / std


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class ViTFeatureExtractor:
    """Pretrained Torchvision ViT-B/16 768-D appearance feature extractor."""

    def __init__(
        self,
        device: str = "auto",
        config: ViTFeatureConfig | None = None,
        *,
        model: Any | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.config = config if config is not None else ViTFeatureConfig()
        self.device = _resolve_device(device)
        self.weights_transform: Any = None

        if model is not None:
            if hasattr(model, "heads"):
                model.heads = torch.nn.Identity()
            self.model = model.eval().to(self.device)
            return

        from torchvision.models import ViT_B_16_Weights, vit_b_16

        if checkpoint_path is not None:
            ckpt_file = Path(checkpoint_path)
            if not ckpt_file.exists():
                raise FileNotFoundError(f"ViT checkpoint not found: {ckpt_file}")
            vit_model = vit_b_16(weights=None)
            vit_model.heads = torch.nn.Identity()
            payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            if isinstance(payload, Mapping):
                state_dict = payload.get("state_dict") or payload.get("model") or payload
            else:
                raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")
            cleaned = {
                str(k).removeprefix("module."): v
                for k, v in state_dict.items()
                if not str(k).removeprefix("module.").startswith("heads.")
            }
            vit_model.load_state_dict(cleaned, strict=True)
            self.weights_transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()
            self.model = vit_model.eval().to(self.device)
            return

        weights = ViT_B_16_Weights.IMAGENET1K_V1
        vit_model = vit_b_16(weights=weights)
        vit_model.heads = torch.nn.Identity()
        self.weights_transform = weights.transforms()
        self.model = vit_model.eval().to(self.device)

    def extract_one(
        self,
        bgr_frame: np.ndarray,
        box: Box,
        mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Extract a single L2-normalized 768-D appearance vector or `None`."""
        return self.extract_batch(bgr_frame, [(box, mask)])[0]

    def extract_batch(
        self,
        bgr_frame: np.ndarray,
        items: Sequence[tuple[Box, np.ndarray | None]],
    ) -> list[np.ndarray | None]:
        """Extract aligned 768-D unit embeddings for `(box, mask)` items in `bgr_frame`."""
        if not items:
            return []

        results: list[np.ndarray | None] = [None] * len(items)
        valid_indices: list[int] = []
        tensors: list[torch.Tensor] = []

        for idx, (box, mask) in enumerate(items):
            crop_rgb = extract_masked_rgb_crop(
                bgr_frame,
                box,
                mask,
                min_w=self.config.min_crop_w,
                min_h=self.config.min_crop_h,
                min_mask_area=self.config.min_mask_area,
            )
            if crop_rgb is None:
                continue
            tensor = prepare_vit_tensor(
                crop_rgb,
                crop_mode=self.config.crop_mode,
                weights_transform=self.weights_transform,
            )
            valid_indices.append(idx)
            tensors.append(tensor)

        if not tensors:
            return results

        batch_size = self.config.batch_size
        with torch.inference_mode():
            for start in range(0, len(tensors), batch_size):
                chunk_tensors = tensors[start : start + batch_size]
                chunk_indices = valid_indices[start : start + batch_size]
                batch = torch.stack(chunk_tensors, dim=0).to(self.device)
                outputs = self.model(batch)
                if not isinstance(outputs, torch.Tensor):
                    raise TypeError(f"Expected Tensor output from ViT model, got {type(outputs)}")
                if outputs.ndim != 2 or outputs.shape[1] != EMBEDDING_DIM:
                    raise ValueError(
                        f"Expected ViT output shape (B, {EMBEDDING_DIM}), got {tuple(outputs.shape)}"
                    )
                vectors = outputs.detach().cpu().numpy()
                for orig_idx, vec in zip(chunk_indices, vectors):
                    results[orig_idx] = unit_vector_768(vec)

        return results


class AppearanceMemory:
    """Contamination-protected per-track appearance memory (anchor + EMA + gallery)."""

    def __init__(self, config: ViTFeatureConfig | None = None) -> None:
        self.config = config if config is not None else ViTFeatureConfig()
        self.anchor: np.ndarray | None = None
        self.ema: np.ndarray | None = None
        self.gallery: deque[np.ndarray] = deque(maxlen=self.config.gallery_size)
        self.baseline_area: float | None = None
        self.update_count: int = 0

    def reset(self) -> None:
        """Reset all stored embeddings and baseline area for a new video/track."""
        self.anchor = None
        self.ema = None
        self.gallery.clear()
        self.baseline_area = None
        self.update_count = 0

    def update(
        self,
        feature: np.ndarray | None,
        *,
        confidence: float,
        mask_area: int,
        max_overlap_iou: float,
        is_partial: bool = False,
        is_predicted_only: bool = False,
    ) -> bool:
        """Update memory iff observation is clean and unoccluded; returns True if updated."""
        feat = unit_vector_768(feature)
        if feat is None:
            return False
        if is_predicted_only or is_partial:
            return False
        if not math.isfinite(confidence) or confidence < self.config.min_update_confidence:
            return False
        if (
            not math.isfinite(max_overlap_iou)
            or max_overlap_iou >= self.config.overlap_freeze_thresh
        ):
            return False
        if mask_area <= 0:
            return False
        if (
            self.baseline_area is not None
            and self.baseline_area > 0.0
            and (float(mask_area) / self.baseline_area) < self.config.min_area_ratio
        ):
            return False

        if self.anchor is None:
            self.anchor = feat.copy()
            self.ema = feat.copy()
            self.baseline_area = float(mask_area)
            self.gallery.append(feat.copy())
            self.update_count += 1
            return True

        area_alpha = self.config.baseline_area_ema_alpha
        assert self.baseline_area is not None
        self.baseline_area = (1.0 - area_alpha) * self.baseline_area + area_alpha * float(mask_area)

        conf_weight = max(0.0, min(1.0, float(confidence)))
        if self.config.overlap_freeze_thresh > 0.0:
            overlap_weight = max(
                0.0,
                1.0 - max(0.0, float(max_overlap_iou)) / self.config.overlap_freeze_thresh,
            )
        else:
            overlap_weight = 1.0 if max_overlap_iou <= 0.0 else 0.0
        quality_weight = conf_weight * overlap_weight
        alpha_eff = self.config.ema_alpha * quality_weight

        if self.ema is None:
            self.ema = feat.copy()
        elif alpha_eff > 0.0:
            blended = (1.0 - alpha_eff) * self.ema.astype(np.float64) + alpha_eff * feat.astype(
                np.float64
            )
            updated_ema = unit_vector_768(blended)
            if updated_ema is not None:
                self.ema = updated_ema

        self.gallery.append(feat.copy())
        self.update_count += 1
        return True

    def similarity(self, query_feature: np.ndarray | None) -> float | None:
        """Return maximum cosine similarity across `anchor`, `ema`, and `gallery`."""
        query = unit_vector_768(query_feature)
        if query is None:
            return None

        candidates: list[np.ndarray] = []
        if self.anchor is not None:
            candidates.append(self.anchor)
        if self.ema is not None:
            candidates.append(self.ema)
        candidates.extend(self.gallery)

        best: float | None = None
        for ref in candidates:
            sim = cosine_similarity(query, ref)
            if sim is None:
                continue
            if best is None or sim > best:
                best = sim
        return best
