"""CPU-only, network-free unit tests for src/vit_features.py."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.vit_features import (
    EMBEDDING_DIM,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    AppearanceMemory,
    ViTFeatureConfig,
    ViTFeatureExtractor,
    cosine_similarity,
    extract_masked_rgb_crop,
    prepare_vit_tensor,
    unit_vector_768,
)


class _DummyViT(nn.Module):
    """Lightweight deterministic module mimicking torchvision vit_b_16 `.heads`."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = nn.Linear(EMBEDDING_DIM, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # Deterministic 768-D descriptor derived from channel spatial statistics
        feats = torch.zeros((b, EMBEDDING_DIM), dtype=torch.float32, device=x.device)
        feats[:, 0] = x[:, 0].mean(dim=(1, 2)) + 1.0
        feats[:, 1] = x[:, 1].mean(dim=(1, 2)) + 0.5
        feats[:, 2] = x[:, 2].mean(dim=(1, 2)) + 0.25
        feats[:, 3] = x[:, 0, :112, :].std(dim=(1, 2)) + 0.1
        return self.heads(feats)


def _basis_vec(index: int, scale: float = 1.0) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[index] = scale
    return vec


def test_vit_module_has_no_legacy_imports() -> None:
    source = Path("src/vit_features.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {"src.features", "src.detector", "sam2", "ultralytics"}
    for mod in imported:
        assert not any(mod == f or mod.startswith(f + ".") for f in forbidden), f"Forbidden import: {mod}"
    assert "resnet18" not in source


def test_constants_and_config_validation() -> None:
    assert EMBEDDING_DIM == 768
    assert INPUT_SIZE == 224
    assert len(IMAGENET_MEAN) == 3
    assert len(IMAGENET_STD) == 3

    cfg = ViTFeatureConfig.from_dict(None)
    assert cfg.crop_mode == "direct_resize"
    assert cfg.batch_size == 16

    custom = ViTFeatureConfig.from_dict(
        {
            "crop_mode": "aspect_pad",
            "gallery_size": 4,
            "ema_alpha": None,
            "min_crop_w": None,
        }
    )
    assert custom.crop_mode == "aspect_pad"
    assert custom.gallery_size == 4
    assert custom.ema_alpha == pytest.approx(cfg.ema_alpha)
    assert custom.min_crop_w == cfg.min_crop_w

    with pytest.raises(ValueError):
        ViTFeatureConfig(crop_mode="invalid_mode")
    with pytest.raises(ValueError):
        ViTFeatureConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        ViTFeatureConfig(overlap_freeze_thresh=1.5)


def test_unit_vector_768_and_cosine_similarity() -> None:
    raw = np.arange(1, EMBEDDING_DIM + 1, dtype=np.float64)
    unit = unit_vector_768(raw)
    assert unit is not None
    assert unit.shape == (EMBEDDING_DIM,)
    assert unit.dtype == np.float32
    assert np.linalg.norm(unit) == pytest.approx(1.0, abs=1e-5)

    # Rejects 512-D legacy vectors, 2D arrays, zeros, NaNs
    assert unit_vector_768(np.ones(512, dtype=np.float32)) is None
    assert unit_vector_768(np.ones((1, EMBEDDING_DIM), dtype=np.float32)) is None
    assert unit_vector_768(np.zeros(EMBEDDING_DIM, dtype=np.float32)) is None
    bad = np.ones(EMBEDDING_DIM, dtype=np.float32)
    bad[10] = np.nan
    assert unit_vector_768(bad) is None
    assert unit_vector_768(None) is None

    v0 = _basis_vec(0, 3.0)
    v1 = _basis_vec(1, 2.0)
    assert cosine_similarity(v0, _basis_vec(0, 1.0)) == pytest.approx(1.0)
    assert cosine_similarity(v0, _basis_vec(0, -2.0)) == pytest.approx(-1.0)
    assert cosine_similarity(v0, v1) == pytest.approx(0.0)
    assert cosine_similarity(v0, np.zeros(EMBEDDING_DIM)) is None
    assert cosine_similarity(v0, np.ones(512)) is None
    assert cosine_similarity(None, v0) is None


def test_extract_masked_rgb_crop_validation_and_bg_zeroing() -> None:
    bgr = np.zeros((60, 80, 3), dtype=np.uint8)
    # BGR = (10, 20, 200) -> RGB = (200, 20, 10)
    bgr[:, :] = (10, 20, 200)

    mask = np.zeros((60, 80), dtype=bool)
    mask[10:40, 20:50] = True
    mask[10:20, 20:30] = False  # background patch inside box

    crop = extract_masked_rgb_crop(bgr, (-10, 10, 50, 40), mask, min_w=8, min_h=8, min_mask_area=16)
    assert crop is not None
    assert crop.dtype == np.uint8
    assert crop.shape == (30, 50, 3)  # clipped x1=-10 -> 0

    # Background pixels zeroed (including x in [0,20) and top-left patch inside mask box)
    assert not crop[:, :20].any()
    assert not crop[:10, 20:30].any()
    # Foreground pixels converted BGR -> RGB
    np.testing.assert_array_equal(crop[15, 35], np.array([200, 20, 10], dtype=np.uint8))

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError):
        extract_masked_rgb_crop(bgr, (0, 0, 20, 20), np.zeros((50, 80), dtype=bool))

    # Tiny box / tiny mask area rejected
    assert extract_masked_rgb_crop(bgr, (0, 0, 4, 20), None, min_w=8, min_h=8) is None
    tiny_mask = np.zeros((60, 80), dtype=bool)
    tiny_mask[10:12, 20:24] = True  # area 8 < 16
    assert extract_masked_rgb_crop(bgr, (20, 10, 40, 40), tiny_mask, min_mask_area=16) is None


@pytest.mark.parametrize("crop_mode", ["direct_resize", "aspect_pad", "weights_transform"])
def test_prepare_vit_tensor_modes(crop_mode: str) -> None:
    rgb = np.full((60, 20, 3), 180, dtype=np.uint8)
    tensor = prepare_vit_tensor(rgb, crop_mode=crop_mode)
    assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == torch.float32
    assert torch.all(torch.isfinite(tensor))

    if crop_mode == "aspect_pad":
        # Left/right padded regions (value 0 -> -mean/std) differ from central foreground
        expected_zero_r = (0.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        assert float(tensor[0, 112, 5]) == pytest.approx(expected_zero_r, abs=1e-4)
        assert float(tensor[0, 112, 112]) > expected_zero_r + 1.0


def test_vit_extractor_with_injected_model_and_batching() -> None:
    cfg = ViTFeatureConfig(crop_mode="aspect_pad", batch_size=2, min_crop_w=8, min_crop_h=8, min_mask_area=16)
    dummy = _DummyViT()
    extractor = ViTFeatureExtractor(device="cpu", config=cfg, model=dummy)
    assert isinstance(extractor.model.heads, nn.Identity)
    assert not extractor.model.training

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[10:70, 10:50] = (30, 80, 210)
    frame[20:90, 80:130] = (200, 40, 50)

    mask1 = np.zeros((120, 160), dtype=bool)
    mask1[10:70, 10:50] = True
    mask2 = np.zeros((120, 160), dtype=bool)
    mask2[20:90, 80:130] = True
    tiny_mask = np.zeros((120, 160), dtype=bool)
    tiny_mask[5:7, 5:7] = True

    items = [
        ((10, 10, 50, 70), mask1),
        ((0, 0, 4, 4), None),          # too small -> None
        ((80, 20, 130, 90), mask2),
        ((5, 5, 25, 25), tiny_mask),   # mask area too small -> None
    ]
    feats = extractor.extract_batch(frame, items)
    assert len(feats) == 4
    assert feats[1] is None
    assert feats[3] is None
    for idx in (0, 2):
        vec = feats[idx]
        assert vec is not None
        assert vec.shape == (EMBEDDING_DIM,)
        assert vec.dtype == np.float32
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    single = extractor.extract_one(frame, (10, 10, 50, 70), mask1)
    assert single is not None
    np.testing.assert_allclose(single, feats[0], atol=1e-5)


def test_vit_extractor_handles_nonfinite_model_output() -> None:
    class _BrokenViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((x.shape[0], EMBEDDING_DIM), dtype=torch.float32)
            out[0, 0] = float("nan")
            return out

    extractor = ViTFeatureExtractor(device="cpu", model=_BrokenViT())
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert extractor.extract_one(frame, (8, 8, 48, 48)) is None


def test_vit_extractor_offline_checkpoint_loading(tmp_path: Path) -> None:
    from torchvision.models import vit_b_16

    model = vit_b_16(weights=None)
    ckpt_path = tmp_path / "vit_b16_offline.pt"
    torch.save({"state_dict": model.state_dict()}, ckpt_path)

    extractor = ViTFeatureExtractor(device="cpu", checkpoint_path=ckpt_path)
    frame = np.full((64, 64, 3), 100, dtype=np.uint8)
    vec = extractor.extract_one(frame, (8, 8, 56, 56))
    assert vec is not None
    assert vec.shape == (EMBEDDING_DIM,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)


def test_appearance_memory_contamination_protection_and_gallery() -> None:
    cfg = ViTFeatureConfig(
        ema_alpha=0.25,
        gallery_size=3,
        overlap_freeze_thresh=0.20,
        min_update_confidence=0.50,
        min_area_ratio=0.55,
        baseline_area_ema_alpha=0.10,
    )
    mem = AppearanceMemory(cfg)

    f_init = _basis_vec(0)
    assert mem.update(f_init, confidence=0.9, mask_area=1000, max_overlap_iou=0.0) is True
    assert mem.baseline_area == pytest.approx(1000.0)
    assert mem.anchor is not None
    assert mem.ema is not None
    assert len(mem.gallery) == 1

    # Frozen cases: predicted_only, partial, low confidence, high overlap, sudden shrinkage, invalid vec
    f_bad = _basis_vec(1)
    assert mem.update(f_bad, confidence=0.9, mask_area=1000, max_overlap_iou=0.0, is_predicted_only=True) is False
    assert mem.update(f_bad, confidence=0.9, mask_area=1000, max_overlap_iou=0.0, is_partial=True) is False
    assert mem.update(f_bad, confidence=0.40, mask_area=1000, max_overlap_iou=0.0) is False
    assert mem.update(f_bad, confidence=0.9, mask_area=1000, max_overlap_iou=0.20) is False
    assert mem.update(f_bad, confidence=0.9, mask_area=400, max_overlap_iou=0.0) is False
    assert mem.update(np.ones(512, dtype=np.float32), confidence=0.9, mask_area=1000, max_overlap_iou=0.0) is False

    # Nothing contaminated
    assert len(mem.gallery) == 1
    assert cosine_similarity(mem.ema, f_init) == pytest.approx(1.0)
    assert cosine_similarity(mem.anchor, f_init) == pytest.approx(1.0)

    # Gradual scale increase updates baseline_area slowly
    f2 = _basis_vec(2)
    assert mem.update(f2, confidence=0.9, mask_area=1200, max_overlap_iou=0.0) is True
    assert mem.baseline_area == pytest.approx(1020.0)

    # Gallery respects maxlen=3 and similarity checks anchor, ema, and gallery
    f3 = _basis_vec(3)
    f4 = _basis_vec(4)
    assert mem.update(f3, confidence=0.9, mask_area=1020, max_overlap_iou=0.0) is True
    assert mem.update(f4, confidence=0.9, mask_area=1020, max_overlap_iou=0.0) is True
    assert len(mem.gallery) == 3  # f_init evicted from gallery, still preserved in anchor!

    assert mem.similarity(f_init) == pytest.approx(1.0)
    assert mem.similarity(f2) == pytest.approx(1.0)
    assert mem.similarity(f4) == pytest.approx(1.0)
    assert mem.similarity(_basis_vec(5)) < 0.1

    mem.reset()
    assert mem.anchor is None
    assert mem.ema is None
    assert mem.baseline_area is None
    assert len(mem.gallery) == 0
    assert mem.similarity(f_init) is None
