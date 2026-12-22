# Project Status

Updated 22 December 2026 (`research/sam31-vit-kalman`).

This repository maintains **two clearly separated tracks**:
1. **New Research Architecture (`research/sam31-vit-kalman`)**: SAM 3.1 (`"person"` + Object Multiplex) + ViT-B/16 (`768`-D) + per-person 8-state Kalman filter + occlusion-adaptive Hungarian association + Ablations A–E + occlusion-specific evaluation.
2. **Legacy Baseline (`main` at `a5e3cdc`)**: Preserved intact (`YOLOv8n + SAM 2.1 Tiny + ResNet-18` single-person `A`/`B`/`C` and multi-person `track-multi`, `src.tune`, `src.finetune`, historical MOTSChallenge benchmarks).

---

## 1. New Research Architecture (`research/sam31-vit-kalman`) — Verified Status

- **Code & CPU-Verified Test Implementation — Complete (Milestones MS-1 through MS-5):**
  - **MS-1 (`src/kalman_filter.py`, `src/vit_features.py`):** 8-state Kalman filter (`PersonKalmanFilter`, `KalmanConfig`, `KalmanPrediction`, Joseph-form covariance update, `np.linalg.solve` innovation, Mahalanobis gating, `predict_only`, `reset_state`) and ViT-B/16 appearance module (`ViTFeatureExtractor`, `AppearanceMemory` anchor/EMA/gallery with overlap/confidence/area-drop contamination protection, `extract_masked_rgb_crop`, `prepare_vit_tensor`). Verified `10/10` Kalman tests + `11/11` ViT tests.
  - **MS-2 (`src/sam31_backend.py`, `configs/sam31_vit_kalman.yaml`, `requirements-sam31.txt`):** Official SAM 3.1 Object Multiplex wrapper (`Sam31VideoBackend`, `build_sam3_predictor(version="sam3.1")`, forward-only `propagate_in_video`, clip-relative 0-based `Sam31FrameSource`, `Sam31ObservationCache`, `decode_sam31_outputs`, `preflight_sam31`, strict `Sam31UnavailableError` with zero fallback). Verified `8/8` backend tests.
  - **MS-3 (`src/sam31_tracker.py`):** `Sam31Tracker`, `Sam31TrackerConfig`, `Sam31TrackObservation`, bidirectional `sam_to_research_id` / `research_to_sam_id` maps, Ablations A–E, Stage-1 adaptive Hungarian fusion, Stage-2 `LOST`/`ExitedTrackGallery` recovery, border exit, and `OCCLUDED` `is_prediction_only=True` (`mask=None`) isolation. Verified `13/13` tracker tests (`tests/test_sam31_tracker.py`).
  - **MS-4 (`src/tracking_output.py`, `src/metrics_multi.py`, `src/evaluate.py`, `src/main.py`):** `SAM31_CSV_COLUMNS` (22 columns), `tracking.json` `schema_version="2.0-sam31"`, prediction-only visualization isolation (`masks/{t:06d}.png` never painted for occluded predictions), `evaluate_multi` skipping `is_prediction_only=True` from visible detection counts, proxy & `--occlusion-manifest` occlusion recovery metrics, `preflight-sam31`, `track-sam31`, and `ablate-sam31` CLI commands. Verified `6 passed, 1 skipped` integration tests (`tests/test_sam31_integration.py`, incl. AST + clean-subprocess import isolation).
  - **Gate 2 Empirical Challenger Fixes (`src/sam31_tracker.py`, `src/sam31_backend.py`, `src/kalman_filter.py`, `src/vit_features.py`):** Fixed active `sam_obj_id` duplicate-spawn/ID-theft when Stage-1 misses an active track, calibrated Mode E 4-DOF partial-occlusion motion scoring/gating (`exp(-d2 / (8.0 * gate_scale))` and adaptive `eff_min_score`), resolved stringified `Literal` annotations in `preflight_sam31` (`from __future__ import annotations`), and made `KalmanConfig.from_dict` / `ViTFeatureConfig.from_dict` ignore `None` overrides. Verified `4/4` regression tests (`tests/test_sam31_challenger_regressions.py`) + `1` targeted unit assertion (`test_step5_active_sam_id_ownership_prevents_duplicate_spawn`). Total SAM 3.1 suite: **`52 passed, 1 skipped`**; full repo suite: **`122 passed, 2 skipped`**.
  - **MS-5 (`notebooks/sam31_colab_setup.ipynb`, `docs/sam31_setup.md`, repo docs):** Valid `nbformat 4.5` Colab GPU setup notebook (empty unexecuted outputs), isolated GPU setup guide, and full documentation separation between legacy baseline and new research pipeline.

- **Local Hardware & SAM 3.1 Preflight Check (Directly Observed 22 December 2026):**
  - **Hardware:** `Windows-10-10.0.26300-SP0`, `12` logical CPUs, `15.68 GiB` RAM, **`NVIDIA GeForce RTX 3050 4GB Laptop GPU`** (`4096 MiB` VRAM, NVIDIA Driver `566.07`).
  - **Python Environments:**
    - Legacy `.venv`: Python `3.10.11`, `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`, `cuda_available=False`, `ultralytics==8.3.95`, `scipy==1.15.3`, `pandas==2.2.3`, `opencv-python==4.11.0.86`, `pytest==8.3.5`.
    - System `py -3.13`: Python `3.13.7`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `cuda_available=False`.
  - **Preflight Command (`.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml`):** Exited with code **`2`** (`ready_for_gpu_inference: false`). Missing prerequisites:
    1. Python `>= 3.12` (found `3.10.11` in `.venv`)
    2. PyTorch `>= 2.7` (found `2.5.1+cpu`)
    3. CUDA GPU runtime (`torch.cuda.is_available()` is `False`)
    4. PyTorch CUDA build `>= 12.6` (found `none`)
    5. `sam3` (`facebookresearch/sam3`) not installed
    6. Checkpoint missing at `models/sam3.1_multiplex.pt`
    7. `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` not configured for gated `facebook/sam3.1` download
  - **VRAM Note:** Even with CUDA wheels installed, the local RTX 3050 has only `4096 MiB` VRAM, which is expected to be insufficient for SAM 3.1 Object Multiplex without OOM. Real GPU runs must execute on a supported >=16 GiB GPU host or Google Colab (`notebooks/sam31_colab_setup.ipynb`).

- **Scientific / Real-GPU Evaluation Status — Pending (Unverified on Real GPU):**
  - Real SAM 3.1 GPU smoke test (`pytest -m gpu_smoke`) — **Pending** (skipped locally)
  - MOTSChallenge `0005` 10–30 frame real SAM 3.1 GPU smoke run — **Pending**
  - MOTSChallenge `0009` (525 frames) & `0005`/`0002` real SAM 3.1 runs + Ablations A–E — **Pending**
  - Held-out MOTSChallenge `0011` (900 frames) real SAM 3.1 evaluation (after validation freeze) — **Pending**
  - MOSEv2 primary occlusion dataset acquisition & person-category adaptation — **Pending** (setup disarmed)
  - Optional later-stage ViT Re-ID / SAM 3.1 fine-tuning — **Pending**

---

## 2. Legacy Baseline (`main` — YOLOv8n + SAM 2.1 Tiny + ResNet-18) — Preserved Historical Record

- **Implementation Status:** **100% complete** across single-person baselines (`A`, `B`, `C`), `track-multi`, `src.tune`, `src.finetune`, and MOTSChallenge evaluation (`61 passed` in legacy regression suite).
- **Historical Verified MOTSChallenge Benchmarks (`21 December 2026`, Windows CPU-only, `0..29` 30-frame clips, `iou_threshold=0.5`, fine-tuned SAM 2.1 Tiny + `yolo_image_size: 1280`):**
  - `0009` validation (`[0:30]`, `1920x1080`, `7` tracks, `200` instances): `HOTA=0.8324` (`DetA=0.7874`, `AssA=0.8912`), `IDF1=0.9507`, `MaskIoU=0.8677`, `BoxIoU=0.9201`, `Prec=0.9417`, `Rec=0.9700`, `F1=0.9557`, `IDSW=1`, `Delay=4.0`, `FPS=0.0445` (`22.48 s/frame`).
  - `0011` held-out (`[0:30]`, `1920x1080`, `17` tracks, `397` instances): `HOTA=0.7600` (`DetA=0.7072`, `AssA=0.8247`), `IDF1=0.8820`, `MaskIoU=0.8750`, `BoxIoU=0.8609`, `Prec=0.9647`, `Rec=0.8262`, `F1=0.8901`, `IDSW=3`, `Delay=4.0` (`2` undetected), `FPS=0.0291` (`34.40 s/frame`).
  - `0005` smoke (`[0:10]`, `640x480`, `640px` pretrained): `HOTA=0.6110`, `IDF1=0.6777`, `MaskIoU=0.8461`, `Prec=1.0000`, `Rec=0.5125`, `IDSW=0`, `FPS=0.0812` (`12.3223 s/frame`).

---

## 3. Datasets & Git Hygiene

- **MOTSChallenge:** Acquired and validated locally under Git-ignored `data/raw/MOTSChallenge/` (`2,862` RGB JPEG frames, `2,862` 16-bit PNG masks, `228` class-2 pedestrian tracks, `4` `instances_txt/*.txt` files, `0` mismatches). Split: `0005`/`0002` train, `0009` validation, `0011` held-out test.
- **MOSEv2:** Selected as primary occlusion-aware dataset; [download setup](docs/MOSEV2_DOWNLOAD_SETUP.md) disarmed pending explicit authorization.
- **GitHub:** Legacy baseline PR in [draft PR #1](https://github.com/Shivam-9211/research/pull/1). Active research branch is `research/sam31-vit-kalman`.

See [PROGRESS.md](PROGRESS.md), [COMPLETED.md](COMPLETED.md), [REMAINING.md](REMAINING.md), and [docs/sam31_setup.md](docs/sam31_setup.md).
