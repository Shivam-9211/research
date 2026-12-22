# Research Log

Updated 22 December 2026 (`research/sam31-vit-kalman`).

Chronological record of verified implementation, hardware/preflight checks, test runs, and benchmark measurements across both:
1. **New Research Architecture (`research/sam31-vit-kalman`)**
2. **Legacy Baseline (`main` at `a5e3cdc`) — Preserved Historical Record**

---

## 22 December 2026 — Branch `research/sam31-vit-kalman`: SAM 3.1 + ViT-B/16 + Kalman Implementation (MS-1 through MS-5)

### Directly Observed Local Hardware, Python Environments & SAM 3.1 Preflight
- **Hardware (`nvidia-smi` + Python inspection):** `Windows-10-10.0.26300-SP0`, `12` logical CPUs (`15.68 GiB` RAM), **`NVIDIA GeForce RTX 3050 4GB Laptop GPU`** (`4096 MiB` VRAM, NVIDIA Driver `566.07`).
- **Local Python environments:**
  - `.venv`: Python `3.10.11`, `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`, `cuda_available=False`, `ultralytics==8.3.95`, `scipy==1.15.3`, `pandas==2.2.3`, `opencv-python==4.11.0.86`, `pytest==8.3.5`.
  - System `py -3.13`: Python `3.13.7`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `cuda_available=False`.
- **Preflight command (`.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml`):**
  - Exited with code **`2`** (`ready_for_gpu_inference: false`).
  - Verified missing prerequisites: Python `>= 3.12` (found `3.10.11`), PyTorch `>= 2.7` (found `2.5.1+cpu`), CUDA GPU runtime (`torch.cuda.is_available() == False`), CUDA build `>= 12.6` (found `none`), `sam3` package not installed, `models/sam3.1_multiplex.pt` absent, and `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` not configured.
  - Because `4096 MiB` VRAM + CPU-only wheels cannot run live SAM 3.1 Object Multiplex inference locally, real GPU smoke/ablation runs are queued for Google Colab (`notebooks/sam31_colab_setup.ipynb`) or a >= 16 GiB CUDA GPU host (`docs/sam31_setup.md`), with **zero fabricated GPU metrics**.

### Engineering Milestones Implemented & CPU-Verified (MS-1..MS-5)
- **MS-1 (`src/kalman_filter.py`, `src/vit_features.py`):** Implemented per-person 8-state Kalman filter (Joseph covariance update, `np.linalg.solve` Mahalanobis gating, `predict_only`, `reset_state`) and ViT-B/16 (`768`-D L2-normalized masked crops, contamination-protected `AppearanceMemory`). Verified `10/10` Kalman tests + `11/11` ViT tests.
- **MS-2 (`src/sam31_backend.py`, `configs/sam31_vit_kalman.yaml`, `requirements-sam31.txt`):** Implemented official `build_sam3_predictor(version="sam3.1")` wrapper (`"person"` prompt, forward-only propagation, clip-sliced `Sam31FrameSource`, `Sam31ObservationCache`, `preflight_sam31`, strict `Sam31UnavailableError`). Verified `8/8` backend tests.
- **MS-3 (`src/sam31_tracker.py`):** Implemented `Sam31Tracker` with decoupled `sam_to_research_id` / `research_to_sam_id` maps, Ablations A–E, partial-occlusion appearance freeze + Kalman `R` inflation, complete-occlusion `predict_only` (`is_prediction_only=True`, `mask=None`), Stage-2 `LOST`/`ExitedTrackGallery` recovery, and border exit handling. Verified `13/13` tracker tests (`tests/test_sam31_tracker.py`).
- **MS-4 (`src/tracking_output.py`, `src/metrics_multi.py`, `src/evaluate.py`, `src/main.py`):** Implemented 22-column `SAM31_CSV_COLUMNS`, `schema_version="2.0-sam31"`, prediction-only mask/metric exclusion, proxy & `--occlusion-manifest` occlusion metrics, `preflight-sam31`, `track-sam31`, and `ablate-sam31`. Verified `6 passed, 1 skipped` integration tests (`test_real_sam31_gpu_smoke_opt_in` skipped locally; AST + subprocess runtime isolation confirmed zero legacy imports across all new modules).
- **Gate 2 Empirical Challenger Fixes (`src/sam31_tracker.py`, `src/sam31_backend.py`, `src/kalman_filter.py`, `src/vit_features.py`):** Landed 4 regression fixes: (1) prevented duplicate `NEW` track spawn / `sam_obj_id` theft when Stage-1 misses an active track (verified in both Mode E/D and Mode B, plus `test_step5_active_sam_id_ownership_prevents_duplicate_spawn`), (2) calibrated Mode E 4-DOF partial-occlusion motion scoring/gating (`exp(-d2 / (8.0 * gate_scale))` + adaptive `eff_min_score`) so feasible partial occlusions are preserved, (3) resolved stringified `Literal` annotations in `preflight_sam31` under `from __future__ import annotations`, and (4) made `KalmanConfig.from_dict` / `ViTFeatureConfig.from_dict` ignore `None` overrides. Verified `4/4` tests in `tests/test_sam31_challenger_regressions.py`.
- **MS-5 (`notebooks/sam31_colab_setup.ipynb`, `docs/sam31_setup.md`, repo docs):** Created valid `nbformat 4.5` Colab setup notebook (clean empty outputs), setup guide, and updated all status/architecture/methodology/limitations docs.
- **Observed Test Suite Totals (`.\.venv\Scripts\python.exe -m pytest -q`):**
  - Legacy regression suite: **`61 passed, 14 warnings`**.
  - SAM 3.1 + ViT-B/16 + Kalman suite (`test_kalman_filter.py`, `test_vit_features.py`, `test_sam31_backend.py`, `test_sam31_tracker.py`, `test_sam31_integration.py`, `test_sam31_challenger_regressions.py`): **`52 passed, 1 skipped, 15 warnings`**.
  - MOSEv2 download/extraction tests (`tests/test_mosev2_download.py`): **`9 passed, 1 skipped`**.
  - Full repository run (`pytest -q`): **`122 passed, 2 skipped, 15 warnings`** (plus `compileall -q src tests` exit `0`).

### MOSEv2 Dataset Setup (22 December 2026)
- Prepared disarmed download/extraction pipeline (`scripts/dataset/`, `docs/MOSEV2_DOWNLOAD_SETUP.md`) targeting pinned `FudanCVL/MOSEv2` revision `24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704` (`84.81 GB` total manifest); zero archive bytes downloaded pending explicit authorization.

---

## Legacy Baseline (`main`) — Preserved Historical Record

### Initial baseline
- The repository contained a README and a staged YOLOv8n checkpoint. The initial Git history contained no detector code.
- A and B share the detector, pretrained appearance encoder, rejection logic, and initialization geometry to isolate the effect of suppressing crop backgrounds. C receives the confirmed mask from the same point-prompted initialization.
- Short-term displacement is a continuity check. Long occlusions, similar clothing, pose changes, and detector misses remain open research gaps.

### CPU integration smoke test
Built a six-frame 512 × 512 MP4 at 5 FPS from the public-domain NASA portrait bundled as `skimage.data.astronaut()`. Frames 0, 1, and 5 used the portrait; frames 2–4 were blank. Refined prompts (`--point 220,116,1 --point 224,265,1 --point 118,230,1`) produced a 100,557-pixel mask and all three baselines tracked frames 0, 1, and 5 with `0/3` false positives on blank frames (`A`: `0.9763`/`0.9720`, `B`: `0.9627`/`0.9500`).

### 20 December 2026 — Runtime, hardware & MOTSChallenge validation
- **Verified local environment & hardware**: Windows CPU-only (`Python 3.10.11`, `torch==2.5.1+cpu`, `torch.cuda.is_available() == False`, `torchvision==0.20.1+cpu`, `ultralytics==8.3.95`, `scipy==1.15.3`, `pandas==2.2.3`, `opencv-python==4.11.0`, 12 CPU threads / logical cores, 15.68 GiB total RAM).
- **MOTSChallenge dataset validation**: `data/raw/downloads/MOTSChallenge.zip` (`426,935,053` bytes, SHA-256 `3a727165b17c093e35802a5855ccfbae8838c8db6fe8821e91e8fe45598676b2`) passed `zipfile.ZipFile.testzip() == None` and extracted into `data/raw/MOTSChallenge/` (`479,106,407` bytes, `5,732` files, `2,862` JPEGs, `2,862` 16-bit PNGs, `228` class-2 pedestrian tracks, `4` `instances_txt/*.txt` files, `0` ID or RLE pixel-area mismatches). Split: `0005` (first for short clips) and `0002` train, `0009` validation, `0011` held-out test. See [dataset setup](dataset_setup.md).

### 20 December 2026 — Legacy Milestones M1, M2, M3 completed
- Implemented `src/multi_association.py`, `src/multi_tracker.py`, `src/mots_dataset.py`, `src/metrics_multi.py`, `src/multi_sam.py`, `src/tracking_output.py`, and `track-multi` / `evaluate --multi` CLI.
- Real-checkpoint CPU smoke run on MOTSChallenge `0005` (`frames 0..9`, `640x480`, `results/smoke_m2`): `Mean Mask IoU = 0.8461`, `Mean Box IoU = 0.9008`, `Prec = 1.0000`, `Rec = 0.5125`, `F1 = 0.6777`, `IDF1 = 0.6777`, `HOTA = 0.6110`, `IDSW = 0`, `0.0812` FPS (`12.3223 s/frame`).

### 21 December 2026 — Legacy Milestone M4 & M5 + Review Audit & `1280px` Recall Fix
- **Tuning (`src.tune`, `results/tuning/tuning_results.json`):** `pretrained_default` (`HOTA=0.7358`, `IDF1=0.8636`, `IDSW=4` on `0009` `[0:30]`) beat `candidate_1`/`candidate_2`/`candidate_3` (`HOTA=0.6995`, `IDF1=0.8109`, `IDSW=5`); `best_config.yaml` preserved `configs/default.yaml`.
- **Fine-tuning (`src.finetune`, `results/finetune/finetune_history.json`):** Froze `image_encoder`, trained `11,736,165` / `38,962,498` parameters over 8 train windows (`0005`/`0002`) and 3 val windows (`0009`), reducing `0009` `val_loss` `0.0682 -> 0.0659 -> 0.0629` (`807.0s`).
- **3-way comparison (`640px` YOLO, `0..29`):**
  - `0009` val: `pretrained_default` `HOTA=0.7358, IDF1=0.8636, IDSW=4` (`0.0414` FPS) vs `finetuned_tuned` `HOTA=0.7447, IDF1=0.8721, IDSW=2` (`0.0405` FPS).
  - `0011` held-out: `pretrained_default` `HOTA=0.7018, IDF1=0.7817, Rec=0.6474, IDSW=0` (`0.0394` FPS) vs `finetuned_tuned` `HOTA=0.7024, IDF1=0.7817, Rec=0.6474, IDSW=0` (`0.0377` FPS).
- **Review audit & `yolo_image_size: 1280` fix (`models/sam2.1_hiera_tiny_mots_finetuned.pt`, post-fix code, `0..29`):**
  - `0009` val (`1280px`): **`HOTA=0.8324`** (`DetA=0.7874`, `AssA=0.8912`), **`IDF1=0.9507`**, `MaskIoU=0.8677`, `Prec=0.9417`, `Rec=0.9700`, `F1=0.9557`, `IDSW=1`, `Delay=4.0`, `FPS=0.0445` (`22.48 s/frame`).
  - `0011` held-out (`1280px`): **`Rec=0.8262`** (`+17.9 pp`, FN `140 -> 69`), `Prec=0.9647`, `F1=0.8901`, `IDF1=0.8820`, `HOTA=0.7600`, `MaskIoU=0.8750`, `IDSW=3`, `Delay=4.0` (`2` undetected), `FPS=0.0291` (`34.40 s/frame`).
