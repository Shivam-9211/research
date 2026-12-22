# Occlusion-Aware Multi-Person Tracking & Segmentation Research

Repository for video multi-person tracking and segmentation across two clearly separated branches/pipelines:

1. **New Research Architecture (`research/sam31-vit-kalman` — Active Branch):**
   - **SAM 3.1 Object Multiplex** (`text_prompt: "person"`) for detector-free person discovery, segmentation, and forward mask propagation (`src/sam31_backend.py`)
   - **Pretrained ViT-B/16** (`768`-D L2-normalized class-token embeddings) with contamination-protected anchor/EMA/gallery memory (`src/vit_features.py`)
   - **Independent Per-Person 8-State Kalman Filter** (`[cx, cy, w, h, vx, vy, vw, vh]`, Joseph covariance update, Mahalanobis gating, prediction-only during complete occlusion) (`src/kalman_filter.py`)
   - **Occlusion-Adaptive Hungarian Association & Ablation Engine (Modes A–E)** (`src/sam31_tracker.py`, `preflight-sam31`, `track-sam31`, `ablate-sam31`)
   - **Occlusion-Aware Evaluation & Schema** (`SAM31_CSV_COLUMNS`, `2.0-sam31` JSON, `--occlusion-manifest` and proxy occlusion recovery metrics in `src/evaluate.py` / `src/metrics_multi.py`)
2. **Legacy Baseline (`main` — Preserved Intact):**
   - Single-person baselines (`A`: YOLO box + ResNet-18, `B`: YOLO + SAM 2.1 + ResNet-18, `C`: native SAM 2.1 propagation)
   - Multi-person **YOLOv8n + SAM 2.1 Tiny + ResNet-18 (`512`-D) + Alpha-Beta Motion** (`track-multi`, `src.tune`, `src.finetune`)

The new SAM 3.1 + ViT-B/16 + Kalman research path is **strictly isolated** from the legacy detector/segmentation path: it **never** imports or falls back to YOLOv8 (`ultralytics`), SAM 2.1 (`sam2`), or ResNet-18 (`src.features`).

---

## Research Datasets

- **Primary occlusion-aware dataset (acquisition pending authorization):** **MOSEv2** (`FudanCVL/MOSEv2`). Setup is ready and disarmed pending explicit authorization; see [MOSEv2 setup](docs/MOSEV2_DOWNLOAD_SETUP.md).
- **Complementary benchmark (acquired & validated locally):** **MOTSChallenge** (`2,862` RGB JPEG frames, `2,862` 16-bit PNG masks, `228` class-2 pedestrian tracks, `4` `instances_txt/*.txt` files, `0` pixel/RLE mismatches):
  - `0005` (`837` frames, `640x480`, `103` tracks) — Train (short-clip smoke first)
  - `0002` (`600` frames, `1920x1080`, `37` tracks) — Train
  - `0009` (`525` frames, `1920x1080`, `26` tracks) — Validation
  - `0011` (`900` frames, `1920x1080`, `62` tracks) — Held-out test (never used for prompting or hyperparameter tuning)
  - See [MOTSChallenge dataset setup](docs/dataset_setup.md).

---

## Environments & Installation

### 1. New Research Architecture (`research/sam31-vit-kalman` — Isolated GPU Environment)

Official Meta SAM 3.1 requires **Python `>= 3.12`**, **PyTorch `>= 2.7` with CUDA `>= 12.6`**, an NVIDIA GPU runtime, `facebookresearch/sam3`, and approved Hugging Face access to `facebook/sam3.1` (`models/sam3.1_multiplex.pt`).

- **Setup guide:** [SAM 3.1 Setup Guide](docs/sam31_setup.md)
- **Google Colab GPU notebook:** [notebooks/sam31_colab_setup.ipynb](notebooks/sam31_colab_setup.ipynb)
- **Isolated dependencies:** [requirements-sam31.txt](requirements-sam31.txt)
- **Config:** [configs/sam31_vit_kalman.yaml](configs/sam31_vit_kalman.yaml)

```bash
# On a CUDA >= 12.6 GPU host (Linux / WSL2 / Colab) with Python >= 3.12:
python -m pip install "torch>=2.7.0" "torchvision>=0.22.0" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-sam31.txt
python -m pip install --no-build-isolation "sam3 @ git+https://github.com/facebookresearch/sam3.git"

# Verify readiness (fails fast with exit code 2 if any prerequisite is missing; zero fallback):
python -m src.main preflight-sam31 --config configs/sam31_vit_kalman.yaml --checksum
```

**Verified local host status (22 December 2026):** Local laptop (`Windows-10-10.0.26300-SP0`, `12` logical CPUs, `15.68 GiB` RAM, `NVIDIA GeForce RTX 3050 4GB Laptop GPU` with `4096 MiB` VRAM, driver `566.07`) runs CPU-only PyTorch (`2.5.1+cpu` in `.venv` Python `3.10.11`; `2.15.0+cpu` in system Python `3.13.7`), lacks `sam3` and `models/sam3.1_multiplex.pt`, and has only `4096 MiB` VRAM. `preflight-sam31` cleanly returns exit code `2` (`ready_for_gpu_inference: false`). Real SAM 3.1 GPU execution must be run on a supported CUDA GPU host or Google Colab (`notebooks/sam31_colab_setup.ipynb`).

### 2. Legacy Baseline (`main` — Preserved CPU/GPU Environment)

```powershell
# Windows PowerShell (verified on Python 3.10.11 with torch==2.5.1+cpu, torchvision==0.20.1+cpu)
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install setuptools wheel
.venv/Scripts/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
$env:SAM2_BUILD_CUDA = "0"
.venv/Scripts/python -m pip install --no-build-isolation -r requirements-models.txt
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

For WSL2 / Colab legacy baseline setup, see the historical commands in `requirements-models.txt` and `configs/default.yaml`.

---

## Running Experiments

### New Research Pipeline (`preflight-sam31`, `track-sam31`, `ablate-sam31`)

```bash
# 1. GPU readiness preflight
python -m src.main preflight-sam31 --config configs/sam31_vit_kalman.yaml --checksum

# 2. Live SAM 3.1 + ViT-B/16 + Kalman tracking (Mode E) + save observation cache
python -m src.main track-sam31 data/raw/MOTSChallenge/train/images/0005 \
    --config configs/sam31_vit_kalman.yaml --device cuda --ablation E \
    --start-frame 0 --max-frames 30 --input-fps 14 --save-masks \
    --save-sam-cache results/cache/0005_30f.npz --output results/smoke_sam31_0005

# 3. Replay / iterate on CPU or GPU from saved SAM 3.1 observation cache (no CUDA/sam3 required)
python -m src.main track-sam31 data/raw/MOTSChallenge/train/images/0005 \
    --config configs/sam31_vit_kalman.yaml --device cpu --ablation E \
    --start-frame 0 --max-frames 30 --input-fps 14 --save-masks \
    --from-sam-cache results/cache/0005_30f.npz --output results/replay_sam31_0005

# 4. Run Ablations A-E across identical SAM 3.1 observations + evaluate MOTS & occlusion metrics
python -m src.main ablate-sam31 data/raw/MOTSChallenge/train/images/0009 \
    --config configs/sam31_vit_kalman.yaml --device cuda --modes A B C D E \
    --input-fps 30 --save-masks --save-sam-cache results/cache/0009_full.npz \
    --ground-truth data/raw/MOTSChallenge/train/instances_txt/0009.txt \
    --seq 0009 --source png --iou-threshold 0.5 --output results/ablate_sam31_0009

# 5. Standalone evaluation (supports optional --occlusion-manifest CSV)
python -m src.evaluate results/smoke_sam31_0005 \
    data/raw/MOTSChallenge/train/instances_txt/0005.txt \
    --multi --seq 0005 --start-frame 0 --max-frames 30 --iou-threshold 0.5
```

### Legacy Baseline Pipeline (`track-multi`, `track`, `src.tune`, `src.finetune`)

```powershell
# Continuous multi-person tracking (YOLOv8n + SAM 2.1 Tiny + ResNet-18)
.\.venv\Scripts\python.exe -m src.main track-multi data\raw\MOTSChallenge\train\images\0005 --config configs\default.yaml --start-frame 0 --max-frames 30 --input-fps 14 --output results\smoke_m2 --save-masks --preview
.\.venv\Scripts\python.exe -m src.evaluate results\smoke_m2 data\raw\MOTSChallenge\train\instances_txt\0005.txt --multi --seq 0005 --start-frame 0 --max-frames 30 --iou-threshold 0.5

# Association tuning & CPU-feasible SAM 2.1 Tiny fine-tuning
.\.venv\Scripts\python.exe -m src.tune --config configs\default.yaml --mots-root data\raw\MOTSChallenge --train-clips "0005:0:30,0005:100:30,0002:0:20" --val-seq 0009 --val-start-frame 0 --val-max-frames 30 --top-k 3 --device cpu --output results\tuning
.\.venv\Scripts\python.exe -m src.finetune --config configs\default.yaml --tuned-config results\tuning\best_config.yaml --mots-root data\raw\MOTSChallenge --epochs 2 --window-len 4 --max-instances 2 --train-windows-0005 6 --train-windows-0002 2 --val-windows-0009 3 --eval-start-frame 0 --eval-max-frames 30 --device cpu

# Single-person baselines (A, B, C)
.\.venv\Scripts\python.exe -m src.main inspect data\raw\clip.mp4 --verify
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline B --point 320,180,1 --output results\b --save-masks
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline A --init-mask results\b\first_mask.png --output results\a
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline C --init-mask results\b\first_mask.png --output results\c --save-masks
```

---

## Automated Tests

All CPU-runnable legacy, MOSEv2 download/extraction, and SAM 3.1 + ViT-B/16 + Kalman unit/integration tests run via:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src tests
```

- **Legacy baseline suite (`tests/test_core.py`, `test_smoke.py`, `test_multi_tracker.py`, `test_multi_smoke.py`, `test_mots_and_metrics.py`, `test_finetune_smoke.py`, `test_acceptance_multi.py`, `test_review_regressions.py`):** `61 passed`
- **New SAM 3.1 + ViT-B/16 + Kalman suite (`tests/test_kalman_filter.py`, `test_vit_features.py`, `test_sam31_backend.py`, `test_sam31_tracker.py`, `test_sam31_integration.py`, `test_sam31_challenger_regressions.py`):** `52 passed, 1 skipped` (`test_real_sam31_gpu_smoke_opt_in` skips cleanly when `preflight_sam31().ready_for_gpu_inference` is `False`)
- **MOSEv2 download/extraction worker suite (`tests/test_mosev2_download.py`):** `9 passed, 1 skipped`
- **Full repository suite (`.\.venv\Scripts\python.exe -m pytest -q`):** `122 passed, 2 skipped` (`61` legacy + `52` SAM 3.1 + `9` MOSEv2; skips: `test_real_sam31_gpu_smoke_opt_in` and 1 MOSEv2 scheduler/platform test) *(see [STATUS.md](STATUS.md))*

---

## Documentation Index

- [STATUS.md](STATUS.md) — Current verified status across both Legacy Baseline (`main`) and New Research Architecture (`research/sam31-vit-kalman`)
- [PROGRESS.md](PROGRESS.md) — Detailed milestone progress and module inventory
- [COMPLETED.md](COMPLETED.md) — Completed and directly verified checklists
- [REMAINING.md](REMAINING.md) — Pending GPU benchmarks, ablations, MOSEv2 acquisition, and optional training stages
- [docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md) — Authoritative research specification
- [docs/sam31_setup.md](docs/sam31_setup.md) — Isolated GPU setup, VRAM limits, HF access, and preflight guide
- [docs/architecture.md](docs/architecture.md) — Module architecture and contracts (legacy + new research pipeline)
- [docs/methodology.md](docs/methodology.md) — Algorithms, Kalman math, ViT memory protection, Ablations A–E, and occlusion evaluation protocol
- [docs/limitations.md](docs/limitations.md) — Verified limitations, VRAM/hardware blockers, and open research gaps
- [docs/research_log.md](docs/research_log.md) — Chronological record of verified runs and engineering decisions
