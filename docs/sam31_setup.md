# SAM 3.1 + ViT-B/16 + Kalman Filter Setup Guide

Updated 22 December 2026 (`research/sam31-vit-kalman`).

This guide explains how to configure the **isolated GPU environment** required by the new SAM 3.1 + ViT-B/16 + Kalman Filter research pipeline (`src/sam31_backend.py`, `src/vit_features.py`, `src/kalman_filter.py`, `src/sam31_tracker.py`), how it differs from the preserved legacy CPU baseline environment, why local 4 GiB VRAM laptops cannot run live SAM 3.1 inference without prerequisites/headroom, and how to verify readiness with `preflight-sam31`.

---

## 1. Environment Comparison: Legacy CPU (`.venv`) vs. SAM 3.1 GPU (`.venv-sam31`)

Keep the legacy `.venv` (YOLOv8n + SAM 2.1 Tiny + ResNet-18) and the new SAM 3.1 GPU environment **completely separate** so legacy baseline reproducibility is preserved while meeting Meta SAM 3.1's newer Python/PyTorch/CUDA requirements.

| Property | Legacy Baseline (`.venv`) — Verified Local | System Python (`py -3.13`) — Verified Local | New SAM 3.1 GPU Path (`.venv-sam31`) — Required |
|---|---|---|---|
| **Purpose** | Legacy `A`/`B`/`C`, `track-multi`, `src.tune`, `src.finetune`, CPU unit/mock tests | Local system Python (CPU-only wheels) | Live `preflight-sam31`, `track-sam31`, `ablate-sam31`, `@pytest.mark.gpu_smoke` |
| **Python** | `3.10.11` | `3.13.7` | **`>= 3.12`** (e.g., `3.12.x`) |
| **PyTorch** | `2.5.1+cpu` | `2.15.0+cpu` | **`>= 2.7.0`** with CUDA `>= 12.6` (`cu126`+) |
| **Torchvision** | `0.20.1+cpu` | `0.29.2+cpu` | **`>= 0.22.0`** paired with selected PyTorch |
| **CUDA Runtime** | `cuda_available=False` | `cuda_available=False` | **`cuda_available=True`**, CUDA `>= 12.6` |
| **Segmentation / Detection** | `ultralytics==8.3.95` + `sam2` (SAM 2.1 Tiny) | Not installed | **`sam3`** (`facebookresearch/sam3`, `build_sam3_predictor(version="sam3.1")`) |
| **Appearance Encoder** | ResNet-18 (`512`-D) | N/A | Torchvision **ViT-B/16** (`ViT_B_16_Weights.IMAGENET1K_V1`, `768`-D) |
| **Checkpoint** | `models/sam2.1_hiera_tiny.pt` (+ fine-tuned `.pt`) | None | Gated **`models/sam3.1_multiplex.pt`** (`facebook/sam3.1`) |
| **Requirements File** | `requirements.txt`, `requirements-models.txt` | — | **`requirements-sam31.txt`** |

---

## 2. Local Hardware Assessment & 4 GiB VRAM Limitation

Direct inspection on the local development workstation (22 December 2026) measured:

- **OS / CPU / RAM:** `Windows-10-10.0.26300-SP0`, `12` logical CPUs, `15.68 GiB` system RAM
- **GPU (`nvidia-smi`):** `NVIDIA GeForce RTX 3050 4GB Laptop GPU`, **`4096 MiB` (4 GiB) VRAM**, NVIDIA Driver `566.07` (CUDA driver `12.7`)
- **Local `preflight-sam31` result (`.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml`, exit code `2`):**
  1. `Python >= 3.12 required (found 3.10.11)` (`.venv`; `py -3.13` has Python `3.13.7` but `torch==2.15.0+cpu` with `cuda_available=False`)
  2. `PyTorch >= 2.7 required (found 2.5.1+cpu)`
  3. `CUDA GPU runtime unavailable (torch.cuda.is_available() is False)`
  4. `PyTorch CUDA build >= 12.6 required (found none)`
  5. `Package 'sam3' (facebookresearch/sam3) is not installed`
  6. `SAM 3.1 checkpoint not found at 'models/sam3.1_multiplex.pt'`
  7. `HF_TOKEN or HUGGINGFACE_HUB_TOKEN not configured for gated facebook/sam3.1 download`

**VRAM caveat:** Even after installing CUDA PyTorch and `sam3` on a 4 GiB RTX 3050 Laptop GPU, **`4096 MiB` VRAM is expected to be insufficient or severely constrained for SAM 3.1 Object Multiplex** (`~0.8B+` parameters plus video multiplex memory and `1920x1080` MOTSChallenge frames). Do not assume 4 GiB VRAM can run SAM 3.1 without OOM; use a higher-VRAM Linux/WSL2 GPU (e.g., >= 16–24 GiB) or Google Colab GPU runtime (T4 16 GiB / L4 24 GiB / A100 40 GiB) and verify `peak_gpu_memory_mb` in `run.json`.

---

## 3. Strict No-Fallback Policy

`src/sam31_backend.py`, `src/vit_features.py`, `src/kalman_filter.py`, `src/sam31_tracker.py`, and the CLI subcommands (`preflight-sam31`, `track-sam31`, `ablate-sam31`) **never** import, load, or fall back to YOLOv8 (`ultralytics`), SAM 2.1 (`sam2`), base SAM 3 (`version="sam3"`), or ResNet-18 (`src.features`).

- If Python `< 3.12`, PyTorch `< 2.7`, CUDA `< 12.6`, `sam3`, `build_sam3_predictor(version="sam3.1")`, or `models/sam3.1_multiplex.pt` is missing, `Sam31VideoBackend` raises `Sam31UnavailableError` immediately and `preflight-sam31` exits with code `2`.
- The only CPU-runnable path for `track-sam31` / `ablate-sam31` without a live SAM 3.1 GPU runtime is **`--from-sam-cache <cache.npz>`**, which replays previously saved `Sam31ObservationCache` observations without instantiating `Sam31VideoBackend` or touching CUDA.

---

## 4. Isolated Linux / WSL2 GPU Setup

Run these commands from the repository root on a Linux or WSL2 machine with an NVIDIA CUDA GPU (`>= 12.6` driver/runtime):

```bash
git checkout research/sam31-vit-kalman

# 1. Create an isolated Python >= 3.12 environment (example using uv or python3.12)
python3 -m pip install --upgrade pip uv
uv venv --python 3.12 --seed .venv-sam31
source .venv-sam31/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 2. Install CUDA >= 12.6 PyTorch >= 2.7 and paired torchvision FIRST
python -m pip install "torch>=2.7.0" "torchvision>=0.22.0" --index-url https://download.pytorch.org/whl/cu126

# 3. Install core dependencies for the SAM 3.1 + ViT-B/16 + Kalman pipeline
python -m pip install -r requirements-sam31.txt

# 4. Install official facebookresearch/sam3 (with build isolation disabled so it reuses CUDA PyTorch)
python -m pip install --no-build-isolation "sam3 @ git+https://github.com/facebookresearch/sam3.git"
```

### Verify and Record Upstream `sam3` Commit Pinning

Because `facebookresearch/sam3` requires network access + CUDA PyTorch and was not pre-installed on the offline Windows CPU host, record the exact installed commit SHA immediately after installation on your GPU host:

```bash
python - <<'PY'
import importlib.metadata as md, inspect, json
from sam3.model_builder import build_sam3_predictor

dist = md.distribution("sam3")
direct_url = dist.read_text("direct_url.json")
commit_id = json.loads(direct_url).get("vcs_info", {}).get("commit_id") if direct_url else None
print("sam3 commit_id:", commit_id)
sig = inspect.signature(build_sam3_predictor)
print("build_sam3_predictor:", sig)
assert "version" in sig.parameters
PY
```

For full reproducibility, pin that exact SHA in your experiment notes or environment lock (`pip install --no-build-isolation "sam3 @ git+https://github.com/facebookresearch/sam3.git@<COMMIT_SHA>"`).

---

## 5. Gated Hugging Face Checkpoint Access (`facebook/sam3.1`)

SAM 3.1 weights on Hugging Face are gated and require approved access:

1. Request access to `facebook/sam3.1` on Hugging Face with your account.
2. Authenticate securely **without committing or hardcoding tokens**:
   - **Linux/WSL2:** Export `HF_TOKEN` in your shell (`export HF_TOKEN=hf_...`) or run `hf auth login` / `huggingface-cli login`.
   - **Google Colab:** Store `HF_TOKEN` in **Colab Secrets** and load it via `google.colab.userdata.get("HF_TOKEN")`.
3. Download the SAM 3.1 Object Multiplex checkpoint to `models/sam3.1_multiplex.pt` (Git-ignored under `models/`):

```bash
mkdir -p models
python - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_files

repo_id = "facebook/sam3.1"
files = list_repo_files(repo_id)
chosen = "sam3.1_multiplex.pt" if "sam3.1_multiplex.pt" in files else [f for f in files if f.endswith(".pt")][0]
cached = hf_hub_download(repo_id=repo_id, filename=chosen)
shutil.copy2(cached, Path("models/sam3.1_multiplex.pt"))
print("Saved models/sam3.1_multiplex.pt from", chosen)
PY
```

---

## 6. Google Colab GPU Setup

Use **`notebooks/sam31_colab_setup.ipynb`** in a Google Colab GPU runtime (T4, L4, or A100). The notebook automates:

1. GPU (`nvidia-smi`) and Python `>= 3.12` checks (provisioning `.venv-sam31` via `uv` if Colab's default Python is older).
2. Cloning/updating `research/sam31-vit-kalman`.
3. Installing CUDA 12.6 PyTorch `>= 2.7`, `requirements-sam31.txt`, and `facebookresearch/sam3` + verifying the installed commit SHA.
4. Secure `HF_TOKEN` authentication via Colab Secrets (`userdata.get("HF_TOKEN")`) and downloading `models/sam3.1_multiplex.pt`.
5. Running `preflight-sam31 --checksum`, `pytest -m gpu_smoke`, 30-frame MOTSChallenge `0005` smoke tracking + evaluation, full `0009` validation + Ablations A–E (`ablate-sam31`), and the guarded held-out `0011` run.

---

## 7. Preflight Verification & CLI Quick Reference

Run preflight before any live GPU inference:

```bash
python -m src.main preflight-sam31 --config configs/sam31_vit_kalman.yaml --checksum
```

- **Exit code `0`:** `ready_for_gpu_inference` is `true`; all prerequisites are satisfied and `checkpoint_sha256` is reported.
- **Exit code `2`:** `ready_for_gpu_inference` is `false`; `missing_prerequisites` lists every missing requirement without printing `HF_TOKEN` values.

Once preflight exits `0`:

```bash
# Opt-in GPU smoke test
python -m pytest -v -m gpu_smoke

# 30-frame MOTSChallenge 0005 smoke run + cache export
python -m src.main track-sam31 data/raw/MOTSChallenge/train/images/0005 \
    --config configs/sam31_vit_kalman.yaml --device cuda --ablation E \
    --start-frame 0 --max-frames 30 --input-fps 14 --save-masks \
    --save-sam-cache results/cache/0005_30f.npz --output results/smoke_sam31_0005

# Evaluate with MOTS + proxy/manifest occlusion metrics
python -m src.evaluate results/smoke_sam31_0005 \
    data/raw/MOTSChallenge/train/instances_txt/0005.txt \
    --multi --seq 0005 --start-frame 0 --max-frames 30 --iou-threshold 0.5

# Ablations A-E on 0009 validation (from live pass or --from-sam-cache)
python -m src.main ablate-sam31 data/raw/MOTSChallenge/train/images/0009 \
    --config configs/sam31_vit_kalman.yaml --device cuda --modes A B C D E \
    --input-fps 30 --save-masks --save-sam-cache results/cache/0009_full.npz \
    --ground-truth data/raw/MOTSChallenge/train/instances_txt/0009.txt \
    --seq 0009 --source png --iou-threshold 0.5 --output results/ablate_sam31_0009
```
