# Remaining Work

Updated 22 December 2026 (`research/sam31-vit-kalman`).

All **CPU-runnable implementation milestones (MS-1 through MS-5 + Gate 2 Challenger fixes)** for the new SAM 3.1 + ViT-B/16 + Kalman research pipeline are complete and verified (`52 passed, 1 skipped` in SAM 3.1 tests; `61 passed` in preserved legacy baseline tests; `9 passed, 1 skipped` in MOSEv2 worker tests; `122 passed, 2 skipped` repo-wide). **Real GPU execution, upstream `sam3` commit SHA recording, and scientific ablation benchmarks remain pending** because the local Windows workstation lacks CUDA PyTorch (`2.5.1+cpu` / `2.15.0+cpu`), `sam3`, the gated `models/sam3.1_multiplex.pt` checkpoint, and sufficient GPU VRAM (`4096 MiB` RTX 3050 Laptop GPU).

---

## 1. Blocking Prerequisites for Real SAM 3.1 GPU Runs (Observed Locally 22 Dec 2026)

Running `.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml` exits with code **`2`** (`ready_for_gpu_inference: false`) due to:
1. Python `>= 3.12` required in the active runner (`.venv` is `3.10.11`; `py -3.13` has `3.13.7` but lacks CUDA PyTorch and `sam3`).
2. PyTorch `>= 2.7.0` with CUDA `>= 12.6` required (only `2.5.1+cpu` and `2.15.0+cpu` are installed locally).
3. `sam3` (`facebookresearch/sam3`) is not installed; exact upstream commit SHA must be recorded on a GPU host after installation.
4. Gated Hugging Face access (`facebook/sam3.1`) and `models/sam3.1_multiplex.pt` are not present locally.
5. Local GPU (`NVIDIA GeForce RTX 3050 4GB Laptop GPU`) has `4096 MiB` VRAM, which is expected to OOM under SAM 3.1 Object Multiplex video inference; run on Google Colab (T4/L4/A100 via `notebooks/sam31_colab_setup.ipynb`) or a higher-VRAM Linux/WSL2 GPU host.

---

## 2. Pending Scientific & GPU Execution Tasks (`research/sam31-vit-kalman`)

- [ ] **GPU Environment Verification & Commit Pinning (`M1`):** Provision `.venv-sam31` on Google Colab or a CUDA `>= 12.6` GPU host per `docs/sam31_setup.md` / `notebooks/sam31_colab_setup.ipynb`, record the exact `facebookresearch/sam3` commit SHA, verify `preflight-sam31 --checksum` exits `0`, and run `pytest -v -m gpu_smoke`.
- [ ] **Short-Clip SAM 3.1 GPU Smoke Run (`M2`):** Execute `track-sam31` on MOTSChallenge `0005` (`0..29`, `640x480`, `14` FPS) with `--save-sam-cache` and `evaluate --multi`, measuring real `peak_gpu_memory_mb`, FPS, mask IoU, HOTA, IDF1, and IDSW.
- [ ] **Train/Validation Calibration & Full `0009` Ablations A–E (`M3–M6`):** Run full `0005` (`837` frames), `0002` (`600` frames), and `0009` (`525` frames) on GPU; compare Ablations A (Native SAM 3.1), B (+ViT-B/16), C (+Kalman), D (+ViT+Kalman fixed weights), and E (+ViT+Kalman occlusion-adaptive fusion & memory protection) using both `"proxy"` and explicit `--occlusion-manifest` protocols; tune `Q`/`R`/gates strictly on `0005`/`0002`/`0009`.
- [ ] **Held-Out MOTSChallenge `0011` Evaluation (After Validation Freeze):** Run Ablations A–E once on `0011` (`900` frames) strictly after freezing all `configs/sam31_vit_kalman.yaml` parameters, and compare fairly against the preserved legacy YOLOv8n + SAM 2.1 Tiny + ResNet-18 baseline.
- [ ] **MOSEv2 Dataset Acquisition & Person-Category Adaptation:** After explicit download authorization, execute the disarmed MOSEv2 worker (`docs/MOSEV2_DOWNLOAD_SETUP.md`), implement person-category filtering & occlusion evaluation on MOSEv2, and evaluate generalization beyond MOTSChallenge.
- [ ] **Optional Later-Stage Training:** Evaluate identity-supervised ViT-B/16 Re-ID fine-tuning and/or supported SAM 3.1 fine-tuning strictly after the pretrained SAM 3.1 A–E baseline is benchmarked and frozen.
- [ ] **Branch Review Before Merging:** Keep `main` (`a5e3cdc`) untouched until real GPU validation metrics on `research/sam31-vit-kalman` are recorded and reviewed.

---

## 3. Legacy Baseline (`main`) — Completed (Optional Future Items Preserved)

The legacy YOLOv8n + SAM 2.1 Tiny + ResNet-18 pipeline is **100% complete** across single-person baselines and Milestones M1–M5. Non-blocking legacy-only optional extensions (e.g., full-sequence GPU runs of `track-multi` or stronger YOLO detectors for `track-multi`) remain secondary to the new SAM 3.1 + ViT-B/16 + Kalman research track.

See [STATUS.md](STATUS.md), [PROGRESS.md](PROGRESS.md), [COMPLETED.md](COMPLETED.md), [docs/sam31_setup.md](docs/sam31_setup.md), and [docs/limitations.md](docs/limitations.md).
