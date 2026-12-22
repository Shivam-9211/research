# Limitations

Updated 22 December 2026 (`research/sam31-vit-kalman`).

## 1. New Research Architecture (`research/sam31-vit-kalman`) — Verified Blockers & Limitations

- **Local CUDA / `sam3` / Checkpoint Blockers (Directly Observed 22 Dec 2026):**
  - On the local Windows development laptop (`Windows-10-10.0.26300-SP0`, `12` logical CPUs, `15.68 GiB` RAM, `NVIDIA GeForce RTX 3050 4GB Laptop GPU` with `4096 MiB` VRAM), neither `.venv` (`Python 3.10.11`, `torch==2.5.1+cpu`) nor system `py -3.13` (`Python 3.13.7`, `torch==2.15.0+cpu`) has CUDA PyTorch installed (`cuda_available=False`), `facebookresearch/sam3` (`sam3`) is absent, and `models/sam3.1_multiplex.pt` (gated `facebook/sam3.1`) is absent.
  - Running `.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml` exits with code `2` (`ready_for_gpu_inference: false`). Per the strict no-fallback policy, live SAM 3.1 tracking cannot run locally on CPU and never falls back to YOLOv8/SAM 2.1.
- **Local 4 GiB VRAM Headroom Limit:** Even with CUDA >= 12.6 PyTorch and `sam3` installed, `4096 MiB` VRAM on the local RTX 3050 Laptop GPU is expected to be insufficient for SAM 3.1 Object Multiplex (`~0.8B+` params + video multiplex memory on `1920x1080` sequences) without OOM. Real GPU benchmarks must be measured on Google Colab (T4 16 GiB / L4 24 GiB / A100 40 GiB via `notebooks/sam31_colab_setup.ipynb`) or a higher-VRAM Linux/WSL2 host.
- **Unverified Real GPU & Scientific Ablation Performance:** All 47 passing SAM 3.1 unit/integration tests use mocked predictors, synthetic occlusion clips, or `Sam31ObservationCache` fixtures (`test_real_sam31_gpu_smoke_opt_in` skips cleanly locally). Real SAM 3.1 person discovery recall/precision, `peak_gpu_memory_mb`, FPS, upstream `sam3` commit SHA behavior, and Ablation A–E quantitative differences on MOTSChallenge (`0005`, `0002`, `0009`, `0011`) and MOSEv2 remain **unmeasured** until run on GPU.
- **Offline Causal Clip Inference vs. Live Streaming:** `Sam31VideoBackend` uses `start_session(resource_path=...)` with `propagation_direction="forward"`, which preloads a clip directory or MP4 file (`inference_mode: "offline_forward_causal_clip"`). It is causal in observation order (no future look-ahead) but is offline file/directory inference rather than a proven live camera stream.
- **Kalman Linear Motion & Camera Motion Assumptions:** `PersonKalmanFilter` uses a constant-velocity 8-state model in image coordinates; abrupt non-linear camera panning/shaking or rapid pedestrian turns during prolonged occlusion can cause Mahalanobis gating rejections, requiring Stage-2 ViT appearance recovery with relaxed motion gating.
- **Proxy Complete-Occlusion Heuristic:** When an explicit `--occlusion-manifest` is absent, MOTSChallenge visible-only GT cannot distinguish complete occlusion from detector/annotator exit outside overlapping gaps, so `"proxy"` mode restricts `"confirmed_complete_occlusion_events"` strictly to interior GT gaps whose linearly interpolated box overlaps another visible GT person (`IoU >= 0.20`), leaving non-overlapping gaps as `"unknown"`.
- **MOSEv2 Pending Acquisition:** MOSEv2 is the primary occlusion-aware target dataset, but its download worker (`~84.81 GB`) remains disarmed pending explicit authorization (`docs/MOSEV2_DOWNLOAD_SETUP.md`).

---

## 2. Legacy Baseline (`main` — YOLOv8n + SAM 2.1 Tiny + ResNet-18) — Preserved Record

- **Single-person baselines & I/O:** Native propagation (`C`) stages numbered JPEGs and loads the SAM video tensor into system memory (~12 MiB/frame plus model state); ResNet-18 (`512`-D) depends on clothing/pose/illumination; `annotated.mp4` is silent (`mp4v`).
- **CPU-only throughput & short-clip evaluation:** Local legacy verification ran on Windows CPU-only (`0.0812` FPS on `0005` `640x480`; `0.0291–0.0445` FPS on `1920x1080` at `1280px` YOLO).
- **Remaining small/crowded pedestrian misses (`YOLOv8n`):** Raising `yolo_image_size` to `1280` lifted held-out `0011` recall from `0.6474` to `0.8262` (`HOTA: 0.7024 -> 0.7600`), while `17.4%` FN and `2` undetected new GT tracks remained due to `yolov8n.pt` capacity limits.
- **Short-clip association tuning sensitivity (`src.tune`):** Lowering `yolo_confidence` (`0.25 -> 0.20`) and `sam_only_patience` (`3 -> 2`) improved cached `0005`/`0002` replay (`HOTA: 0.5754 -> 0.5857`) but degraded `0009` validation (`HOTA: 0.7358 -> 0.6995`).
- **Unexercised legacy paths:** CUDA GPU execution, interactive OpenCV GUI point-clicking, WSL2, and Colab paths were not executed locally for the legacy pipeline.
