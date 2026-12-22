# Completed Work

Updated 22 December 2026 (`research/sam31-vit-kalman`).

Completed work is separated strictly into:
1. **New Research Architecture (`research/sam31-vit-kalman`)** — Code, configs, Colab/setup guides, and CPU mocked/synthetic tests complete; real CUDA GPU runs remain pending (see [REMAINING.md](REMAINING.md)).
2. **Legacy Baseline (`main`)** — 100% complete and preserved untouched.

---

## 1. New Research Architecture (`research/sam31-vit-kalman`) — Verified Completed Deliverables

### MS-1: Kalman Filter & ViT-B/16 Feature Modules
- [x] `src/kalman_filter.py`: Implemented `KalmanConfig`, `KalmanPrediction`, `box_to_cxcywh`, `cxcywh_to_box`, and `PersonKalmanFilter` (8-state `[cx, cy, w, h, vx, vy, vw, vh]`, `F(dt)`, SPD `Q(dt)`/`R(noise_scale)`, `np.linalg.solve` innovation, Joseph-form covariance update with eigenvalue stabilization, Mahalanobis gating, monotonic `predict`/`update` discipline, `predict_only`, and `reset_state`).
- [x] `src/vit_features.py`: Implemented `ViTFeatureConfig`, `unit_vector_768`, `cosine_similarity`, `extract_masked_rgb_crop`, `prepare_vit_tensor` (`direct_resize`, `aspect_pad`, `weights_transform`), `ViTFeatureExtractor` (`torchvision.models.vit_b_16` with `heads = Identity()`, `768`-D L2-normalized outputs, offline checkpoint loading), and `AppearanceMemory` (anchor + quality-weighted EMA + gallery with overlap/confidence/area-drop contamination protection).
- [x] `tests/test_kalman_filter.py` (`10 passed`) & `tests/test_vit_features.py` (`11 passed`) verified on CPU.

### MS-2: SAM 3.1 Backend, Preflight, Config & Requirements
- [x] `src/sam31_backend.py`: Implemented `Sam31UnavailableError`, `Sam31Config`, `Sam31Observation`, `Sam31PreflightReport`, `preflight_sam31` (boolean secret check, never logs `HF_TOKEN`), `decode_sam31_outputs` (mask/box validation, normalized vs pixel `xywh`, mask-first deduplication), `Sam31FrameSource` (standalone MP4/JPEG clip slicer), `Sam31VideoBackend` (`build_sam3_predictor(version="sam3.1")`, `"person"` text prompt, forward-only `propagate_in_video`, `rediscovery_interval`, guaranteed `close_session`), and `Sam31ObservationCache`.
- [x] `configs/sam31_vit_kalman.yaml` and `requirements-sam31.txt` created with all SAM 3.1, ViT-B/16, Kalman, tracker, ablation, and evaluation settings.
- [x] `tests/test_sam31_backend.py` (`8 passed`) verified with mocked predictor and AST import-isolation checks.

### MS-3: SAM 3.1 + ViT-B/16 + Kalman Tracker & Ablation Engine
- [x] `src/sam31_tracker.py`: Implemented `Sam31TrackerConfig`, `Sam31TrackObservation`, `ExitedTrackGallery`, and `Sam31Tracker` with separate `sam_to_research_id` / `research_to_sam_id` maps, Ablations A–E (`A`: Native SAM 3.1, `B`: +ViT, `C`: +Kalman, `D`: +ViT+Kalman fixed, `E`: +ViT+Kalman adaptive fusion), duplicate suppression, partial-occlusion appearance freeze + Kalman `R` inflation, complete-occlusion `predict_only` (`is_prediction_only=True`, `mask=None`, `mask_area=0`), Stage-2 `LOST`/`ExitedTrackGallery` recovery, and border exit detection.
- [x] `tests/test_sam31_tracker.py` (`13 passed`) verified across crossings, partial/complete occlusion, long-gap recovery, ambiguity rejection, border exits, active `sam_obj_id` ownership, and SAM ID swap override (`Mode E` vs `Mode A`).

### MS-4: CLI, Outputs, Occlusion Metrics & Integration Verification
- [x] `src/tracking_output.py`: Preserved 17-column `MULTI_CSV_COLUMNS` (`schema_mode="legacy"`) and added 22-column `SAM31_CSV_COLUMNS` (`schema_mode="sam31"`), `schema_version="2.0-sam31"`, dimmed `OCCLUDED (PRED)` rendering, and strict guard preventing `is_prediction_only=True` rows from painting `masks/{t:06d}.png`.
- [x] `src/metrics_multi.py` & `src/evaluate.py`: Excluded `is_prediction_only=True` from visible detection matching; added `--occlusion-manifest` and `occlusion_metrics` (`proxy` & `explicit_manifest` protocols reporting `confirmed_complete_occlusion_events`, `recovered_identity_events`, `identity_recovery_rate`, `mean_time_to_recovery_frames`, `reappearance_idsw`, `false_visible_detections_during_complete_occlusion`, `duration_bins`, partial-occlusion IDF1/recall/IDSW, and `failure_cases`).
- [x] `src/main.py`: Added `preflight-sam31`, `track-sam31` (live or `--from-sam-cache`, `--save-sam-cache`, `--ablation {A,B,C,D,E}`), and `ablate-sam31` (`ablation_summary.json` / `.csv`) while keeping all legacy commands intact.
- [x] `tests/test_sam31_integration.py` (`6 passed, 1 skipped` [`test_real_sam31_gpu_smoke_opt_in`]): Verified AST + clean-subprocess runtime import isolation (zero `ultralytics`/`sam2`/`src.detector`/`src.features`/`src.segment`/`src.native`/`src.multi_sam` imports), `preflight-sam31` exit code `2` & mocked exit code `0`, `Sam31UnavailableError` with zero legacy fallback, `--from-sam-cache` end-to-end execution, and `ablate-sam31` A–E + occlusion metrics.

### Gate 2 Challenger Regressions & Final Verification
- [x] `src/sam31_tracker.py`, `src/sam31_backend.py`, `src/kalman_filter.py`, `src/vit_features.py`: Landed 4 Gate 2 Empirical Challenger fixes (preventing duplicate `NEW` track spawn / `sam_obj_id` theft when Stage-1 misses an active track, calibrating Mode E 4-DOF partial-occlusion motion scoring/gating so feasible partial occlusions are not rejected, resolving stringified `Literal` annotations in `preflight_sam31`, and ignoring `None` overrides in `KalmanConfig.from_dict` / `ViTFeatureConfig.from_dict`).
- [x] `tests/test_sam31_challenger_regressions.py` (`4 passed`) + `tests/test_sam31_tracker.py::test_step5_active_sam_id_ownership_prevents_duplicate_spawn` verified (`52 passed, 1 skipped` in SAM 3.1 suite; `122 passed, 2 skipped` repo-wide via `.\.venv\Scripts\python.exe -m pytest -q`).
- [x] Created `notebooks/sam31_colab_setup.ipynb` (`nbformat 4.5`, validated cleanly with `json.load`, unexecuted cells / empty outputs) covering Colab GPU/Python `>= 3.12` checks, `uv` Python 3.12 provisioning, `research/sam31-vit-kalman` checkout, CUDA `>= 12.6` PyTorch `>= 2.7` + `requirements-sam31.txt` + `facebookresearch/sam3` install & SHA pinning verification, Colab Secrets `HF_TOKEN` authentication, `preflight-sam31`, `pytest -m gpu_smoke`, 30-frame `0005` smoke, full `0009` A–E ablation, and guarded `0011` held-out run.
- [x] Created `docs/sam31_setup.md` comparing legacy `.venv` vs isolated `.venv-sam31`, documenting local `RTX 3050 4GB Laptop GPU` (`4096 MiB` VRAM) limits, Linux/WSL2/Colab setup, gated HF access, and no-fallback policy.
- [x] Directly executed `.\.venv\Scripts\python.exe -m src.main preflight-sam31 --config configs\sam31_vit_kalman.yaml` (exit code `2`, `ready_for_gpu_inference: false`), `.\.venv\Scripts\python.exe -m compileall -q src tests` (exit code `0`), and `.\.venv\Scripts\python.exe -m pytest -q` (`122 passed, 2 skipped`).
- [x] Updated `README.md`, `STATUS.md`, `PROGRESS.md`, `COMPLETED.md`, `REMAINING.md`, `docs/architecture.md`, `docs/methodology.md`, `docs/limitations.md`, and `docs/research_log.md`.

---

## 2. Legacy Baseline (`main` — YOLOv8n + SAM 2.1 Tiny + ResNet-18) — Preserved Record

- [x] **Single-person baselines (`A`, `B`, `C`) & MOTSChallenge setup (`45%`):** `src/video.py`, `src/geometry.py`, `src/detector.py`, `src/selection.py`, `src/segment.py`, `src/features.py`, `src/tracker.py`, `src/native.py`, `src/tracking_output.py`, `src/evaluate.py`, `12/12` baseline tests, and validated MOTSChallenge download/extraction (`2,862` JPEGs, `2,862` 16-bit PNGs, `228` pedestrian tracks, `0` mismatches).
- [x] **Legacy M1 (`+15%`):** `src/multi_association.py`, `src/multi_tracker.py`, `configs/default.yaml` (`multi_person:`), `11/11` tests (`tests/test_multi_tracker.py`).
- [x] **Legacy M2 (`+15%`):** `src/multi_sam.py`, `MultiFrameOutput`, `track-multi` CLI, `6/6` tests (`tests/test_multi_smoke.py`), `0005` `[0:10]` CPU smoke (`HOTA=0.6110`).
- [x] **Legacy M3 (`+10%`):** `src/mots_dataset.py` (16-bit PNG + pure-Python COCO RLE), `src/metrics_multi.py`, `src/evaluate.py --multi`, `7/7` tests (`tests/test_mots_and_metrics.py`).
- [x] **Legacy M4 (`+10%`):** `src/tune.py`, `src/finetune.py` (`11,736,165` trainable params, `models/sam2.1_hiera_tiny_mots_finetuned.pt`), 3-way comparison, `5/5` tests (`tests/test_finetune_smoke.py`).
- [x] **Legacy M5 & Review Audit (`+5%`):** `tests/test_acceptance_multi.py` (`6` cases), `tests/test_review_regressions.py` (`14` tests), `yolo_image_size: 1280` fix (`0009`: `HOTA=0.8324`, `IDF1=0.9507`; `0011`: `Rec=0.8262`, `HOTA=0.7600`). Total legacy regression suite: `61 passed`.
- [x] **MOSEv2 Download Setup (Disarmed):** `scripts/dataset/` worker & manifest (`FudanCVL/MOSEv2` pinned revision `24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704`) + `tests/test_mosev2_download.py` (`9 passed, 1 skipped`).

See [STATUS.md](STATUS.md), [PROGRESS.md](PROGRESS.md), [REMAINING.md](REMAINING.md), and [docs/research_log.md](docs/research_log.md).
