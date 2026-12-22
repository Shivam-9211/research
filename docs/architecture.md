# Architecture

Updated 22 December 2026 (`research/sam31-vit-kalman`).

This repository houses **two strictly isolated pipelines**:
1. **New Research Architecture (`research/sam31-vit-kalman`)**: SAM 3.1 (`"person"` + Object Multiplex) + ViT-B/16 (`768`-D) + per-person 8-state Kalman filter + occlusion-adaptive Hungarian association + Ablations A–E (`src/kalman_filter.py`, `src/vit_features.py`, `src/sam31_backend.py`, `src/sam31_tracker.py`).
2. **Legacy Baseline (`main`) — Preserved Intact**: YOLOv8n + SAM 2.1 Tiny + ResNet-18 (`512`-D) single-person (`A`, `B`, `C`) and multi-person (`track-multi`, `src.tune`, `src.finetune`) modules.

AST and clean-subprocess runtime tests (`tests/test_sam31_integration.py`) enforce **zero imports** from `ultralytics`, `sam2`, `src.detector`, `src.features`, `src.segment`, `src.native`, or `src.multi_sam` across all new research modules.

---

## 1. New Research Architecture (`research/sam31-vit-kalman`)

### 1.1 Per-Person 8-State Kalman Filter (`src/kalman_filter.py`)
- **`KalmanConfig` & `KalmanPrediction`**: Frame-step standardized (`dt_default=1.0`, `time_unit="frames"`) config and immutable prediction snapshots (`state`, `covariance`, `box`, `center`, `uncertainty_xy`).
- **`PersonKalmanFilter`**:
  - State $x = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T \in \mathbb{R}^8$ (`float64`), observation $z = [c_x, c_y, w, h]^T \in \mathbb{R}^4$, constant-velocity $F(dt)$, observation $H = [I_4, 0_4]$, SPD $Q(dt)$ and $R(\text{noise\_scale})$.
  - Strictly monotonic `predict(frame_idx, dt)` and `update(frame_idx, measurement_box, noise_scale)` discipline (one predict per advancing frame before update).
  - Innovation $y = z - H x_{\text{prior}}$ and $S = H P_{\text{prior}} H^T + R_{\text{eff}}$ solved via `np.linalg.solve` (with conditioning jitter fallback, never explicit matrix inversion); squared Mahalanobis distance $d^2 = y^T S^{-1} y$ and $\chi^2_{4, 0.99}$ gate (`mahalanobis_gate=13.28`).
  - Numerically stable Joseph-form covariance update $P_{\text{post}} = (I - KH) P_{\text{prior}} (I - KH)^T + K R_{\text{eff}} K^T$ with symmetric eigenvalue clamping (`[cov_min_eig, cov_max_diag]`).
  - Explicit `predict_only(frame_idx, dt)` path during complete occlusion (grows covariance monotonically with no invented measurements) and `reset_state(frame_idx, box)` for Stage-2 recovery after long gaps.

### 1.2 ViT-B/16 Masked Appearance Extraction & Memory (`src/vit_features.py`)
- **Pure Geometry & Vector Utilities**: `EMBEDDING_DIM = 768`, `INPUT_SIZE = 224`, `unit_vector_768`, `cosine_similarity`, `extract_masked_rgb_crop` (validates `mask.shape == bgr_frame.shape[:2]`, clips boxes, rejects tiny crops/masks, zeros background pixels where `~mask_crop`, converts BGR $\rightarrow$ RGB `uint8`), and `prepare_vit_tensor` (`direct_resize`, `aspect_pad`, `weights_transform`).
- **`ViTFeatureExtractor`**: Loads Torchvision `vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)` (or offline/fine-tuned `checkpoint_path`) with `model.heads = torch.nn.Identity()`, runs batched `torch.inference_mode()`, and returns `float32` unit vectors `(768,)`.
- **`AppearanceMemory`**: Maintains `anchor`, quality-weighted `ema`, bounded `gallery` (`maxlen=8`), and adaptive `baseline_area`. Freezes all appearance updates when `is_predicted_only`, `is_partial`, `confidence < min_update_confidence` (`0.50`), `max_overlap_iou >= overlap_freeze_thresh` (`0.20`), or `mask_area / baseline_area < min_area_ratio` (`0.55`).

### 1.3 Official SAM 3.1 Object Multiplex Backend & Preflight (`src/sam31_backend.py`)
- **`Sam31UnavailableError` & `preflight_sam31`**: Checks Python `>= 3.12`, PyTorch `>= 2.7.0`, CUDA `>= 12.6`, `torch.cuda.is_available()`, `sam3` installation + `inspect.signature(build_sam3_predictor)` support for `version="sam3.1"`, checkpoint existence/SHA-256 (`models/sam3.1_multiplex.pt`), and boolean `hf_token_configured` (never logging token strings). Zero legacy fallback.
- **`Sam31FrameSource`**: Standalone clip-sliced reader (`start_frame`, `max_frames`, `default_fps`) for MP4 videos and integer-stem `.jpg`/`.jpeg` directories, yielding strictly 0-based clip-relative `(frame_idx, timestamp, bgr_frame)`.
- **`Sam31VideoBackend`**: Calls `build_sam3_predictor(version="sam3.1", checkpoint_path=...)`, stages sliced clips cleanly so `frame_index=0` aligns with `start_frame`, sends `add_prompt(..., text="person")`, runs forward-only `propagate_in_video(..., propagation_direction="forward")`, supports chunked forward `rediscovery_interval`, validates required output keys (`out_binary_masks`, `out_boxes_xywh`, `out_probs`, `out_obj_ids`), deduplicates instances mask-first (`decode_sam31_outputs`), and closes sessions in `finally:`.
- **`Sam31ObservationCache`**: Saves/loads compressed `.npz` masks + JSON metadata so `--from-sam-cache` replays `track-sam31` and `ablate-sam31` on CPU or GPU without instantiating `Sam31VideoBackend`.

### 1.4 SAM 3.1 + ViT-B/16 + Kalman Tracker & Ablation Engine (`src/sam31_tracker.py`)
- **`Sam31TrackerConfig` & `Sam31TrackObservation`**: Configures Ablation Modes `A`–`E` and emits `MultiFrameOutput`-compatible observations plus `sam_obj_id`, `observation_source` (`"sam31_visible"` | `"kalman_prediction_only"`), `is_prediction_only`, `occlusion_level` (`"none"` | `"partial"` | `"complete"`), and `mahalanobis_d2`.
- **`Sam31Tracker`**:
  - Maintains separate `sam_to_research_id` and `research_to_sam_id` bidirectional dictionaries (SAM IDs act as bounded tie-breaker evidence `sam_id_bonus=0.05`, never overriding Mahalanobis or ViT contradictions).
  - Runs Stage-1 Hungarian association (`w_iou=0.40`, `w_app=0.35`, `w_motion=0.25` in Mode D; reliability-modulated adaptive fusion + `R` inflation + ViT freeze under partial occlusion in Mode E), Stage-2 recovery over `LOST` + `ExitedTrackGallery` (`reid_threshold=0.75`, `ambiguity_margin=0.05`), border exit detection, `OCCLUDED` `predict_only` emission (`is_prediction_only=True`, `mask=None`, `mask_area=0`), and `TentativeTrack` arrival confirmation.

### 1.5 CLI, Schema v2.0-sam31 Outputs & Occlusion Evaluation (`src/main.py`, `src/tracking_output.py`, `src/metrics_multi.py`, `src/evaluate.py`)
- **`src/tracking_output.py`**: Preserves 17-column `MULTI_CSV_COLUMNS` (`schema_mode="legacy"`) and adds 22-column `SAM31_CSV_COLUMNS` (`schema_mode="sam31"`, `tracking.json` `schema_version="2.0-sam31"`). When `is_prediction_only=True`, `annotated.mp4` draws dimmed `ID:{id} OCCLUDED (PRED)` boxes and `masks/{t:06d}.png` receives zero pixels for that track.
- **`src/metrics_multi.py` & `src/evaluate.py`**: `_load_prediction_rows` filters out `is_prediction_only=True` rows so predicted occlusion boxes never count as visible segmentations in HOTA/IDF1/Recall/Precision. Adds optional `--occlusion-manifest` CSV (`frame_index,gt_id,occlusion_state`) and `occlusion_metrics` (`"proxy"` or `"explicit_manifest"`).
- **`src/main.py`**: Adds `preflight-sam31`, `track-sam31`, and `ablate-sam31` (writing `ablation_summary.json` and `ablation_summary.csv` across modes `A`–`E` on identical observations).

---

## 2. Legacy Baseline Architecture (`main` — Preserved Intact)

### 2.1 Single-Person Baselines (`A`, `B`, `C`)
`src.main` streams OpenCV frames through `src.detector` (`YOLOv8n`), `src.segment` (`SAM 2.1` image predictor), `src.features` (ResNet-18 `512`-D), `src.tracker`, or `src.native` (SAM 2.1 video predictor), writing `FrameOutput` / `plot_tracking` and evaluating via single-person `src.evaluate`.

### 2.2 Multi-Person Legacy Pipeline (`track-multi`, M1–M4)
- **M1 (`src/multi_association.py`, `src/multi_tracker.py`, `configs/default.yaml`):** Alpha-beta constant-velocity motion, ResNet-18 `512`-D EMA/anchor cosine similarity, Stage-1/Stage-2 Hungarian cascade, `ExitedTrackGallery`, `TentativeTrack`.
- **M2 (`src/multi_sam.py`, `src/tracking_output.py`, `src/main.py`):** `FrameSource`, bounded-LRU `StreamingFrameStore`, single-pass Hiera backbone sharing `MultiPersonSAMRunner` (`SAM2VideoPredictor` + `SAM2ImagePredictor`), `MultiFrameOutput` (`17`-column `MULTI_CSV_COLUMNS`), `PreviewWindow`, `clean_run_directory`, `track-multi`.
- **M3 (`src/mots_dataset.py`, `src/metrics_multi.py`, `src/evaluate.py --multi`):** Pure-Python COCO RLE + 16-bit PNG MOTSChallenge adapter (`TRAIN_SEQS = ("0005", "0002")`, `VAL_SEQS = ("0009",)`, `TEST_SEQS = ("0011",)`), `evaluate_multi` with `10000` ignore-region filtering.
- **M4 (`src/tune.py`, `src/finetune.py`):** Cached train-clip coordinate search (`src.tune`) and CPU-feasible SAM 2.1 Tiny fine-tuning (`src.finetune`, frozen `image_encoder`, `11,736,165` trainable params).
