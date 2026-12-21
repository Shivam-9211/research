# Architecture

## Existing single-person baseline pipeline (preserved)

`src.main` streams OpenCV frames through the common initialization and an experiment runner (`A`, `B`, `C`). The `src.detector` (YOLOv8 person-only) and `src.segment` (SAM 2.1 image predictor) modules adapt the external models. `src.features` applies Torchvision ResNet-18 preprocessing and L2 normalization (`512`-D unit vectors). `src.tracker` receives candidate embeddings and returns single-target state and score observations. `src.native` instead drives the SAM 2.1 video predictor using the confirmed first-frame mask. Single-person runners share `src.tracking_output` (`FrameOutput`, `plot_tracking`) for CSV, video, and plot output. `src.evaluate` consumes per-frame annotations and recorded outputs independently of model inference.

## Multi-person modules (Implemented: M1, M2, M3 & M4)

### M1 — Multi-person association & lifecycle (`src/multi_association.py`, `src/multi_tracker.py`, `configs/default.yaml`)

- **`src/multi_association.py`**:
  - Lightweight views `TrackQuery`, `DetectionQuery`, `PairAffinity`, `Stage1Match`/`Stage1Result`, and `Stage2Match`/`Stage2Result`.
  - Spatial overlap and duplicate metrics: `mask_containment`, `compute_mask_or_box_iou` (Mask IoU when both masks are non-empty, else Box IoU), and `is_duplicate_detection` (decides strictly by Mask IoU and containment when both masks are non-empty, falling back to Box IoU only when either mask is absent/empty).
  - Appearance & motion scoring: `compute_appearance_similarity` (`max` cosine similarity against EMA and anchor embeddings) and `compute_motion_consistency` (alpha-beta predicted center Gaussian affinity with hard continuity jump gating). When appearance is unavailable (`raw_cos is None`), Stage-1 affinity renormalizes `w_iou` and `w_motion` over `(w_iou + w_motion)`.
  - 1-to-1 assignment: `linear_assignment` using `scipy.optimize.linear_sum_assignment` with a pure-NumPy Jonker-Volgenant/Munkres fallback (`_hungarian_numpy`), filtering infeasible pairs (`cost >= MAX_VALID_COST`).
  - `associate_stage1` (weighted Mask/Box IoU, appearance, and motion affinity for active tracks) and `associate_stage2` (appearance + relaxed `1.5x` continuity motion matching with per-detection `ambiguity_margin` checks for `LOST` + exited candidates).
- **`src/multi_tracker.py`**:
  - `TrackingState` string enum: `NEW`, `TRACKED`, `OCCLUDED`, `LOST`, `REENTERED`, `EXITED`.
  - `MultiTrackerConfig`: loads preserved top-level keys (`acceptance_threshold`, `ambiguity_margin`, `lost_after`, `max_center_jump_fraction`, `continuity_frames`) and the `multi_person:` section from `configs/default.yaml` safely via `from_dict` (supporting partial configs).
  - `MultiPersonTracker.step(frame_idx, detections, sam_masks=None, frame_shape=None)` returns `TrackUpdateDirective` (`to_register`, `to_reseed`, `to_remove`, `emitted_tracks`), handling 0/1/N initialization, Stage-1/Stage-2 cascade matching, duplicate suppression, partial/complete occlusion, SAM-only patience, border/timeout exits, `ExitedTrackGallery`, and `TentativeTrack` confirmation.

### M2 — Bounded-RAM SAM 2.1 multi-person runner, outputs & CLI (`src/multi_sam.py`, `src/tracking_output.py`, `src/main.py`)

- **`src/multi_sam.py`**:
  - `FrameSource`: unified sequential context manager reading either video files (`open_video`) or integer-stem JPEG directories sorted chronologically, supporting `[start_frame : start_frame + max_frames]` slicing and uniform resolution checks.
  - `StreamingFrameStore`: bounded-RAM `OrderedDict` LRU cache (`frame_cache_size >= 2`, default `4`) storing normalized `[3, S, S]` `float32` frame tensors, dynamically updating `inference_state["num_frames"]` on sequential streams, supporting transparent reload on seekable JPEG paths, and raising `IndexError` for evicted frames on non-seekable streams.
  - `MultiPersonSAMRunner`: loads one `SAM2VideoPredictor` (`apply_postprocessing=False`) wrapped in `SAM2ImagePredictor` to share a single Hiera backbone forward pass per frame (`_inject_image_predictor_features`), propagates active tracks with `propagate_in_video(..., start_frame_idx=t, max_frame_num_to_track=0)`, extracts ResNet-18 embeddings on mask-cropped regions, executes `MultiPersonTracker` directives (`to_remove` before `to_register`/`to_reseed` with `cached_features[t]` snapshot/restore across `reset_state`), and prunes `non_cond_frame_outputs` (`< t - sam_history_window`) and `cached_features` (`< t`).
- **`src/tracking_output.py`**:
  - Preserves single-person `FrameOutput` and `plot_tracking`.
  - Adds `MultiFrameOutput`, `PreviewWindow` (resizable `cv2.WINDOW_NORMAL` window with safe `Q`/`Esc`/window-close handling), `clean_run_directory` (removes stale run artifacts and `masks/*.png` when reusing an output directory), and `plot_multi_tracking` producing `annotated.mp4` (golden-angle HSV palette, translucent mask overlays, solid/dimmed occlusion boxes, `ID:{id} {state}` + optional confidence labels, top HUD with sub-1.0 FPS formatting), 17-column `tracking.csv` (`MULTI_CSV_COLUMNS`), `tracking.json` (retaining timing on 0-track frames), 16-bit overlap-resolved `masks/{frame_index:06d}.png` (with `track_id` range and mask-shape guards), and 3-panel `tracking.png`.
- **`src/main.py`**:
  - Preserves `inspect` and `track --baseline {A,B,C}`; adds `run_multi` and the `track-multi` CLI subcommand (`--output`, `--config`, `--device`, `--sam-checkpoint`, `--start-frame`, `--max-frames`, `--input-fps`, `--preview`, `--save-masks`), validating YAML mapping and finite positive `--input-fps`, preserving container FPS on video inputs, cleaning stale output artifacts, and writing `run.json` (including `input_fps_source` and `preview`).

### M3 — MOTSChallenge dataset adapter & multi-person evaluator (`src/mots_dataset.py`, `src/metrics_multi.py`, `src/evaluate.py`)

- **`src/mots_dataset.py`**:
  - `decode_coco_rle` / `encode_coco_rle`: pure-Python + NumPy column-major COCO compressed RLE codec (no `pycocotools` dependency).
  - `load_mots_png`: decodes 16-bit PNG instance maps into `class 2` pedestrian masks (`2000 <= pid < 3000`) and `ignore_mask` (`10000`).
  - `MOTSSequenceDataset` (reading either `"png"` or `"rle"` sources with `start_frame` / `max_frames` slicing), `ManifestSequenceDataset` (CSV/JSON), and `load_mots_ground_truth` returning `MOTSFrameGT` frames.
  - Authoritative split constants: `TRAIN_SEQS = ("0005", "0002")`, `VAL_SEQS = ("0009",)`, `TEST_SEQS = ("0011",)`, plus `BENCHMARK_CLIPS`.
- **`src/metrics_multi.py` & `src/evaluate.py --multi`**:
  - `evaluate_multi(run_dir, ground_truth, iou_threshold=0.5, return_frames=False)` loads active emitted predictions (`tracking_state not in {"LOST", "EXITED"}`), loads per-frame 16-bit `masks/{t:06d}.png` (falling back to `"box_iou_fallback"` when masks are absent), excludes `ignore_mask` pixels, and runs per-frame 1-to-1 Hungarian matching (`_hungarian_match`).
  - `src.evaluate` preserves single-person `evaluate`/`summarize` and adds `--multi [--seq ...] [--start-frame ...] [--max-frames ...] [--source {png,rle}]` to emit `evaluation.csv` and `evaluation.json`.

### M4 — Association tuning, SAM 2.1 Tiny fine-tuning & 3-way comparison (`src/tune.py`, `src/finetune.py`)

- **`src/tune.py`**:
  - `CachedClip`, `parse_clip_spec`, `load_config`, `merge_config`, `config_diff`, `score_tuple`, `select_best_config`: two-phase hyperparameter tuning utility.
  - Phase 1 (`build_cached_clip`): caches per-frame `YOLOv8` detections (`yolo_confidence=0.15`), shared-backbone `SAM2ImagePredictor` masks, and ResNet-18 embeddings across training clips (`0005` `[0:30]`, `0005` `[100:130]`, `0002` `[0:20]`), then runs two-pass `coordinate_search_candidates` via `evaluate_config_on_cached_clips` over `yolo_confidence`, `confirm_frames`/`confirm_high_conf`, `(w_iou, w_app, w_motion)`, `min_association_score`, `reid_threshold`, `dup_mask_iou_thresh`, and `sam_only_patience`.
  - Phase 2 (`run_full_validation_eval`, `run_tuning`): evaluates `pretrained_default` plus top-`k` non-default candidates end-to-end on `0009` validation (`[0:30]`), selects the winner by `(hota, idf1, mean_mask_iou)`, and writes `results/tuning/best_config.yaml` and `results/tuning/tuning_results.json`.
- **`src/finetune.py`**:
  - `TrainingWindow`, `configure_trainable_modules`, `preprocess_bgr_tensor`, `compute_step_loss`, `run_window_step`, `save_safe_checkpoint`: CPU-feasible SAM 2.1 Tiny fine-tuning on consecutive `K`-frame MOTS windows (`0005` and `0002` train, `0009` val).
  - Freezes `image_encoder` (`eval()`) and static prompts; trains `sam_mask_decoder` (including `conv_s0`/`conv_s1`), `memory_attention`, `memory_encoder`, `obj_ptr_proj`, `obj_ptr_tpos_proj`, `no_obj_embed_spatial`, and `no_obj_ptr` (`11,736,165` trainable / `38,962,498` total parameters) with `AdamW`, gradient clipping (`max_norm=1.0`), ignore-masked BCE+Dice mask loss gated on `gt_area > 0`, and `0.25 * object_score_bce` loss across visible and occluded steps.
  - Saves plain-tensor `weights_only=True`-compatible checkpoints (`models/sam2.1_hiera_tiny_mots_finetuned.pt`) + `results/finetune/finetune_history.json`, and runs `compare_models` for 3-way evaluation (`pretrained_default`, `pretrained_tuned`, `finetuned_tuned` with automatic deduplication when `tuned_config` matches `default_config`) across `0009` and held-out `0011` (`results/comparison/comparison_summary.json`).
