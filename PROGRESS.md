# Project progress

## Current milestone

Updated 21 December 2026.

The research goal is continuous multi-person tracking. Detect all visible persons, segment and propagate their masks with SAM 2.1, and inspect every frame to register newly visible persons with persistent video-local IDs.

All eight original single-target baseline milestones (`45%`) and all five multi-person milestones (**M1 +15%**, **M2 +15%**, **M3 +10%**, **M4 +10%**, **M5 +5%**) are **100% complete and verified** (**0% remaining blockers**).

| Milestone / Workflow Stage | Status | Completion Weight |
|---|---|---:|
| Single-person baselines A, B, C, output, evaluation & 12 baseline tests | Complete | 45% |
| **M1:** Multi-person 1-to-1 association, duplicate suppression, two-stage cascade & lifecycle state machine (`src/multi_association.py`, `src/multi_tracker.py`, `configs/default.yaml`, `tests/test_multi_tracker.py`) | Complete | 15% |
| **M2:** Bounded-RAM SAM 2.1 multi-person propagation runner, `MultiFrameOutput` (annotated MP4/CSV/JSON/16-bit PNGs/plots) & `track-multi` CLI (`src/multi_sam.py`, `src/tracking_output.py`, `src/main.py`, `tests/test_multi_smoke.py`) | Complete | 15% |
| **M3:** MOTSChallenge PNG + pure-Python RLE adapter & multi-person evaluator (`src/mots_dataset.py`, `src/metrics_multi.py`, `src/evaluate.py --multi`, `tests/test_mots_and_metrics.py`) | Complete | 10% |
| **M4:** Pretrained evaluation, association tuning (`0005`/`0002` → `0009`), CPU-feasible SAM 2.1 Tiny fine-tuning & 3-way comparison on `0009` and held-out `0011` (`src/tune.py`, `src/finetune.py`, `tests/test_finetune_smoke.py`) | Complete | 10% |
| **M5:** Black-box acceptance suite (`tests/test_acceptance_multi.py`), final verification (`pytest -q`, `py_compile`, Git hygiene audit) & documentation audit | Complete | 5% |
| **Total** | **100% Complete** | **100% / 100%** |

MOTSChallenge (MOTS20 training sequences) is acquired and locally validated under the Git-ignored `data/` directory for development, optional model fine-tuning, and evaluation. `data/raw/downloads/MOTSChallenge.zip` (`426,935,053` bytes, SHA-256 `3a727165b17c093e35802a5855ccfbae8838c8db6fe8821e91e8fe45598676b2`) passed ZIP integrity verification and extracted into `data/raw/MOTSChallenge/` (`479,106,407` bytes, `5,732` files across `12` directories), with all `2,862` RGB JPEG frames, `2,862` 16-bit PNG masks, `228` sequence-local pedestrian tracks, and `4` `instances_txt/*.txt` files validated (`0002` and `0005` training, starting with `0005` for short-clip runs; `0009` validation; `0011` held-out testing). See [dataset setup](docs/dataset_setup.md).

See [status](STATUS.md), [completed work](COMPLETED.md) and [remaining work](REMAINING.md) for the current handoff.

## Completed work and files

| File | Purpose |
|---|---|
| `.gitignore` | Excludes environment, checkpoints, videos, embeddings, and generated run artifacts. |
| `requirements.txt`, `requirements-models.txt` | Pinned core dependencies (including `scipy==1.15.3`) and the optional model stack with a pinned Meta SAM revision. |
| `configs/default.yaml` | Weight paths, SAM architecture, YOLO settings, baseline thresholds, and M1 `multi_person:` configuration parameters. |
| `src/__init__.py`, `src/main.py` | Package and CLI orchestration for `inspect`, single-person baselines `A`/`B`/`C` (`track`), and **M2** continuous multi-person tracking (`run_multi`, `track-multi`). |
| `src/video.py`, `src/geometry.py` | Video metadata and decoding checks, box extraction, mask overlays, and lossless crops. |
| `src/selection.py`, `src/segment.py` | Interactive or numeric point prompts, mask confirmation, first-frame artifacts, and box-prompted SAM masks. |
| `src/detector.py`, `src/features.py`, `src/tracker.py` | Person-only YOLOv8, unit-normalized ResNet-18 features, score ranking, and single-target observation state. |
| `src/native.py` | Native SAM 2.1 video propagation with shared mask initialization (single-target baseline C). |
| `src/multi_association.py` | **M1:** Pairwise affinity (Mask/Box IoU, EMA/anchor cosine similarity, Gaussian motion consistency), feasibility gating, duplicate suppression metrics, and 1-to-1 Hungarian assignment (`scipy.optimize.linear_sum_assignment` + pure-NumPy fallback) for Stage 1 and Stage 2. |
| `src/multi_tracker.py` | **M1:** `TrackingState` (`NEW`, `TRACKED`, `OCCLUDED`, `LOST`, `REENTERED`, `EXITED`), `ExitedTrackGallery`, `MultiTrackerConfig`, `TrackUpdateDirective`, and `MultiPersonTracker` two-stage cascade state machine. |
| `src/multi_sam.py` | **M2:** `FrameSource` (video + integer-stem JPEG directory reader), `StreamingFrameStore` (bounded LRU `frame_cache_size >= 2`, default `4`, dynamic `num_frames`), and `MultiPersonSAMRunner` (single `SAM2VideoPredictor` + `SAM2ImagePredictor` sharing one Hiera backbone pass per frame, `to_remove` before `to_register`/`to_reseed` with `cached_features` snapshot/restore, `non_cond_frame_outputs` pruning). |
| `src/mots_dataset.py` | **M3:** Pure-Python COCO RLE decoder/encoder (`decode_coco_rle`, `encode_coco_rle`), 16-bit PNG loader (`load_mots_png`), `MOTSSequenceDataset`, `ManifestSequenceDataset`, `load_mots_ground_truth`, split constants (`0002`, `0005`, `0009`, `0011`), and ignore-mask (`10000`) extraction. |
| `src/metrics_multi.py` | **M3:** `evaluate_multi` computing Mask IoU, Box IoU, Precision/Recall/F1, IDF1/IDP/IDR, HOTA/DetA/AssA (19 thresholds $\alpha \in \{0.05,\dots,0.95\}$), IDSW, New-Person Detection Delay, FPS, and MOTS `10000` ignore-region filtering. |
| `src/tracking_output.py`, `src/evaluate.py` | Single-target `FrameOutput`/`plot_tracking` plus **M2** `MultiFrameOutput`/`plot_multi_tracking` (`annotated.mp4`, 17-column `tracking.csv`, `tracking.json`, 16-bit `masks/{t:06d}.png`, 3-panel `tracking.png`); single-target evaluation plus **M3** `--multi` CLI evaluation outputting `evaluation.csv` and `evaluation.json`. |
| `src/tune.py` | **M4:** Two-phase pretrained evaluation and coordinate-descent association/lifecycle tuner (`0005` `[0:30]`, `0005` `[100:130]`, `0002` `[0:20]` cached replay → `0009` `[0:30]` validation selecting on `HOTA`, `IDF1`, `mean_mask_iou`), writing `results/tuning/best_config.yaml` and `results/tuning/tuning_results.json`. |
| `src/finetune.py` | **M4:** CPU-feasible SAM 2.1 Tiny fine-tuning (frozen `image_encoder`, `11,736,165` / `38,962,498` trainable parameters across decoder, memory, and object-pointer/score heads; ignore-aware BCE+Dice+object-score loss) + 3-way end-to-end model comparison (`results/finetune/finetune_history.json`, `results/comparison/comparison_summary.json`, `models/sam2.1_hiera_tiny_mots_finetuned.pt`). |
| `tests/test_core.py`, `tests/test_smoke.py` | 12 checkpoint-free baseline tests for numeric edge cases, masks, state transitions, decoding, output, and single-person evaluation. |
| `tests/test_multi_tracker.py` | **M1:** 11 checkpoint-free unit and lifecycle tests covering config loading, Hungarian fallback, 0/N-person start, tentative expiry, arrivals, duplicate suppression, crossings, partial/complete occlusion, missed detections, exits, and re-entry. |
| `tests/test_multi_smoke.py` | **M2:** 6 checkpoint-free smoke tests covering `StreamingFrameStore` LRU eviction & dynamic stream length, `FrameSource` JPEG/video slicing, `MultiPersonSAMRunner` 0-init/arrival/exit/re-entry & single-pass feature sharing, `remove_object` before `add_new_mask` with `cached_features` restore, `MultiFrameOutput` + `plot_multi_tracking` artifacts (including `confidence=None` and 16-bit overlap resolution), and `track-multi` CLI execution. |
| `tests/test_mots_and_metrics.py` | **M3:** 7 tests covering COCO RLE round-trip, exact RLE vs 16-bit PNG parity on `0005` and splits, perfect/empty/gap/IDSW/delay metrics, `10000` ignore-region filtering, box fallback, zero-denominator edge cases, and `--multi` vs single-person CLI compatibility. |
| `tests/test_finetune_smoke.py` | **M4:** 5 checkpoint-free tests covering `src.tune` config merging/selection, cached coordinate search, ignore-mask & visibility-gated `compute_step_loss`, `image_encoder` freeze + `weights_only=True` checkpoint reload, and `compare_models` deduplication. |
| `tests/test_acceptance_multi.py` | **M5:** 6 black-box acceptance cases across 4 test functions verifying end-to-end `track-multi` + `evaluate --multi`, MP4 video file input, single-person `A`/`B`/`C` CLI compatibility, and read-only MOTS `0005` evaluation. |
| `tests/test_review_regressions.py` | **Review audit:** 11 regression tests covering mask-first duplicate suppression, missing-appearance score renormalization, `last_motion_frame` velocity `dt` & SAM-only overlap guard, `default_fps` validation & video FPS preservation, `_prune_memory` prompt/tracking cleanup, `clean_run_directory` & output guards, `--preview` / `--input-fps` CLI behavior, ignored-GT & duplicate-row evaluator guards, `.jpeg` parity, `TEST_SEQS` leakage guards, `scipy` dependency, and non-1-based window stems. |
| `docs/architecture.md`, `docs/methodology.md`, `docs/limitations.md`, `docs/research_log.md`, `docs/dataset_setup.md` | Pipeline, methodology, limitations, research decisions, and verified dataset setup/splits. |
| `PROGRESS.md`, `STATUS.md`, `COMPLETED.md`, `REMAINING.md` | Milestone record, project status, completed checklist, and remaining work. |

The existing `README.md` was expanded with Windows, WSL2 and Colab installation and usage. The checkout and Git history had no `detect_person.py`, so the project adds a new detector adapter. The existing staged `yolov8n.pt` was excluded from all project commits.

## Algorithms

- **Single-person baselines (`A`, `B`, `C`)**: A extracts ResNet-18 appearance from a tight first-frame rectangle and subsequent YOLO boxes. B applies mask-based background suppression before the same 512-dimensional embedding transform. Both divide the dot product by the product of the L2 norms and reject low scores, ties, close runners-up, and implausible short-term displacement. C propagates the confirmed first-frame mask through native SAM 2.1.
- **Multi-person association & lifecycle (`M1`, `src/multi_association.py`, `src/multi_tracker.py`)**: Two-stage 1-to-1 Hungarian cascade. Stage 1 matches active `TRACKED`/`OCCLUDED` tracks to frame detections using weighted Mask/Box IoU (`w_iou=0.45`), max(EMA, anchor) cosine appearance (`w_app=0.35`), and alpha-beta Gaussian motion consistency (`w_motion=0.20`) with continuity and IoU/appearance gates. EMA updates freeze when `box_iou >= occlusion_overlap_thresh` (`0.20`) to prevent corruption during partial overlap. Stage 2 matches `LOST` tracks and archived `ExitedTrackGallery` entries against remaining detections using `reid_threshold=0.78` and `ambiguity_margin=0.05`. Unmatched active tracks handle border exits (`exit_border_px=15` for `exit_border_frames=3`), SAM-only propagation (`sam_only_patience=3`), occlusion retention (`occlusion_patience=15`, suppressing drifted masks), `LOST` retention (`lost_after=3` up to `max_lost_frames=30`), and `EXITED` archiving. Remaining non-duplicate detections pass through `TentativeTrack` confirmation (`confirm_frames=2` or `confirm_high_conf=0.55`).
- **Bounded-RAM SAM 2.1 multi-person propagation & output (`M2`, `src/multi_sam.py`, `src/tracking_output.py`, `src/main.py`)**: `StreamingFrameStore` replaces full-sequence frame preloading with an `OrderedDict` LRU cache (`frame_cache_size >= 2`, default `4`, ~48 MiB at `1024x1024`) and supports dynamic `num_frames` on sequential streams as well as transparent reload for seekable JPEG directories. `MultiPersonSAMRunner` loads one `SAM2VideoPredictor` (`apply_postprocessing=False`) wrapped by `SAM2ImagePredictor`, propagates active objects via `propagate_in_video(..., start_frame_idx=t, max_frame_num_to_track=0)`, shares the single cached Hiera backbone feature pass across `SAM2ImagePredictor` box prompts, executes `to_remove` before `to_register`/`to_reseed` (snapshotting/restoring `cached_features[t]` when removing the final active object triggers `reset_state`), and prunes `non_cond_frame_outputs` older than `t - sam_history_window` (`20`) and `cached_features` older than `t`. `MultiFrameOutput` writes `annotated.mp4`, 17-column `tracking.csv`, `tracking.json` (preserving 0-track frame timings), 16-bit overlap-resolved `masks/{t:06d}.png`, and 3-panel `tracking.png`.
- **MOTSChallenge adapter & evaluation (`M3`, `src/mots_dataset.py`, `src/metrics_multi.py`)**: Decodes 16-bit PNGs and pure-Python COCO RLEs for `class 2` (`2000 + inst_id`) pedestrians and `10000` (`class 10`) ignore regions. Evaluation runs per-frame 1-to-1 Hungarian matching (`mask_iou >= iou_threshold`, or `box_iou_fallback` if masks are absent), excludes `ignore_mask` pixels from IoU, filters unmatched predictions with `> 0.50` ignore overlap, and computes Mask/Box IoU, Precision/Recall/F1, IDF1/IDP/IDR, HOTA/DetA/AssA, IDSW, New-Person Detection Delay, and FPS.
- **Association tuning & CPU-feasible SAM 2.1 Tiny fine-tuning (`M4`, `src/tune.py`, `src/finetune.py`)**: `src.tune` caches train-clip detections/SAM masks/ResNet-18 embeddings once at `yolo_confidence=0.15`, performs 2-pass coordinate search over detector confidence, confirmation, weights, association threshold, re-ID, duplicate IoU, and SAM-only patience, then runs full end-to-end validation on `0009` selecting on `(HOTA, IDF1, mean_mask_iou)`. `src.finetune` freezes `image_encoder` and trains `sam_mask_decoder`, `memory_attention`, `memory_encoder`, `obj_ptr_proj`, `obj_ptr_tpos_proj`, `no_obj_embed_spatial`, and `no_obj_ptr` (`11,736,165` / `38,962,498` parameters) on `K`-frame MOTS windows (`AdamW`, `lr=2e-5`, `weight_decay=1e-4`, ignore-masked BCE+Dice mask loss gated on visibility + `0.25 * object_score_bce`) and executes the 3-way evaluation on `0009` and held-out `0011` (deduplicating identical config/checkpoint pairs).

## Run

```powershell
# Single-person baselines & inspection
.\.venv\Scripts\python.exe -m src.main inspect data\raw\clip.mp4 --verify
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline B --point 320,180,1 --output results\b --save-masks
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline A --init-mask results\b\first_mask.png --output results\a
.\.venv\Scripts\python.exe -m src.main track data\raw\clip.mp4 --baseline C --init-mask results\b\first_mask.png --output results\c --save-masks
.\.venv\Scripts\python.exe -m src.evaluate results\b data\raw\truth.csv

# Continuous multi-person tracking (M2) & MOTSChallenge evaluation (M3)
.\.venv\Scripts\python.exe -m src.main track-multi data\raw\MOTSChallenge\train\images\0005 --start-frame 0 --max-frames 10 --output results\smoke_m2 --save-masks
.\.venv\Scripts\python.exe -m src.evaluate results\smoke_m2 data\raw\MOTSChallenge\train\instances_txt\0005.txt --multi --seq 0005 --start-frame 0 --max-frames 10 --iou-threshold 0.5

# Association tuning (M4) & SAM 2.1 Tiny fine-tuning + 3-way comparison (M4)
.\.venv\Scripts\python.exe -m src.tune --config configs\default.yaml --mots-root data\raw\MOTSChallenge --train-clips "0005:0:30,0005:100:30,0002:0:20" --val-seq 0009 --val-start-frame 0 --val-max-frames 30 --top-k 3 --device cpu --output results\tuning
.\.venv\Scripts\python.exe -m src.finetune --config configs\default.yaml --tuned-config results\tuning\best_config.yaml --mots-root data\raw\MOTSChallenge --epochs 2 --window-len 4 --max-instances 2 --train-windows-0005 6 --train-windows-0002 2 --val-windows-0009 3 --eval-start-frame 0 --eval-max-frames 30 --device cpu

# Checkpoint-free unit, integration & acceptance test suite
.\.venv\Scripts\python.exe -m pytest -q
```

## Verification

- **Current Environment & Hardware**: Windows CPU-only (`Windows-10-10.0.26300-SP0`, `Intel64 Family 6 Model 186 Stepping 2`, `Python 3.10.11`, `torch==2.5.1+cpu`, `cuda_available=False`, `torchvision==0.20.1+cpu`, `ultralytics==8.3.95`, `scipy==1.15.3`, `pandas==2.2.3`, `opencv-python==4.11.0`, `12` CPU threads, `15.68 GiB` total RAM).
- **Automated Test Suite (`Baseline + M1–M5 + Review Audit`)**: `.\.venv\Scripts\python.exe -m pytest -q` passed **`58 passed, 14 warnings`** (`47` original + `11` regression tests in `tests/test_review_regressions.py`).
- **Code Review, `yolo_image_size: 1280` Recall Fix & Fine-Tuned Inference (21 December 2026)**:
  - Raised `yolo_image_size` from `640` to `1280` in `configs/default.yaml` and `results/tuning/best_config.yaml` after train/val ablation (`0005`: F1 `0.6789 -> 0.7305`, `0002`: F1 `0.6024 -> 0.8089`, `0009`: F1 `0.8051 -> 0.9505`, FP `79 -> 12` at `conf=0.25`; YOLO CPU latency `+87 ms/frame` at `1080p`).
  - `0009` validation end-to-end (`results/review_1280/0009_finetuned_1280`, fine-tuned SAM 2.1 Tiny, `1280px`): `HOTA=0.8324` (`DetA=0.7874`, `AssA=0.8912`), `IDF1=0.9507`, `MaskIoU=0.8677`, `BoxIoU=0.9201`, `Prec=0.9417`, `Rec=0.9700`, `F1=0.9557`, `IDSW=1`, `Delay=4.0`, `FPS=0.0445` (`22.48 s/frame`).
  - `0011` held-out end-to-end (`results/review_1280/0011_finetuned_1280`, fine-tuned SAM 2.1 Tiny, `1280px`): **`Rec=0.8262`** (`+17.9 pp` vs `0.6474`, FN `140 -> 69`), `Prec=0.9647`, `F1=0.8901`, `IDF1=0.8820`, `HOTA=0.7600` (`DetA=0.7072`, `AssA=0.8247`), `MaskIoU=0.8750`, `BoxIoU=0.8609`, `IDSW=3`, `Delay=4.0` (`2` undetected), `FPS=0.0291` (`34.40 s/frame`).
- **M4 Tuning (`src.tune`, `results/tuning/tuning_results.json`)**:
  - Cached train clips (`0005` `[0:30]`, `0005` `[100:130]`, `0002` `[0:20]`, `cache_time_s = 230.32s`): `default` scored `HOTA=0.5754, IDF1=0.6300, MaskIoU=0.8391, Prec=0.8072, Rec=0.5392, IDSW=3`; top train candidate (`candidate_1`: `yolo_confidence=0.20, sam_only_patience=2`) scored `HOTA=0.5857, IDF1=0.6455, MaskIoU=0.8337, Prec=0.8249, Rec=0.5669, IDSW=6`.
  - End-to-end validation on `0009` `[0:30]` (`7` GT tracks, `200` GT instances): `pretrained_default` achieved `HOTA=0.7358, IDF1=0.8636, MaskIoU=0.8549, Prec=0.8042, Rec=0.9650, IDSW=4` (`723.24s`), beating `candidate_1`/`candidate_2`/`candidate_3` (`HOTA=0.6995, IDF1=0.8109, MaskIoU=0.8514, Prec=0.8075, Rec=0.9650, IDSW=5`). `results/tuning/best_config.yaml` therefore selected `pretrained_default` (`configs/default.yaml`).
- **M4 SAM 2.1 Tiny Fine-Tuning (`src.finetune`, `results/finetune/finetune_history.json`)**:
  - Trained `11,736,165` / `38,962,498` parameters (`image_encoder` frozen) with `AdamW(lr=2e-5, weight_decay=1e-4)`, `epochs=2`, `window_len=4`, `max_instances=2` across 8 train windows (`6` from `0005` across `0..723`, `2` from `0002`) and 3 validation windows (`0009`).
  - Validation loss on `0009`: Epoch 0 (pretrained) `val_loss=0.0682` (`obj=0.0792, bce=0.0034, dice=0.0504`) -> Epoch 1 `val_loss=0.0659` (`368.7s`) -> Epoch 2 `val_loss=0.0629` (`obj=0.0645, bce=0.0039, dice=0.0484`, `349.5s`). Total time `807.0s`. Saved `models/sam2.1_hiera_tiny_mots_finetuned.pt` (verified `weights_only=True` reload).
- **M4 3-Way End-to-End Comparison (`results/comparison/comparison_summary.json`, `eval_start_frame=0, eval_max_frames=30, iou_threshold=0.5`)**:
  - Because `results/tuning/best_config.yaml` selected `configs/default.yaml`, `compare_models` deduplicated `pretrained_tuned` to `pretrained_default` (`"identical_to": "pretrained_default"`), while `results/tuning/tuning_results.json` records the non-default `candidate_1` (`yolo_confidence=0.20, sam_only_patience=2`) validation run on `0009`.
  - `0009` validation (`0..29`, `7` GT tracks, `200` instances, `1920x1080`): `pretrained_default`/`pretrained_tuned` `HOTA=0.7358, IDF1=0.8636, MaskIoU=0.8549, BoxIoU=0.9158, Prec=0.8042, Rec=0.9650, F1=0.8773, IDSW=4, Delay=5.0, FPS=0.0414 (24.14 s/frame, 738.0s wall)` vs `finetuned_tuned` `HOTA=0.7447, IDF1=0.8721, MaskIoU=0.8539, BoxIoU=0.9167, Prec=0.8109, Rec=0.9650, F1=0.8813, IDSW=2, Delay=5.0, FPS=0.0405 (24.67 s/frame, 749.6s wall)`.
  - `0011` held-out test (`0..29`, `17` GT tracks, `397` instances, `1920x1080`): `pretrained_default`/`pretrained_tuned` `HOTA=0.7018, IDF1=0.7817, MaskIoU=0.8875, BoxIoU=0.8692, Prec=0.9961, Rec=0.6474, F1=0.7847, IDSW=0, Delay=3.0 (2 undetected), FPS=0.0394 (25.37 s/frame, 772.7s wall)` vs `finetuned_tuned` `HOTA=0.7024, IDF1=0.7817, MaskIoU=0.8875, BoxIoU=0.8685, Prec=0.9961, Rec=0.6474, F1=0.7847, IDSW=0, Delay=3.0 (2 undetected), FPS=0.0377 (26.52 s/frame, 808.7s wall)`.
- **Real-Checkpoint CPU Smoke Run on MOTSChallenge `0005` (`frames 0..9`, `results/smoke_m2`, Git-ignored)**: `mean_mask_iou = 0.8461`, `mean_box_iou = 0.9008`, `detection_precision = 1.0000`, `detection_recall = 0.5125`, `detection_f1 = 0.6777`, `idf1 = 0.6777`, `hota = 0.6110`, `idsw = 0`, `processing_fps = 0.0812` (`12.3223 s/frame`).
- **M3 RLE vs 16-bit PNG Exactness & MOTSChallenge Dataset Validation**: `0` pixel mismatches across `431` class-2 pedestrian instances on `0005` frames and across all `2,862` JPEGs, `2,862` 16-bit PNG masks, `228` tracks, and `4` `instances_txt/*.txt` files. See [dataset setup](docs/dataset_setup.md).

## Pending experiments and limitations

- **Remaining Blockers (0%)**: None. All single-person baselines and multi-person Milestones M1–M5 are complete and verified.
- **Unresolved Research & Runtime Limitations**:
  - **CPU-only throughput & short-clip scope**: Because `cuda_available=False` locally, tuning, fine-tuning (`epochs=2, window_len=4, max_instances=2`), and 3-way comparisons ran on 30-frame clips at `0.0377–0.0414` FPS (`~24.1–26.5 s/frame` on `1920x1080`). Full-sequence (`525`/`900`-frame) and GPU runs remain unexercised locally.
  - **Detector recall bottleneck (`YOLOv8n`)**: On crowded held-out `0011`, precision is `0.9961` and `IDSW=0`, but recall is `0.6474` (`140` FN, `2` undetected new GT tracks) because small/occluded pedestrians are missed by `yolov8n.pt` at `640`px inference size.
  - **Generalization & unexercised paths**: Coordinate-tuned association (`candidate_1`) improved cached train clips (`0005`/`0002`) but dropped `0009` validation `HOTA` (`0.6995` vs `0.7358`), showing short-clip tuning sensitivity; GUI clicking, CUDA, WSL2, and Colab paths were not run locally. See [docs/limitations.md](docs/limitations.md).
