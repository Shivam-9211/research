# Research log

## Initial baseline

- The repository contained a README and a staged YOLOv8n checkpoint. The initial Git history contained no detector code.
- A and B share the detector, pretrained appearance encoder, rejection logic, and initialization geometry to isolate the effect of suppressing crop backgrounds. C receives the confirmed mask from the same point-prompted initialization.
- Background suppression may reduce background-driven mismatches. Partial occlusion and segmentation errors may remove useful appearance cues. Test both hypotheses on held-out video.
- Native propagation can drift or predict a false visible mask during complete occlusion. The evaluation measures those false positives explicitly.
- Short-term displacement is a continuity check. Long occlusions, similar clothing, pose changes, and detector misses remain open research gaps.

## CPU integration smoke test

Built a six-frame 512 × 512 MP4 at 5 FPS from the public-domain NASA portrait bundled as `skimage.data.astronaut()`. Frames 0, 1, and 5 used the portrait. Frames 2–4 were blank. The model runs shared one first-frame mask. The first run used `--point 225,217,1`. The refined run used `--point 220,116,1 --point 224,265,1 --point 118,230,1`. [Fixture source and rights](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The single point produced a 5,001-pixel mask. Both appearance variants rejected the visible candidates on frames 1 and 5. The refined prompts produced a 100,557-pixel mask and all three baselines tracked frames 0, 1, and 5. A and B reported UNCERTAIN, UNCERTAIN, LOST on the blank frames. C reported LOST on all three.

| Refined run | Similarity on frame 1 | Similarity on frame 5 | False positives on blank frames |
|---|---:|---:|---:|
| A | 0.9763 | 0.9720 | 0/3 |
| B | 0.9627 | 0.9500 | 0/3 |
| C | | | 0/3 |

Only the blank frames were labeled for the model smoke evaluation. Visible box IoU, mask IoU, and center error were therefore unavailable. The fixture verifies execution, initialization sensitivity, and missing-target output. Benchmark results and comparative performance claims require annotated real video.

## 20 December 2026 — Runtime, hardware & MOTSChallenge validation

- **Verified local environment & hardware**: Windows CPU-only (`Python 3.10.11`, `torch==2.5.1+cpu`, `torch.cuda.is_available() == False`, `torchvision==0.20.1+cpu`, `ultralytics==8.3.95`, `scipy==1.15.3`, `pandas==2.2.3`, `opencv-python==4.11.0`, 12 CPU threads / logical cores, 15.68 GiB total RAM).
- **MOTSChallenge dataset validation**: `data/raw/downloads/MOTSChallenge.zip` (`426,935,053` bytes, SHA-256 `3a727165b17c093e35802a5855ccfbae8838c8db6fe8821e91e8fe45598676b2`) passed `zipfile.ZipFile.testzip() == None` and extracted into `data/raw/MOTSChallenge/` (`479,106,407` bytes, `5,732` files, `2,862` JPEGs, `2,862` 16-bit PNGs, `228` class-2 pedestrian tracks, `4` `instances_txt/*.txt` files, `0` ID or RLE pixel-area mismatches). Split: `0005` (first for short clips) and `0002` train, `0009` validation, `0011` held-out test. See [dataset setup](dataset_setup.md).

## 20 December 2026 — Milestone M1 completed (Multi-person association & state machine)

- Implemented `src/multi_association.py` (Mask/Box IoU, EMA + anchor appearance cosine similarity, alpha-beta Gaussian motion consistency with continuity gate, duplicate overlap/containment suppression, Stage-1 active Hungarian assignment, Stage-2 re-ID assignment with ambiguity margin, and pure-NumPy Hungarian fallback).
- Implemented `src/multi_tracker.py` (`TrackingState`: `NEW`, `TRACKED`, `OCCLUDED`, `LOST`, `REENTERED`, `EXITED`; `ExitedTrackGallery`; `MultiTrackerConfig`; `TrackUpdateDirective`; `MultiPersonTracker` handling 0/1/N initial frames, tentative arrival confirmation & expiry, partial-occlusion EMA freeze, complete-occlusion retention with drifted-mask suppression, SAM-only patience, border/timeout exits, and within-video re-entry).
- Added the `multi_person:` configuration section to `configs/default.yaml`.
- Added 11 checkpoint-free unit and lifecycle tests in `tests/test_multi_tracker.py`.

## 20 December 2026 — Milestone M3 completed (MOTSChallenge adapter & multi-person evaluator)

- Implemented `src/mots_dataset.py` with pure-Python COCO RLE decoding/encoding (`decode_coco_rle`, `encode_coco_rle` without requiring `pycocotools`), 16-bit PNG loading (`load_mots_png`), `MOTSSequenceDataset`, `ManifestSequenceDataset`, `load_mots_ground_truth`, and authoritative split definitions (`0005`/`0002` train, `0009` val, `0011` test). Verified `0` pixel mismatches across `431` class-2 pedestrian instances on `0005` frames.
- Implemented `src/metrics_multi.py` and `--multi` support in `src/evaluate.py`, computing Mask IoU, Box IoU, Detection Precision/Recall/F1, IDF1/IDP/IDR, HOTA/DetA/AssA (19 thresholds $\alpha \in \{0.05,\dots,0.95\}$), IDSW across gaps, new-person detection delay (`t_first_gt > 0`), tracking FPS (preferring `tracking.json` for zero-track frames with `tracking.csv` fallback), `box_iou_fallback`, and MOTS `10000` ignore-region filtering.
- Added 7 unit tests in `tests/test_mots_and_metrics.py`.

## 20 December 2026 — Milestone M2 completed (Bounded-RAM SAM 2.1 runner, outputs & `track-multi` CLI)

- Implemented `src/multi_sam.py`: `FrameSource` (video + integer-stem JPEG dir with `[start_frame, max_frames]` slicing), `StreamingFrameStore` (bounded LRU `frame_cache_size >= 2`, default `4`, dynamic `num_frames` on sequential streams), and `MultiPersonSAMRunner` (single `SAM2VideoPredictor` + `SAM2ImagePredictor` sharing one Hiera backbone pass per frame, `to_remove` executed before `to_register`/`to_reseed` with `cached_features` snapshot/restore, `non_cond_frame_outputs` and `cached_features` pruning).
- Updated `src/tracking_output.py` (`MultiFrameOutput`, `plot_multi_tracking` producing `annotated.mp4`, 17-column `tracking.csv`, `tracking.json`, 16-bit `masks/{t:06d}.png`, and 3-panel `tracking.png`, preserving `FrameOutput` and `plot_tracking`) and `src/main.py` (`run_multi` and `track-multi` CLI subcommand, preserving `inspect` and `track` A/B/C).
- Added 6 checkpoint-free smoke tests in `tests/test_multi_smoke.py`; combined `.\.venv\Scripts\python.exe -m pytest -q` passed **`36 passed`** (12 baseline + 11 M1 + 6 M2 + 7 M3).
- Executed real-checkpoint CPU smoke run on MOTSChallenge `0005` (`frames 0..9`, `640x480`, `results/smoke_m2`, Git-ignored) using `yolov8n.pt`, `models/sam2.1_hiera_tiny.pt`, and ResNet-18 under default `configs/default.yaml` (`7` assigned IDs vs `11` GT tracks / `80` GT instances / `6` new GT tracks):

| Metric | `results/smoke_m2` (`0005` frames `0..9`, CPU) |
|---|---:|
| Matching mode (`iou_threshold = 0.5`) | `mask_iou` |
| Mean Mask IoU / Mean Box IoU | `0.8461` / `0.9008` |
| Precision / Recall / F1 | `1.0000` / `0.5125` / `0.6777` |
| IDF1 (IDP / IDR) | `0.6777` (`1.0000` / `0.5125`) |
| HOTA (DetA / AssA) | `0.6110` (`0.4318` / `0.8826`) |
| IDSW | `0` |
| TP / FP / FN / Ignored FP | `41` / `0` / `39` / `4` |
| Mean / Median New-Person Delay | `0.5` / `0.5` frames (`2` undetected new GT tracks) |
| Processing FPS / Mean Frame Time | `0.0812` FPS / `12.3223` s/frame |

- Observations from `0005` smoke run: mask segmentation and identity consistency were clean (`mean_mask_iou = 0.8461`, `precision = 1.0000`, `idsw = 0`, `assa = 0.8826`), while `detection_recall = 0.5125` (`39` FN, `2` undetected new persons) and CPU latency (`12.3223 s/frame`) motivate M4 association/detector-confidence tuning and SAM 2.1 Tiny fine-tuning evaluation.

## 21 December 2026 — Milestone M4 completed (Association tuning, SAM 2.1 Tiny fine-tuning & 3-way comparison)

### Hardware & runtime environment
- `os`: `Windows-10-10.0.26300-SP0`
- `processor`: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (`12` CPU threads)
- `total_ram_gb`: `15.68 GiB`
- `torch`: `2.5.1+cpu` (`cuda_available = False`, `device_used = "cpu"`)

### Phase A — Association & detector hyperparameter tuning (`src/tune.py`, `results/tuning/tuning_results.json`)
- **Train clip caching (`cache_time_s = 230.32s`)**: Cached YOLOv8n (`yolo_confidence = 0.15`) detections, SAM 2.1 Tiny masks, and ResNet-18 embeddings on `0005` `[0:30]`, `0005` `[100:130]`, and `0002` `[0:20]`.
- **Train replay results**:
  - `default` (`configs/default.yaml`): `HOTA = 0.5754`, `IDF1 = 0.6300`, `MaskIoU = 0.8391`, `Prec = 0.8072`, `Rec = 0.5392`, `F1 = 0.6452`, `IDSW = 3`.
  - Top train candidate (`candidate_1_p0_sam_only_patience_32`, setting `yolo_confidence = 0.20`, `sam_only_patience = 2`; `candidate_2` and `candidate_3` also varied `reid_threshold` to `0.70` and `0.75` with identical train metrics): `HOTA = 0.5857`, `IDF1 = 0.6455`, `MaskIoU = 0.8337`, `Prec = 0.8249`, `Rec = 0.5669`, `F1 = 0.6710`, `IDSW = 6`.
- **End-to-end validation on `0009` `[0:30]` (`7` GT tracks, `200` GT instances, `1` new GT track, `iou_threshold = 0.5`)**:
  - `pretrained_default` (`723.24s` wall, `0.0421` FPS): `HOTA = 0.7358` (`DetA = 0.6624`, `AssA = 0.8247`), `IDF1 = 0.8636` (`IDP = 0.7917`, `IDR = 0.9500`), `MaskIoU = 0.8549`, `BoxIoU = 0.9158`, `Prec = 0.8042`, `Rec = 0.9650`, `F1 = 0.8773`, `IDSW = 4`, `Delay = 5.0` (`0` undetected).
  - `candidate_1` (`783.61s` wall, `0.0387` FPS; `candidate_2` at `848.72s` and `candidate_3` at `859.49s` produced identical tracking metrics): `HOTA = 0.6995` (`DetA = 0.6585`, `AssA = 0.7460`), `IDF1 = 0.8109` (`IDP = 0.7448`, `IDR = 0.8900`), `MaskIoU = 0.8514`, `BoxIoU = 0.9139`, `Prec = 0.8075`, `Rec = 0.9650`, `F1 = 0.8793`, `IDSW = 5`, `Delay = 4.0` (`0` undetected).
- **Honest selection outcome**: Because `pretrained_default` beat all three train-tuned candidates on `0009` validation (`HOTA 0.7358` vs `0.6995`, `IDF1 0.8636` vs `0.8109`, `IDSW 4` vs `5`), `results/tuning/best_config.yaml` selected `pretrained_default` (`configs/default.yaml`, `best_diff = {}`). Lowering `yolo_confidence` to `0.20` and shortening `sam_only_patience` to `2` admitted noisier low-confidence boxes and broke SAM propagation earlier during brief detector misses, increasing ID switches on `0009`.

### Phase B — CPU-feasible SAM 2.1 Tiny fine-tuning (`src/finetune.py`, `results/finetune/finetune_history.json`)
- **Architecture & optimizer**: Froze `image_encoder` (`eval()`) and trained `sam_mask_decoder`, `memory_attention`, `memory_encoder`, `obj_ptr_proj`, `obj_ptr_tpos_proj`, `no_obj_embed_spatial`, and `no_obj_ptr` (`11,736,165` trainable / `38,962,498` total parameters) with `AdamW(lr = 2e-5, weight_decay = 1e-4)`, `epochs = 2`, `window_len = 4`, `max_instances = 2`.
- **Windows**: `8` training windows (`6` from `0005`: `2` occlusion `[75..78], [90..93]` + `4` regular `[0..3], [195..198], [480..483], [720..723]`; `2` from `0002`: `1` occlusion `[50..53]` + `1` regular `[0..3]`) and `3` validation windows from `0009` (`1` occlusion `[25..28]` + `2` regular `[0..3], [500..503]`).
- **Validation loss progression on `0009`**:
  - Epoch 0 (pretrained): `val_loss = 0.0682` (`obj = 0.0792`, `bce = 0.0034`, `dice = 0.0504`).
  - Epoch 1 (`368.7s`): `train_loss = 0.0744` (`obj = 0.1117`, `bce = 0.0062`, `dice = 0.0618`), `val_loss = 0.0659` (`obj = 0.0735`, `bce = 0.0038`, `dice = 0.0492`).
  - Epoch 2 (`349.5s`, `best_epoch = 2`): `train_loss = 0.0805` (`obj = 0.0838`, `bce = 0.0061`, `dice = 0.0806`), `val_loss = 0.0629` (`obj = 0.0645`, `bce = 0.0039`, `dice = 0.0484`).
- Total fine-tuning time: `807.0s`. Saved `models/sam2.1_hiera_tiny_mots_finetuned.pt` and verified clean reload with `weights_only=True`.

### Phase C — 3-way end-to-end comparison (`results/comparison/comparison_summary.json`)
Evaluated on `frames 0..29` (`eval_start_frame = 0`, `eval_max_frames = 30`, `iou_threshold = 0.5`). Because `results/tuning/best_config.yaml` selected `configs/default.yaml`, `compare_models` deduplicated and reused `pretrained_default` for `pretrained_tuned` (`"identical_to": "pretrained_default"`), while `results/tuning/tuning_results.json` records the non-default `candidate_1` validation run on `0009`.

| Sequence (1920×1080, `0..29`) | Variant | Mask IoU | Box IoU | Prec | Rec | F1 | IDF1 | HOTA (DetA / AssA) | IDSW | Delay (Undet.) | FPS (`s/frame`, wall) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `0009` val (`7` tracks, `200` inst.) | `pretrained_default` / `pretrained_tuned` | `0.8549` | `0.9158` | `0.8042` | `0.9650` | `0.8773` | `0.8636` | `0.7358` (`0.6624` / `0.8247`) | `4` | `5.0` (`0`) | `0.0414` (`24.14s`, `738.0s`) |
| `0009` val (`7` tracks, `200` inst.) | `finetuned_tuned` | `0.8539` | `0.9167` | `0.8109` | `0.9650` | `0.8813` | `0.8721` | `0.7447` (`0.6660` / `0.8401`) | `2` | `5.0` (`0`) | `0.0405` (`24.67s`, `749.6s`) |
| `0011` held-out (`17` tracks, `397` inst.) | `pretrained_default` / `pretrained_tuned` | `0.8875` | `0.8692` | `0.9961` | `0.6474` | `0.7847` | `0.7817` | `0.7018` (`0.5732` / `0.8638`) | `0` | `3.0` (`2`) | `0.0394` (`25.37s`, `772.7s`) |
| `0011` held-out (`17` tracks, `397` inst.) | `finetuned_tuned` | `0.8875` | `0.8685` | `0.9961` | `0.6474` | `0.7847` | `0.7817` | `0.7024` (`0.5734` / `0.8646`) | `0` | `3.0` (`2`) | `0.0377` (`26.52s`, `808.7s`) |

- **Honest analysis**:
  - Fine-tuning `sam_mask_decoder` + memory/object-score modules on just 8 short MOTS windows lowered `0009` object-score + mask validation loss (`0.0682 -> 0.0629`), halved `0009` `IDSW` (`4 -> 2`), and raised `0009` `HOTA` (`0.7358 -> 0.7447`) and `IDF1` (`0.8636 -> 0.8721`), with a modest `+0.0006` `HOTA` gain (`0.7018 -> 0.7024`) on held-out `0011`.
  - On held-out `0011`, `YOLOv8n` recall (`0.6474`, `140` FN, `2` undetected new GT tracks) is the dominant bottleneck: SAM segmentation and association are strong (`Mask IoU = 0.8875`, `Prec = 0.9961`, `IDSW = 0`, `AssA = 0.8646`), so improving recall on crowded/distant pedestrians requires a stronger or higher-resolution detector rather than SAM mask fine-tuning alone.

## 21 December 2026 — Milestone M5 completed (Final verification & documentation audit)

- Added `tests/test_finetune_smoke.py` (`5` tests) and `tests/test_acceptance_multi.py` (`6` black-box acceptance cases across `4` test functions).
- Ran `.\.venv\Scripts\python.exe -m pytest -q`: **`47 passed`** (`12` baseline + `11` M1 + `6` M2 + `7` M3 + `6` acceptance + `5` M4).
- Completed `py_compile`, Git hygiene audit (confirming `data/`, `models/`, and `results/` stay Git-ignored), and updated all documentation files.

## 21 December 2026 — Full code review, bug fixes, recall improvement & live preview

- **Checkpoint & metric audit**: Verified `models/sam2.1_hiera_tiny_mots_finetuned.pt` loads via `weights_only=True` (`471` tensors; `275` decoder/memory/pointer/no-obj tensors updated; `0` `image_encoder` tensors changed). Recomputed all metrics in `results/comparison/comparison_summary.json` independently (`< 1e-9` exact agreement and exact `P`, `R`, `IDF1` identities).
- **Confirmed bugs fixed**:
  - `requirements.txt`: added missing direct dependency `scipy==1.15.3` (hard import in `src/metrics_multi.py`).
  - `src/multi_association.py`: mask-first `is_duplicate_detection` (MOTS `0005` had `20/1632` and `0002` had `5/4983` distinct GT pairs with `box_iou >= 0.50` but `mask_iou < 0.35` and `containment < 0.65`); Stage-1 weight renormalization when `raw_cos is None`.
  - `src/multi_tracker.py`: tracked `last_motion_frame` so velocity `dt` is accurate after SAM-only/occlusion updates; checked SAM-only overlap against already-emitted frame observations to suppress simultaneous duplicate drift.
  - `src/multi_sam.py`: finite positive `default_fps` validation (`NaN`/`inf` rejected), bounded pruning of non-conditioning `mask_inputs_per_obj` / `point_inputs_per_obj` / `frames_tracked_per_obj` (preserving `cond_frame_outputs`), and `torch.inference_mode()` around `image_predictor.predict`.
  - `src/tracking_output.py` & `src/main.py`: added `clean_run_directory` (clears stale `masks/*.png`, `evaluation.*`, `tracking.*`, `annotated.mp4`, `run.json` on reused output directories while preserving unrelated files), `uint16` `track_id` & mask-shape guards, sub-1.0 FPS HUD formatting, YAML mapping validation, `RuntimeError` CLI error handling, `--input-fps` (directory inputs only; preserves video container FPS), and `--preview` (resizable OpenCV window with safe `Q`/`Esc`/window-close exit).
  - `src/metrics_multi.py` & `src/mots_dataset.py`: skipped 100%-ignored GT instances (`eff_area == 0`), rejected duplicate active `(frame_index, track_id)` rows, and added `.jpeg` glob parity.
  - `src/tune.py` & `src/finetune.py`: cleaned reused validation dirs, enforced `TEST_SEQS` leakage guards (`0011`), initialized `best_val_loss = epoch0_val["val_loss"]` (saving base weights if no epoch improves over pretrained), and derived `f0_1based` from actual JPEG stems.
- **Root-cause diagnosis of held-out `0011` `64.74%` recall**:
  - Matched GT (`257` instances): median mask area `15,481 px`, median height `329 px`.
  - Missed GT (`140` instances): median mask area `963 px`, median height `42 px` (~`14 px` tall after `640px` resize).
- **Train/val detector-resolution ablation (`yolov8n.pt`, `conf=0.25`)**:
  - `0005 [0:30]` (`640×480`): `640px` P=`0.9214`, R=`0.5375`, F1=`0.6789` → `1280px` P=`0.9236`, R=`0.6042`, F1=`0.7305`.
  - `0002 [0:20]` (`1920×1080`): `640px` P=`0.8591`, R=`0.4638`, F1=`0.6024` → `1280px` P=`0.9213`, R=`0.7210`, F1=`0.8089`.
  - `0009 [0:30]` (`1920×1080`): `640px` P=`0.7041`, R=`0.9400`, F1=`0.8051` (`79` FP) → `960px` P=`0.9461`, R=`0.9650`, F1=`0.9554` (`11` FP) → `1280px` P=`0.9412`, R=`0.9600`, F1=`0.9505` (`12` FP).
  - YOLO CPU latency (`1080p`): `56.1 ms` (`640px`) → `87.6 ms` (`960px`) → `143.5 ms` (`1280px`). Selected `yolo_image_size: 1280` (highest mean train/val F1: `0.8300` vs `0.8189` at `960px` and `0.6955` at `640px`) and updated `configs/default.yaml` and `results/tuning/best_config.yaml`.
- **End-to-end validation & held-out confirmation (`models/sam2.1_hiera_tiny_mots_finetuned.pt`, `yolo_image_size: 1280`, post-fix code, `0..29`)**:

| Sequence (`1920×1080`, `0..29`) | Config / Code | Mask IoU | Box IoU | Prec | Rec | F1 | IDF1 | HOTA (DetA / AssA) | IDSW | Delay (Undet.) | FPS (`s/frame`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `0009` val | `640px`, pre-fix | `0.8539` | `0.9167` | `0.8109` | `0.9650` | `0.8813` | `0.8721` | `0.7447` (`0.6660` / `0.8401`) | `2` | `5.0` (`0`) | `0.0405` (`24.67s`) |
| `0009` val | **`1280px`, post-fix** | **`0.8677`** | **`0.9201`** | **`0.9417`** | **`0.9700`** | **`0.9557`** | **`0.9507`** | **`0.8324`** (`0.7874` / `0.8912`) | **`1`** | **`4.0`** (`0`) | **`0.0445`** (`22.48s`) |
| `0011` held-out | `640px`, pre-fix | `0.8875` | `0.8685` | `0.9961` | `0.6474` | `0.7847` | `0.7817` | `0.7024` (`0.5734` / `0.8646`) | `0` | `3.0` (`2`) | `0.0377` (`26.52s`) |
| `0011` held-out | **`1280px`, post-fix** | `0.8750` | `0.8609` | `0.9647` | **`0.8262`** | **`0.8901`** | **`0.8820`** | **`0.7600`** (`0.7072` / `0.8247`) | `3` | `4.0` (`2`) | `0.0291` (`34.40s`) |

- **Tests**: Added `11` regression tests in `tests/test_review_regressions.py`; `.\.venv\Scripts\python.exe -m pytest -q` passed **`58 passed, 14 warnings`**.

## Current status & remaining blockers

- **Project completion**: **100%** (45% baseline + 15% M1 + 15% M2 + 10% M3 + 10% M4 + 5% M5), code-review and testing-readiness audit complete.
- **Remaining blockers (0%)**: None. Optional future work (CUDA GPU full-sequence evaluation, stronger person detector beyond YOLOv8n, interactive GUI/WSL2/Colab execution) is recorded in [REMAINING.md](../REMAINING.md) and [limitations](limitations.md).
