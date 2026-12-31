# Project Progress

## Sealed tracking reviews and MOSEv2 Colab handoff

- Verified the 61 extent labels and 18 occlusion decisions against their sealed checkpoints, CSV exports, provenance and SHA-256 receipts. Extent labels yielded 19 whole persons, 11 partially visible persons, five isolated body parts, 25 non-persons and one unresolvable.
- Occlusion review used AI-assisted visual interpretation followed by human decisions. The export records four partial, four complete, two exit and re-entry, six annotation or mask errors, and two unclear. One sealed complete decision has an explicitly ambiguous note and is excluded from the seven-event confirmed subset.
- Exported 117 tracking-eligible instances across 93 videos after excluding the eight reserved evaluation videos. The 20 independent classification holdout videos remain excluded. Kept the earlier sealed category labels and new extent provenance separate.
- Prepared the Colab GPU notebook and RGB-only transfer for three diagnostic clips. The 20,407,182-byte ZIP contains 72 JPEGs and their hashes. Verified bundle extraction and tracker input order, passed 23 MOSEv2 and 53 tracker tests, and skipped the opt-in GPU test. Live GPU execution is pending.

See [verified reviews, derived manifests and Colab instructions](docs/MOSEV2_TRACKING_RESULTS.md).

## Multi-person extent and occlusion verification

- Froze the 43 eligible videos and all 248 annotated objects. Batch 1 has 10 videos and 61 objects. Nine objects across the full selection already have a sealed category label and still need a separate extent decision.
- Prepared separate SQLite-backed reviews for person extent and 18 sampled visibility events. The event review presents every consecutive annotated frame in the selected window. Read-only checks displayed real evidence in both interfaces and preserved the frozen plan and previous labels.
- Screened three 24-frame clips using RGB and indexed-mask overlays. Reserved eight other videos for future tracking evaluation. All 20 classification holdout videos are excluded. The Windows GPU preflight remains blocked by the CPU PyTorch installation and missing SAM dependencies and checkpoint.
- Passed 19 MOSEv2 tests and 52 tracker tests. The opt-in live GPU smoke test was skipped.

See [review commands, selection provenance and the GPU smoke plan](docs/MOSEV2_TRACKING_VERIFICATION.md).

## Sealed uncertainty batch and verified person-track inventory

- Verified all 100 blind batch labels against the sealed checkpoint and exported SHA-256. Frozen CLIP comparison found 9 TP, 35 TN, 33 FP, 12 FN and 11 unresolvable targets. The review recovered 12 missed person labels in 12 videos. Inspected two representative views of each of the 45 errors and 11 unresolvable cases.
- Combined the 179 corrected development, 120 confident audit, and 100 uncertainty labels in a separate 7,594-object manifest. It includes 98 confirmed persons, 285 confirmed non-persons, 16 unresolvable objects, 3,324 unverified high-confidence candidates and 3,871 unreviewed uncertain candidates. All 20 independent holdout videos are excluded.
- Read the indexed masks for 98 confirmed person tracks in 94 videos. Measured 6,906 visible track-frame observations, 188 internal visibility gaps and 21 partial area dips. Only three videos contain co-visible confirmed people. These are mask-based proxies and category labels. Human confirmation of occlusion events and screening for whole-person extent are pending.
- The verified subset supports initial pretrained smoke and integration experiments on screened clips. A robust multi-person or occlusion-recovery evaluation still needs wider sequence coverage and verified occlusion labels. No tracking experiment or training was started. Fifteen relevant tests passed.

See [sealed batch findings, track inventory and review strategy](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md).

## Finalized confident audit and first uncertainty batch, 30 December 2026

- Verified the sealed 120-target audit against the original sample, full-run predictions, human label provenance and existing exports. Counts were 119 resolved, one unresolvable, 57 TP, 60 TN, two FP and zero FN. Agreement was 98.32% observed and 99.50% weighted to the 3,444-target confident population.
- Inspected 12 saved views across the two errors and the unresolvable target. Both errors involved marble-like objects. The third target remains unresolvable near a distant sailboat. All three cases came from the predicted-person 0.85–0.90 band.
- Preserved the finalized audit and its exact exports in a local hash-verified snapshot. Initialized the first 100 uncertain targets in a separate blind checkpoint with five progress blocks. It contains 50 candidates from each predicted category and starts with zero human labels. Eleven focused tests passed, and a read-only Chrome check displayed four real views without changing either review store.

See [finalized audit findings](docs/mosev2-development/CONFIDENT_AUDIT_RESULTS.md) and [first batch review commands](docs/MOSEV2_QUALITY_REVIEW.md#open-the-blind-uncertainty-batch).

## Blind quality audit, 30 December 2026

- Verified the seven published full-run artifact hashes, the report hash at `2224a30`, and checkpoint coverage of 3,666 videos and 7,631 targets. The frozen 0.51 and 0.85 cutoffs, 179 corrected development labels, and 37 sealed holdout labels matched the stored records.
- Initialized the original 120-target confident sample from 115 videos in a separate SQLite audit store. The review order is randomized and kept across sessions. Reviewers can examine the stored views, resume, and correct labels until finalization. At setup the audit had 0 of 120 human labels.
- Prepared a ranked plan for 3,971 uncertain targets in 2,336 videos. It covers 1,345 predicted people and 2,626 predicted non-people. The first batch contains 50 from each category.
- Finalization reveals the model outputs and enables agreement, error, and population-weighted reports. Ten focused tests passed during setup. A read-only Chrome check displayed four real overlay/crop views. The completed human audit is recorded above.

See [audit and review commands](docs/MOSEV2_QUALITY_REVIEW.md) and [the full-run report](MOSEV2_FULL_RESULTS.md).

## Independent holdout and remaining training videos, 30 December 2026

- Matched all 37 sealed labels and their provenance against the checkpoint and copied the labels, holdout evaluation and frozen configuration into a local hash-verified snapshot. Verified 6 TP, 28 TN, 2 FP, 0 FN, 94.44% accuracy, 75.00% precision, 100.00% recall and 85.71% F1 on 36 resolved targets. One target was unresolvable.
- The observed recall covers six people, and both false positives came from one video. The 0.85 review rule flagged 24 of 37 targets and both errors.
- Completed checkpointed CPU classification for the 3,566 remaining training videos with the frozen 0.51 and 0.85 cutoffs. The verified full report records the complete manifests, training-scope export, 3,971-target review queue, and 120-target stratified audit. The training-scope export excludes all 20 holdout videos. [Full-run report](MOSEV2_FULL_RESULTS.md)

See [holdout findings](MOSEV2_PILOT_RESULTS.md#independent-calibrated-holdout-30-december-2026) and [full-run operating steps](docs/MOSEV2_PERSON_FILTER.md#process-the-remaining-training-videos).

## Calibrated production run, 30 December 2026

- Added `--person-threshold` and development-only reuse of saved frame scores. Both cutoffs and the development score source persist per run. Older baseline checkpoints retain their original storage and use a 0.50 person cutoff.
- Registered `calibrated` with cutoffs 0.51 and 0.85. Reused the saved frame scores for 179 targets across 80 development videos. The production evaluator reproduced 17 TP, 146 TN, nine FP, three FN, and 96 review flags. Baseline artifacts and human labels matched their original state after registration.
- Reopened the completed run and verified 80 checkpoint skips and stable output digests. Synthetic tests cover interrupted registration, persisted thresholds, and the blind holdout and score-source gates. Holdout scoring followed the development handoff.

See [production results](MOSEV2_PILOT_RESULTS.md#production-calibrated-run) and [holdout operating steps](docs/MOSEV2_PERSON_FILTER.md#blind-holdout-review-and-sealing).

## Corrected development review and threshold analysis, 30 December 2026

- The human reviewer replaced an initial pass that contained annotation errors with a complete re-review. The frozen local snapshot contains 179 corrected labels with provenance. The read-only audit verified 175 resolved targets, four unresolvable targets and the original baseline counts of 17 TP, 143 TN, 12 FP and three FN. The checkpoint and baseline artifacts matched their input digests.
- Audited the sampled views for all 15 baseline errors. Small or truncated masks, partial visibility, ambiguous crops and reduced scene context recur among the errors. All three missed people had large sampled masks.
- Selected a 0.51 person cutoff and a separate 0.85 review confidence cutoff from the stored development scores. Accuracy increased from 91.43% to 93.14%, precision from 58.62% to 65.38% and F1 from 69.39% to 73.91%. Recall remained 85.00%. The proposed review queue flags all 12 residual errors and takes 96 of 179 targets, up from 76.
- Saved the comparison, full threshold sweeps, performance graphs and per-target error analysis. Five focused MOSEv2 tests passed. Independent validation, human label agreement, and a measured review-time comparison remain open.

See [the corrected evaluation and evidence](MOSEV2_PILOT_RESULTS.md).

## MOSEv2 person-category preprocessing, 29 December 2026

- Verified all eight Windows download sizes and SHA-256 digests against the pinned release. Both extraction markers matched. The training and validation filename inventories were complete, and sampled RGB JPEGs and indexed masks decoded with matching dimensions.
- Prepared 100 pilot videos with 216 annotated targets. The frozen split contains 80 development videos with 179 targets and 20 blind holdout videos with 37 targets. The two subsets share zero video IDs.
- Completed baseline scoring on all 80 development videos and 179 targets. The matching CSV and JSON manifests contain 32 person candidates, 147 non-person candidates, 76 flagged predictions, zero abstentions and zero processing errors. The flagged predictions overlap the candidate counts. The holdout has zero predictions.
- Verified the dedicated Windows CPU environment and pinned CLIP ViT-B/32 weight file. Updated the Windows setup commands and fixed preparation progress so a rerun reports reused checkpoints separately.
- Verified checkpoint recovery on the completed Windows run. The rerun made zero mask scans, crop reads and model loads. The logical checkpoint and manifest digests matched before and after.
- Verified the browser reviewer on four real development targets across Pending, All targets and Uncertain. All 16 images with overlays and crops rendered. Production manual labels remain at zero.
- After the fixes, the Windows repository suite passed 125 tests. The opt-in scheduler test and the SAM 3.1 GPU smoke test were skipped. The dedicated CPU environment passed all three MOSEv2 person-filter tests, including synthetic interruption and recovery.
- At the December 29 handoff, human development verification and threshold selection were pending. The December 30 evaluation above records the completed re-review and the recommended development configuration.

See [the Windows pilot results](MOSEV2_PILOT_RESULTS.md) and [the operating guide](docs/MOSEV2_PERSON_FILTER.md).

Updated 22 December 2026 (`research/sam31-vit-kalman`).

This repository tracks progress separately for:
1. **New Research Architecture (`research/sam31-vit-kalman`)**: SAM 3.1 + ViT-B/16 + Per-Person 8-State Kalman Filter + Occlusion-Adaptive Association + Ablations A–E.
2. **Legacy Baseline (`main` — YOLOv8n + SAM 2.1 Tiny + ResNet-18)**: Preserved intact at 100% completion for comparative benchmarking.

---

## 1. New Research Architecture (`research/sam31-vit-kalman`)

### Engineering Milestones (CPU Code, Configs, Docs & Mocked/Synthetic Tests)

| Milestone | Scope & Owned Deliverables | Engineering Status | Verification (22 Dec 2026) |
|---|---|---|---|
| **MS-1** | 8-state `PersonKalmanFilter` (`src/kalman_filter.py`) & `ViTFeatureExtractor` + contamination-protected `AppearanceMemory` (`src/vit_features.py`) | **Complete** | `10/10` Kalman + `11/11` ViT unit tests passed |
| **MS-2** | Official SAM 3.1 Object Multiplex backend, preflight, `Sam31FrameSource`, `Sam31ObservationCache` (`src/sam31_backend.py`, `configs/sam31_vit_kalman.yaml`, `requirements-sam31.txt`) | **Complete** | `8/8` backend & contract tests passed |
| **MS-3** | `Sam31Tracker`, bidirectional SAM/research ID maps, occlusion-adaptive Stage-1/Stage-2 Hungarian association, Ablations A–E (`src/sam31_tracker.py`) | **Complete** | `13/13` lifecycle, occlusion, ownership & mode A–E tests passed |
| **MS-4** | `preflight-sam31`, `track-sam31`, `ablate-sam31` CLIs (`src/main.py`), `2.0-sam31` / `SAM31_CSV_COLUMNS` (`src/tracking_output.py`), prediction-only filtering & proxy/manifest occlusion metrics (`src/metrics_multi.py`, `src/evaluate.py`) | **Complete** | `6 passed, 1 skipped` integration tests (incl. AST/runtime import isolation) |
| **Gate 2** | Challenger regression fixes across `sam31_tracker.py`, `sam31_backend.py`, `kalman_filter.py`, `vit_features.py` (`tests/test_sam31_challenger_regressions.py`) | **Complete** | `4/4` challenger regression tests passed (**`52 passed, 1 skipped`** SAM 3.1 total) |
| **MS-5** | Colab GPU notebook (`notebooks/sam31_colab_setup.ipynb`), setup guide (`docs/sam31_setup.md`), updated repo/methodology/architecture/limitations/log docs | **Complete** | Notebook JSON validated; preflight & full pytest verified |

### Research / GPU Execution Milestones (`docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md` M1–M7)

| Research Stage | Status | Notes |
|---|---|---|
| Real SAM 3.1 GPU environment & `preflight-sam31` pass (`M1`) | **Pending GPU Host** | Local host has RTX 3050 4 GiB VRAM, CPU-only PyTorch (`2.5.1+cpu` / `2.15.0+cpu`), no `sam3`, no checkpoint (`exit code 2`) |
| Real SAM 3.1 person discovery & propagation smoke (`0005` 10–30f, `M2`) | **Pending GPU Host** | Commands & notebook prepared in `notebooks/sam31_colab_setup.ipynb` |
| Real ViT-B/16 + Kalman integration & `0009` validation + Ablations A–E (`M3–M6`) | **Pending GPU Host** | Verified on CPU with synthetic/cached fixtures only; real GPU benchmarks unrun |
| Held-out `0011` SAM 3.1 evaluation (after validation freeze) & MOSEv2 adaptation | **Pending** | Windows acquisition, extraction and person-filter pilot preparation verified. Tracker evaluation remains pending. |
| Optional ViT Re-ID / SAM 3.1 fine-tuning | **Pending** | Deferred until pretrained SAM 3.1 A–E baseline is measured |

---

## 2. New Research Module Inventory (`research/sam31-vit-kalman`)

| File | Responsibility |
|---|---|
| `src/kalman_filter.py` | Independent per-person 8-state Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`), constant-velocity `F(dt)` / `Q(dt)` / `R(noise_scale)`, Joseph-form covariance stabilization, `np.linalg.solve` Mahalanobis distance `d^2` & chi-square gating (`13.28`), `predict_only`, `reset_state`. |
| `src/vit_features.py` | Torchvision `vit_b_16` (`ViT_B_16_Weights.IMAGENET1K_V1`) with `heads = Identity()`, `768`-D L2-normalized embeddings, `extract_masked_rgb_crop`, `prepare_vit_tensor` (`direct_resize`, `aspect_pad`, `weights_transform`), and `AppearanceMemory` (anchor + quality-weighted EMA + gallery with overlap/confidence/area-drop freeze). |
| `src/sam31_backend.py` | `Sam31VideoBackend` wrapping `sam3.model_builder.build_sam3_predictor(version="sam3.1")` with `"person"` prompt, forward-only `propagate_in_video`, `Sam31FrameSource` (standalone MP4/JPEG clip slicer), `decode_sam31_outputs`, `Sam31ObservationCache` (`.npz` + metadata), `preflight_sam31`, and strict `Sam31UnavailableError` (zero legacy fallback). |
| `src/sam31_tracker.py` | `Sam31Tracker` implementing `sam_to_research_id` / `research_to_sam_id` separation, Stage-1 adaptive Hungarian fusion (`w_iou`, `w_app`, `w_motion`, bounded `sam_id_bonus`), partial-occlusion `R` inflation + ViT memory freeze, complete-occlusion `predict_only` (`is_prediction_only=True`, `mask=None`), Stage-2 `LOST` + `ExitedTrackGallery` recovery, border exit, and Ablations A–E. |
| `src/main.py` | Adds `preflight-sam31`, `track-sam31` (live or `--from-sam-cache`, `--save-sam-cache`, `--ablation {A,B,C,D,E}`), and `ablate-sam31` (runs A–E on identical SAM 3.1 observations and writes `ablation_summary.json` / `.csv`), while keeping legacy `inspect`, `track`, and `track-multi` intact. |
| `src/tracking_output.py` | Preserves `MULTI_CSV_COLUMNS` (`17` cols, `"legacy"`) and adds `SAM31_CSV_COLUMNS` (`22` cols, `"sam31"`), `schema_version="2.0-sam31"`, and strict guard ensuring `is_prediction_only=True` draws dimmed `OCCLUDED (PRED)` boxes without writing pixels to `masks/{t:06d}.png`. |
| `src/metrics_multi.py`, `src/evaluate.py` | Excludes `is_prediction_only=True` from visible detection matching; adds optional `--occlusion-manifest` and `occlusion_metrics` (`proxy` or `explicit_manifest`: complete occlusion recovery rate, mean time to recovery, reappearance IDSW, false visible detections during complete occlusion, duration bins `1-3`/`4-10`/`>10`, partial-occlusion IDF1/recall/IDSW, failure cases). |
| `configs/sam31_vit_kalman.yaml`, `requirements-sam31.txt` | Full hyperparameter configuration (`sam31`, `vit`, `kalman`, `tracker`, `ablation`, `evaluation`) and isolated Python `>= 3.12` / PyTorch `>= 2.7` / CUDA `>= 12.6` dependency specification. |
| `notebooks/sam31_colab_setup.ipynb`, `docs/sam31_setup.md` | Google Colab GPU notebook and isolated GPU setup / troubleshooting guide. |
| `tests/test_kalman_filter.py`, `test_vit_features.py`, `test_sam31_backend.py`, `test_sam31_tracker.py`, `test_sam31_integration.py`, `test_sam31_challenger_regressions.py` | **`52 passed, 1 skipped`** CPU-runnable unit/lifecycle/CLI/isolation/challenger-regression tests + opt-in `@pytest.mark.gpu_smoke` test (`122 passed, 2 skipped` repo-wide). |

---

## 3. Legacy Baseline (`main` — YOLOv8n + SAM 2.1 Tiny + ResNet-18) — Preserved Record

All eight single-target baseline milestones (`45%`) and all five legacy multi-person milestones (**M1 +15%**, **M2 +15%**, **M3 +10%**, **M4 +10%**, **M5 +5%**) remain **100% complete and verified** (`61 passed` in the legacy test suite).

| Legacy Baseline Stage | Status | Modules / Artifacts |
|---|---|---|
| Single-person baselines `A`, `B`, `C` | Complete | `src/detector.py`, `src/features.py`, `src/segment.py`, `src/tracker.py`, `src/native.py`, `tests/test_core.py`, `tests/test_smoke.py` |
| Legacy M1: Multi-person association & lifecycle | Complete | `src/multi_association.py`, `src/multi_tracker.py`, `configs/default.yaml`, `tests/test_multi_tracker.py` |
| Legacy M2: Bounded-RAM SAM 2.1 runner & `track-multi` | Complete | `src/multi_sam.py`, `src/tracking_output.py`, `src/main.py`, `tests/test_multi_smoke.py` |
| Legacy M3: MOTSChallenge adapter & evaluator | Complete | `src/mots_dataset.py`, `src/metrics_multi.py`, `src/evaluate.py --multi`, `tests/test_mots_and_metrics.py` |
| Legacy M4: `src.tune` & CPU SAM 2.1 Tiny `src.finetune` | Complete | `src/tune.py`, `src/finetune.py`, `tests/test_finetune_smoke.py`, `results/comparison/comparison_summary.json` |
| Legacy M5 & Review Audit | Complete | `tests/test_acceptance_multi.py`, `tests/test_review_regressions.py` |

See [STATUS.md](STATUS.md), [COMPLETED.md](COMPLETED.md), [REMAINING.md](REMAINING.md), and [docs/dataset_setup.md](docs/dataset_setup.md).
