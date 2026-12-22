# Research Specification — SAM 3.1 + ViT-B/16 + Kalman Filter

**Date:** 22 December 2026  
**Status:** Approved model choices; proposed architecture and implementation plan (not yet implemented or benchmarked).  
**Repository:** [Shivam-9211/research](https://github.com/Shivam-9211/research)  
**Existing baseline:** `main` at `735dd71bf4a30fb5b7b51ccf664a4788411cbf54`; the earlier SAM 2.1 baseline branch remains available.

## 1. Research objective and scope

Develop an occlusion-aware multi-person tracker that discovers persons directly with SAM 3.1, propagates their visible segmentation masks through video, extracts appearance embeddings with ViT-B/16, and combines appearance and uncertainty-aware motion estimation to preserve video-local identity across partial and complete occlusion, missed detections, arrivals, exits and re-entry.

**Working title:** Occlusion-Aware Multi-Person Tracking Using SAM 3.1, Vision Transformer and Kalman Filtering.

**Research question:** Does a Kalman-assisted, appearance-aware association mechanism improve identity continuity and recovery after occlusion relative to native SAM 3.1 tracking under comparable conditions?

This hypothesis must be evaluated, not assumed. Combining existing models alone does not establish scientific novelty. Review related occlusion-aware tracking and re-identification literature and document the precise methodological distinction.

## 2. Mandatory model decisions

| Task | Legacy baseline | New research pipeline |
| --- | --- | --- |
| Semantic person discovery | YOLOv8n | SAM 3.1, text prompt `person` |
| Instance segmentation | SAM 2.1 Tiny | SAM 3.1 |
| Video mask propagation | SAM 2.1 video predictor | SAM 3.1 Object Multiplex video predictor |
| Appearance features | ResNet-18, 512 dimensions | ViT-B/16, 768 dimensions |
| Motion estimation | Smoothed constant velocity | Independent Kalman filter per person track |
| Association | Fixed IoU / appearance / motion weights | Native SAM IDs plus external gated data association; test static and adaptive fusion |
| Re-identification | ResNet cosine similarity | ViT cosine similarity + uncertainty-aware motion evidence |
| Evaluation | Existing MOTS adapter and metrics | Reuse and validate; add occlusion-specific metrics and native SAM baseline |

No YOLO, ResNet-18, SAM 2.1 or other external detector may be loaded or called by the **new** execution path. Keep the old path intact for comparison and reproducibility. The new pipeline is not a renaming of the existing tracker.

SAM 3.1 is selected because SAM's third-generation concept prompting supports discovering person instances directly from the word `person`. Its multiplex video tracker jointly processes multiple objects. Model outputs remain predictions; misses, false positives and capacity limits must be measured.

## 3. Architecture

```mermaid
flowchart TD
    V[Video or ordered frames] --> P[Decode frames in order / normalize]
    P --> S[SAM 3.1 person text prompt / initial and new person discovery]
    S --> O[Visible instance masks, boxes, scores, native object IDs]
    O --> G[SAM 3.1 multiplex mask propagation]
    G --> A[Validate masks / suppress duplicate instances]
    G --> S
    A --> E[Masked RGB person crop]
    E --> T[ViT-B/16 appearance embedding]
    A --> D[Gated data association]
    T --> D
    K[Per-track Kalman prediction and covariance] --> D
    D --> U{Observation quality / visibility}
    U -->|Reliable| M[Measurement correction and appearance update]
    U -->|Partial occlusion| R[Conservative measurement update / protect embedding]
    U -->|Fully hidden or unmatched| H[Prediction only / retain identity / no visible mask]
    M --> K
    R --> K
    H --> K
    D --> RE[Recover or allocate stable research track ID]
    RE --> OUT[Annotated video / masks / CSV / JSON]
    OUT --> EV[MOTS and occlusion-specific evaluation]
```

Edges feeding future frames represent temporal processing, not same-frame infinite loops.

### 3.1 SAM 3.1 person discovery and mask propagation

- Use the official SAM 3.1 video predictor with the text concept `person`. Inspect the exact pinned upstream API and official SAM 3.1 notebook before writing adapters. The documented builder supports `build_sam3_predictor(version="sam3.1", checkpoint_path=...)`; confirm available parameters in the pinned version.
- Start the video session, apply the text prompt, propagate masks in chronological order, and use native discovery for newly entering people. Verify new arrivals independently. If native discovery fails, evaluate a configurable supported re-discovery strategy that does not reset stable IDs, duplicate people or look ahead.
- Use SAM outputs for masks, scores, bounding boxes and native object IDs. Convert coordinates to original-frame pixel xyxy and masks to validated binary arrays. Handle empty masks, invalid boxes, clipping and duplicate masks. Track the source of each observation and its timestamp.
- Preserve a separate mapping from SAM session/object IDs to persistent research track IDs. Treat SAM IDs as useful association evidence rather than infallible identity labels; the external tracker is responsible for consistent output IDs.
- Use multiplex inference, configurable capacity and CPU offload only where supported. Log any object cap, pruning, frame loading limits and errors; never silently drop tracks. Close sessions reliably.
- Evaluate forward-only processing. Never use future observations, test annotations or bidirectional refinement for causal tracking claims. If the official video API requires preloading a clip, document that this is offline video-file inference, not a proven live streaming implementation.

### 3.2 ViT-B/16 appearance features

- Use Torchvision pretrained ViT-B/16 (ImageNet weights as the first benchmark); remove classification head and expose the 768-dimensional class-token representation.
- For each valid person mask, crop the tight bounding rectangle, remove background pixels and convert BGR to RGB. Use the selected weights' documented normalization and 224x224 input transform. Compare direct resize vs aspect-preserving preparation on validation if useful. A 224x224 input consists of 196 spatial 16x16 patches plus the class token.
- Batch crops where practical; run eval/inference mode and L2-normalize finite, nonzero embeddings. Reject invalid or tiny crops. Use 768-D features consistently; never mix the old 512-D vectors with new features.
- Maintain a reliable initial/anchor embedding and an exponential moving average or quality-filtered appearance gallery. Freeze or reduce appearance updates when overlap, low confidence, or incomplete masks suggest contamination. Reset per video; IDs are not cross-camera or real-world identities.
- Define cosine similarity as dot(f_i, f_j)/(norm(f_i)*norm(f_j)). Use only valid embeddings and calibrate matching thresholds on validation data.
- Later research stage: optionally fine-tune ViT for person re-identification using identity-supervised cross-entropy and metric learning (e.g. triplet loss) on training identities. In this stage, freeze a reproducible pretrained baseline before fine-tuning. Do not claim fine-tuning has occurred until it has actually run.

### 3.3 Kalman Filter

Maintain independent state and covariance per research track.

State: x = [cx, cy, w, h, vx, vy, vw, vh]^T, where the first four coordinates describe the bounding box and the last four describe their velocity. Measurement: z = [cx, cy, w, h]^T. A center-only model is an acceptable separate ablation; the 8-state model is the design target.

- Use an explicit constant-velocity transition F(dt) and position observation H = [I4, 0]. Derive dt from the frame interval and declared time units; use consistent coordinates.
- Predict: x_prior = F x_post; P_prior = F P_post F^T + Q(dt).
- On reliable matched observations, compute innovation y = z - H x_prior, innovation covariance S = H P_prior H^T + R, and K = P_prior H^T S^-1 (use linear solve, not explicit inverse). Correct x_post = x_prior + K y; use a numerically stable covariance update, e.g. Joseph form.
- Tune and document positive process noise Q, measurement noise R and initial covariance on train/validation data. Ensure finite, symmetric covariance and nonnegative box sizes. Prediction uncertainty should increase on misses. Allow R to increase for low-quality partial masks after calibration.
- During complete occlusion, perform prediction only (no invented observations, no appearance update). Never emit an invented **visible** segmentation mask; optional predicted boxes must carry an explicit prediction-only/occluded flag and be excluded from visible segmentation matching.
- Use Mahalanobis innovation distance d² = y^T S^-1 y as a motion feasibility gate; select thresholds on validation (e.g. start from a chi-square gate appropriate to the measurement dimension). Prolonged gaps require uncertainty-aware gating, time limits, and strong appearance evidence instead of unbounded extrapolation.
- For re-entry after long gaps or camera motion, motion may be unreliable; gate carefully and allow appearance-based recovery only when unambiguous. Document camera-motion limitations.

### 3.4 Association and occlusion logic

For feasible pairs, combine normalized mask/box IoU, appearance similarity, and motion agreement:

S_ij = w_iou(o) * IoU_ij + w_app(o) * App_ij + w_motion(o) * Mot_ij,

where o is estimated occlusion or measurement reliability. Normalize available weights to sum to 1, and use Hungarian assignment with infeasible pairs excluded. A motion score can be exp(-d²/2), with gating and calibration. Use valid SAM IDs as additional evidence; do not let them override clear contradictions. For motion-only prediction without a new observation, do not run a fictitious association.

Start with fixed weights as baseline. A proposed adaptive policy (not tuned results) reduces unreliable mask/appearance influence under partial visibility, freezes appearance memory on contaminated crops, and performs Kalman prediction during full disappearance. On reappearance, restore reliable appearance evidence. Compare against the fixed-weight baseline; specify the reliability heuristic using mask overlap, area changes, confidence and missing observations. Do not equate every missing detection with proven occlusion: distinguish suspected occlusion from exit/missed/unknown where evidence permits.

Retain lifecycle concepts NEW, TRACKED, OCCLUDED, LOST, REENTERED and EXITED. Confirm new tracks, suppress duplicates, preserve IDs across brief occlusions, age out stale state, and handle ambiguity without arbitrary ID swaps. Distinguish internal prediction-only tracks from evaluated visible observations.

## 4. Hardware and environment specification

The repository's STATUS.md records the last verified environment as Windows CPU-only, Python 3.10.11, PyTorch 2.5.1+cpu, Torchvision 0.20.1+cpu, CUDA unavailable, 12 CPU threads and 15.68 GiB system RAM. This is a documented environment, not a fresh live hardware inspection.

The official SAM 3 repository at the time of this specification requires Python >=3.12, PyTorch >=2.7, a CUDA-compatible GPU with CUDA >=12.6, and access approval/authentication for its checkpoints. The documented setup example may use newer versions; pin a compatible torch/torchvision/CUDA combination with an exact upstream SAM commit rather than assuming the existing environment can run SAM 3.1. Check GPU architecture/precision and attention kernel compatibility with the actual runtime. Do not promise Colab GPU availability or minimum VRAM without a measured run.

| Item | Existing recorded setup | New path |
| --- | --- | --- |
| Python | 3.10.11 | >=3.12 per official installation |
| PyTorch | 2.5.1 CPU | >=2.7 with compatible CUDA |
| Torchvision | 0.20.1 CPU | Version paired with selected PyTorch |
| GPU | CUDA unavailable | CUDA GPU runtime; measure available VRAM |
| Checkpoint | SAM 2.1 Tiny | Gated SAM 3.1 checkpoint and verified checksum |
| Local development | Windows CPU | CPU unit tests/mocks; real inference on supported Linux/WSL2/Colab GPU |

Use a separate environment for new code. Keep legacy dependencies isolated. Provide a GPU preflight command reporting Python, PyTorch, CUDA build, CUDA availability, GPU name, VRAM, precision support, selected SAM revision, checkpoint path, and missing prerequisites. Use a local secret or Hugging Face authentication for download; never commit access tokens, checkpoint binaries, datasets or personal videos. Obtain permitted access and honor model/dataset license terms. If the environment is unsupported, fail with an actionable message, not a silent YOLO/SAM 2 fallback.

## 5. Dataset and preprocessing

MOSEv2 is the primary dataset for occlusion-aware person tracking. Use its official training and validation partitions and person-category instance annotations, with sequence-level separation for development and held-out evaluation. The dataset acquisition system is documented in [MOSEv2 download setup](MOSEV2_DOWNLOAD_SETUP.md). Acquisition and annotation adaptation are pending.

Retain MOTSChallenge as the complementary benchmark and retain the existing adapter. Its documented local data comprises 2,862 JPEG frames with aligned instance masks and 228 pedestrian tracks.

| Split | Sequence | Frames |
| --- | --- | ---: |
| Train/development | 0005 | 837 |
| Train/development | 0002 | 600 |
| Validation | 0009 | 525 |
| Existing held-out benchmark | 0011 | 900 |

These are project-specific splits from the annotated MOTSChallenge training bundle. Preserve class-2 pedestrian masks, ignore regions, sequence IDs, image sizes, and frame correspondence. Split by complete sequence, not random adjacent frames. Never use held-out labels to prompt SAM or tune thresholds. Since the prior work inspected 0011 errors to guide changes, retain it as a historical benchmark and reserve an additional untouched dataset or sequence for final generalization claims. Document consent/license for any extra data; avoid unnecessary face recognition and personal identification.

Ground-truth masks are used for supervised training and evaluation only. In automatic inference, the only semantic prompt is `person`; no ground-truth boxes, masks or IDs.

## 6. Training phase

1. Establish pretrained SAM 3.1 native tracking performance with no external detector.
2. Evaluate pretrained, frozen ViT-B/16 embeddings and Kalman motion filter; filters do not require neural-network training. Tune Q/R, gating, lifecycle and association settings only on development/validation sequences.
3. Increase training and validation coverage beyond short smoke clips. Add a documented occlusion-balanced window sampling/augmentation protocol (preserve track and mask alignment).
4. Optionally train a ViT re-ID model; optionally fine-tune SAM 3.1 through its verified supported training workflow. SAM 2.1 checkpoints and existing fine-tuning code cannot simply be reused as SAM 3.1 training code. Fine-tuning is a subsequent experiment, not a prerequisite to the first working pipeline.
5. Record seeds, split manifest, configs, trainable parameter list, loss curves, optimizer, learning rate, epochs, checkpoint provenance and hardware for every actual training run. Do not fabricate training outcomes.

## 7. Testing, metrics and experiments

Use the existing evaluation adapter and validate compatibility with a standard implementation where possible (e.g. TrackEval for standard HOTA/IDF1 metrics). Keep mask-vs-box metric definitions distinct; record ignored-region handling.

Core metrics: HOTA/DetA/AssA, IDF1, ID switches, recall, precision, F1, mask IoU and box IoU, new-person detection delay, FPS, end-to-end runtime, peak GPU memory and evaluation coverage.

Occlusion evaluation: label or objectively define visible/partial/complete/unknown intervals, occlusion duration bins and reappearance events. Visible-only MOTS annotations cannot alone distinguish full occlusion from exit or annotation absence; create a separate reproducible labeled protocol or explicitly report proxy-based categories. Report identity recovery rate after confirmed occlusion, time to recovery, ID switches around reappearance, and false visible detections during confirmed full occlusion. Include denominators and failure cases.

### Ablation study

| Experiment | SAM 3.1 | ViT-B/16 | Kalman filter | Adaptive fusion |
| --- | --- | --- | --- | --- |
| A | Native | No | No | No |
| B | Same outputs | Yes | No | No |
| C | Same outputs | No | Yes | No |
| D | Same outputs | Yes | Yes | No (fixed weights) |
| E | Same outputs | Yes | Yes | Yes |

Run A-E on identical inputs, SAM revision/checkpoint, annotation protocol and declared hardware. Where possible cache identical forward SAM observations to isolate association effects; when the external tracker reseeds SAM, additionally compare full closed-loop inference and disclose that observations differ. For B/C use the appropriate remaining cues and same association protocol. Compare against the historical YOLO+SAM2.1+ResNet baseline under a reproducible matched protocol; old CPU results may be reported as historical but not directly compared for speed against new GPU runs.

Start with 10–30 frames for smoke verification, then expand to full 525-frame validation and 900-frame test sequences. Report actual tested frames, hardware, coverage, limitations and any OOM. No numerical improvements are claimed until measured.

## 8. Proposed code organization and migration

Keep the existing modules and tests operational. Prefer a distinct new command/config and isolated backend modules, extending shared output/evaluation contracts where appropriate. Proposed filenames (adapt to actual repository conventions):

| File | Responsibility |
| --- | --- |
| `src/sam31_backend.py` | SAM 3.1 version-verified text prompting, video sessions, propagation, observations |
| `src/vit_features.py` | ViT-B/16 masked embeddings, batch inference, validation |
| `src/kalman_filter.py` | Per-track prediction/correction, covariance and gating |
| `src/sam31_tracker.py` | Track lifecycle, SAM ID mapping, association, occlusion logic |
| `src/main.py` | Add a new explicit `track-sam31` CLI without breaking legacy commands |
| `configs/sam31_vit_kalman.yaml` | Version, checkpoint, prompt, discovery, ViT, KF, gating, device, ablation controls |
| `requirements-sam31.txt` / setup guide | Pinned compatible GPU environment and preflight |
| `src/tracking_output.py`, `src/evaluate.py` | Reuse outputs; distinguish predictions vs visible observations |
| `tests/test_kalman_filter.py` | Numerical correctness, noise, gating and missing observations |
| `tests/test_vit_features.py` | Crop validation, RGB, finite normalized 768-D vectors |
| `tests/test_sam31_backend.py` | API contract with mocked predictor without weights/GPU |
| `tests/test_sam31_tracker.py` | Arrivals, crossings, partial/full occlusion, recovery, ambiguity, duplicate suppression |

Preserve existing annotated.mp4, masks, tracking.csv/json, run.json and evaluation output formats where possible. Log the backend, checkpoint hash/revision, model config, prompts, effective thresholds, stage durations, device and frame counts. Use versioned outputs if semantics change; do not silently mislabel invisible predictions. Keep lightweight tests free of network and checkpoint requirements. Mock success is not evidence that real GPU inference works.

## 9. Implementation milestones and acceptance criteria

- [ ] M1 Environment/API: verify SAM 3.1 official API and checkpoint access; separate pinned environment and GPU preflight; model loading and actual text-prompt smoke test if hardware is available.
- [ ] M2 Person masks: SAM 3.1 produces visible masks, boxes, confidence and IDs without external detector; check multiple people, no people and new person arrival; propagate in frame order.
- [ ] M3 Features: use ViT-B/16 embeddings of masked crops; no legacy ResNet vectors or inference.
- [ ] M4 Motion: numerical Kalman tests cover prediction, correction, covariance growth, gating and missing detections; enforce one update per time step and separate observation/propagation.
- [ ] M5 Integration: confirm identities, handle crossings, suppression, missed detections, occlusion/reappearance, exits and re-entry; retain stable research IDs and no fabricated visible masks.
- [ ] M6 Research evaluation: run native SAM baseline + A-E ablation, report real metrics, coverage, runtime and limitations; validate longer sequences and GPU memory.
- [ ] M7 Reproducibility: update README, STATUS, PROGRESS, COMPLETED and REMAINING with separate legacy and new research states; retain tests and historical outcomes.

All milestones are pending for the new architecture as of this specification.

## 10. Copy-ready Codex implementation prompt

> Work in the existing GitHub repository Shivam-9211/research. Fetch origin and inspect the latest main, current branches, source, tests, configs, and documentation. Read docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md completely; it is the design and acceptance specification. Create a new branch research/sam31-vit-kalman from the latest main (or inspect an existing same-name branch before reusing it). Preserve the already-completed YOLOv8 + SAM2.1 + ResNet18 legacy baseline and its tests/results.
>
> Implement the new research pipeline using SAM 3.1 Object Multiplex (not SAM2.1 or base SAM3) with the text prompt "person" for semantic person discovery, visible instance segmentation and forward mask propagation. Do not use YOLO, ResNet-18 or any external detector on the new path. Confirm the official version-specific API from Meta's SAM 3.1 release notes, notebook and pinned source, and provide an isolated compatible GPU setup and preflight. Do not silently fall back to an older backend. Support videos and chronological frame directories, multiple people, arrivals, exits, occlusion and re-entry. Separate SAM native object IDs from external stable research IDs; do not invent visible masks while occluded.
>
> Use pretrained Torchvision ViT-B/16 with its classification head removed, 768-D unit-normalized masked-crop appearance embeddings, quality-aware anchor/EMA or gallery and cosine similarity. Implement a true per-person Kalman filter with 8-state position/size/velocity and covariance, prediction, reliable measurement correction, missing-observation prediction only, and Mahalanobis gating; tune noise on development data. Combine mask/box IoU, ViT appearance and Kalman motion using feasible Hungarian matching, support fixed and occlusion-adaptive weights, and include a native SAM-only baseline plus separate feature/motion ablations. Preserve the current sequence split and ensure no GT prompts or test leakage.
>
> Add an explicit new track-sam31 CLI/config and isolated dependencies, reuse compatible dataset/evaluation/output interfaces, and create CPU-friendly mocked unit/regression tests plus an opt-in real GPU smoke test. Keep legacy commands working. Check the actual hardware and dependencies before inference. If CUDA, approved checkpoints, network, or GPU memory are unavailable, complete code and CPU tests where feasible, report the exact blocker, and leave GPU performance unverified. Do not invent benchmark results. Evaluate actual 10–30 frame clips first, then full validation/test sequences when supported, logging frame coverage, HOTA, IDF1, IDSW, mask IoU, recall, occlusion recovery, FPS and peak memory. Update README and all status/methodology docs with verified results and pending tasks. Keep datasets, credentials, model weights, caches and video/results artifacts Git-ignored.
>
> Work incrementally, run the existing and new tests, inspect changes, commit meaningful changes and push the new research branch to origin. Report the branch, commits, files changed, exact test commands/results, any real model run, limitations and next steps. Do not merge into main until the new pipeline is reviewed and its validation status is clear. Report code implementation and scientific evaluation progress separately.

## 11. Official technical references

- [SAM 3 official repository and environment/checkpoint instructions](https://github.com/facebookresearch/sam3)
- [SAM 3.1 release notes and Object Multiplex](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- [Official SAM 3.1 video predictor notebook](https://github.com/facebookresearch/sam3/blob/main/examples/sam3.1_video_predictor_example.ipynb)
- [Official predictor model builder](https://github.com/facebookresearch/sam3/blob/main/sam3/model_builder.py)
- [SAM predictor request/session contract](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_base_predictor.py)
- [Torchvision ViT-B/16 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html)
- [Torchvision Vision Transformer implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/vision_transformer.py)
- [Existing repository dataset setup](dataset_setup.md)
- [Existing repository methodology](methodology.md)
- [Existing repository status (previous architecture)](../STATUS.md)

**Important:** this file specifies planned research and implementation requirements. It does not certify real model execution, final accuracy, novel contribution, or the new pipeline's completion.
