# Methodology

Updated 22 December 2026 (`research/sam31-vit-kalman`).

This document defines the algorithms and evaluation protocols for:
1. **New Research Architecture (`research/sam31-vit-kalman`)**: SAM 3.1 (`"person"` + Object Multiplex) + ViT-B/16 (`768`-D) + Per-Person 8-State Kalman Filter + Occlusion-Adaptive Association + Ablations A–E + Occlusion Metrics.
2. **Legacy Baseline (`main` — Preserved)**: Single-person `A`/`B`/`C` and YOLOv8n + SAM 2.1 Tiny + ResNet-18 `track-multi` / `src.tune` / `src.finetune`.

---

## 1. New Research Methodology (`research/sam31-vit-kalman`)

### 1.1 Causal SAM 3.1 Concept Prompting & Forward Mask Propagation (`src/sam31_backend.py`)
- **Detector-free person discovery:** On clip frame `0` (and optionally at forward `rediscovery_interval` steps), `Sam31VideoBackend` prompts `build_sam3_predictor(version="sam3.1")` solely with the text concept `"person"`. Ground-truth boxes, masks, and IDs are never passed to inference.
- **Causal forward propagation:** `propagate_in_video` runs strictly with `propagation_direction="forward"` (never `"both"` or `"backward"`). Because SAM 3.1's `start_session` preloads a clip directory/MP4, `run.json` logs `"inference_mode": "offline_forward_causal_clip"` so offline causal video evaluation is never misrepresented as live streaming.
- **Validation & deduplication:** `decode_sam31_outputs` validates `out_binary_masks`, `out_boxes_xywh`, `out_probs`, and `out_obj_ids`, clips boxes to frame bounds, rejects masks `< min_mask_area` (`16`) or scores `< min_score` (`0.25`), and suppresses duplicate instances mask-first (`mask_iou >= 0.50` or `containment >= 0.70`).

### 1.2 ViT-B/16 Masked Appearance Extraction & Contamination Protection (`src/vit_features.py`)
- **768-D representation:** Pretrained Torchvision `vit_b_16` (`ViT_B_16_Weights.IMAGENET1K_V1`) with classification `heads` replaced by `Identity()` produces a 768-D class-token vector per valid masked RGB crop (`224x224`, ImageNet normalization, background pixels zeroed where `~mask_crop`), L2-normalized to unit length.
- **Contamination-protected `AppearanceMemory`:** Each persistent research track maintains an initial `anchor`, quality-weighted `ema` ($\alpha_{\text{eff}} = \alpha \cdot \text{conf\_weight} \cdot \text{overlap\_weight}$), bounded clean `gallery` (`maxlen=8`), and adaptive `baseline_area` ($\alpha_{\text{area}} = 0.10$). Updates are **frozen** whenever `is_predicted_only=True`, `is_partial=True`, `confidence < 0.50`, `max_overlap_iou >= 0.20`, or `mask_area / baseline_area < 0.55`, preventing occluder pixels or truncated crops from corrupting track identity. Similarity is $\max(\cos(\text{anchor}, q), \cos(\text{ema}, q), \max_{g \in \text{gallery}} \cos(g, q))$.

### 1.3 Independent Per-Person 8-State Kalman Filter (`src/kalman_filter.py`)
- **State & model:** Each confirmed research track maintains an independent 8-state vector $x = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$ and $8\times 8$ covariance $P$ in pixel/frame-step units ($dt = \Delta\text{frames}$, default `1.0`), with constant-velocity $F(dt)$ and $H = [I_4, 0_4]$.
- **Predict & Mahalanobis gating:** Once per advancing frame, `predict` computes $x_{\text{prior}} = F x_{\text{post}}$ and $P_{\text{prior}} = F P_{\text{post}} F^T + Q(dt)$. For candidate box $z = [c_x, c_y, w, h]^T$, innovation $y = z - H x_{\text{prior}}$ and $S = H P_{\text{prior}} H^T + R_{\text{eff}}$ are solved via `np.linalg.solve` to compute $d^2 = y^T S^{-1} y$ and motion score $\exp(-0.5 \cdot d^2)$, gated by $\chi^2_{4, 0.99}$ (`mahalanobis_gate = 13.28`).
- **Joseph correction & complete-occlusion prediction:** Matched observations call `update` using the Joseph-form covariance update $P_{\text{post}} = (I - KH) P_{\text{prior}} (I - KH)^T + K R_{\text{eff}} K^T$. Under partial occlusion, $R_{\text{eff}} = \text{partial\_meas\_noise\_scale} \cdot R$ (`4.0 * R`) downweights noisy detections. During complete occlusion, `predict_only` advances $x, P$ without any measurement update and emits `is_prediction_only=True`, `mask=None`, `mask_area=0`, `observation_source="kalman_prediction_only"`.

### 1.4 Occlusion-Adaptive Association & Ablation Matrix A–E (`src/sam31_tracker.py`)
- **ID separation:** `sam_to_research_id` and `research_to_sam_id` remain decoupled from raw `sam_obj_id`; matching SAM IDs receive only a bounded tie-breaker bonus (`sam_id_bonus=0.05`) when feasibility gates already pass.
- **Stage-1 & Stage-2 association:** Active tracks match detections via 1-to-1 Hungarian assignment over $S_{ij} = w_{\text{iou}}(o)\,\text{IoU}_{ij} + w_{\text{app}}(o)\,\text{App}_{ij} + w_{\text{motion}}(o)\,\text{Mot}_{ij}$ (`0.40, 0.35, 0.25` baseline). Mode E estimates observation reliability $o \in [0, 1]$ from pairwise occluder overlap (`>= 0.20`), area shrinkage (`< 0.55`), and SAM confidence (`< 0.50`), shifting weight toward Kalman motion, inflating $R$, and freezing `AppearanceMemory`. Unmatched tracks distinguish border exits (`EXITED`), overlapping complete occlusions (`OCCLUDED`, `predict_only` within `occlusion_patience=15`), and missed detections (`LOST` after `3` frames, `EXITED` after `30`). Stage-2 recovers `LOST` and `ExitedTrackGallery` tracks using ViT similarity (`>= 0.75`), `ambiguity_margin` (`0.05`), and uncertainty-aware motion gating.

| Experiment | SAM 3.1 Observations | ViT-B/16 (`768`-D) | 8-State Kalman | Adaptive Fusion & Contamination Freeze |
|---|---|---|---|---|
| **A** | Native SAM 3.1 IDs (`1:1`) | No | No | No |
| **B** | Same SAM 3.1 observations | Yes | No | No (renormalized `w_iou + w_app`, spatial gate) |
| **C** | Same SAM 3.1 observations | No | Yes | No (renormalized `w_iou + w_motion`, Mahalanobis gate) |
| **D** | Same SAM 3.1 observations | Yes | Yes | No (fixed `0.40 / 0.35 / 0.25` weights) |
| **E** | Same SAM 3.1 observations | Yes | Yes | **Yes** (reliability-modulated weights, $R$ inflation, memory freeze) |

### 1.5 Occlusion-Specific Evaluation Protocol (`src/metrics_multi.py`, `src/evaluate.py`)
- **Strict visibility separation:** `_load_prediction_rows` excludes `is_prediction_only=True` (alongside `LOST`/`EXITED`) from HOTA, IDF1, Precision, Recall, Mask IoU, and Box IoU so predicted occlusion boxes never inflate visible detection scores.
- **Proxy vs. explicit manifest:** When `--occlusion-manifest` (`frame_index,gt_id,occlusion_state`) is omitted, `evaluate_multi` runs `"proxy"` (`proxy_gt_gaps_and_overlap`): interior GT gaps whose linearly interpolated box overlaps another visible GT box with Box IoU `>= 0.20` are labeled `"complete"` (unoverlapped gaps stay `"unknown"`), and visible GT frames with pairwise GT Box IoU `>= 0.20` are labeled `"partial"`.
- **Reported occlusion metrics:** `confirmed_complete_occlusion_events`, `recovered_identity_events`, `identity_recovery_rate`, `mean_time_to_recovery_frames`, `reappearance_idsw`, `false_visible_detections_during_complete_occlusion`, `duration_bins` (`1-3`, `4-10`, `>10`), `partial_occlusion_idf1` / `partial_occlusion_recall` / `partial_occlusion_idsw`, and `failure_cases`.

---

## 2. Legacy Baseline Methodology (`main` — Preserved Record)

### 2.1 Single-person reference and assignment (Baselines A, B, C)

Frame indices are zero based. Boxes use half-open pixel coordinates `(x1,y1,x2,y2)`. After target selection, take the tight mask bounding rectangle. For baseline B, set background pixels inside that crop to zero while preserving foreground pixel values. Baseline A uses the original pixels inside the rectangle. Both use the same ImageNet resize, center crop, scaling, and normalization. The pooled ResNet-18 layer produces a unit-normalized vector of length 512.

For every subsequent frame, YOLO emits only person detections. Baseline B encodes the image once and prompts the SAM image predictor with each detection box. Skip empty masks and invalid features. Cosine similarity is the dot product divided by both L2 norms. Accept the best candidate only when its score strictly exceeds the configured threshold, its lead over the runner-up meets the ambiguity margin, and its center is consistent with the last accepted observation while the movement gate is active. A tie is always rejected. The gate expires after a short configurable gap. The first-frame appearance vector stays fixed.

Rejected observations transition from UNCERTAIN to LOST after the configured number of consecutive misses or rejections. Both states have blank predicted geometry. Baseline C reports TRACKED when native SAM emits a nonempty visible mask and LOST when it emits an empty mask. A lost observation can result from occlusion, exit, missed detection, or model error.

### 2.2 Single-person annotation format and evaluation

Supply a CSV (`frame_index,occlusion,x1,y1,x2,y2,mask_path`) with one row per annotated frame (`none`, `partial`, `complete`). Visible frames succeed when Box IoU meets threshold; complete occlusion succeeds when no target output is accepted.

### 2.3 Legacy multi-person association, bounded-RAM SAM 2.1, MOTSChallenge & M4 tuning/fine-tuning

- **Legacy M1 (`src/multi_tracker.py`, `src/multi_association.py`):** 1-to-1 Hungarian Stage-1 (`0.45 * IoU + 0.35 * App + 0.20 * Mot` using ResNet-18 `512`-D and alpha-beta velocity) and Stage-2 (`0.85 * App + 0.15 * Mot`) cascade with `TentativeTrack`, `ExitedTrackGallery`, and `sam_only_patience`.
- **Legacy M2 (`src/multi_sam.py`):** `StreamingFrameStore` LRU (`frame_cache_size >= 2`) + `MultiPersonSAMRunner` sharing one Hiera backbone pass per frame across `SAM2VideoPredictor` and `SAM2ImagePredictor`.
- **Dataset splits (`src/mots_dataset.py`):** MOTSChallenge is the complementary benchmark (`0005` `640x480` first for short clips and `0002` `1920x1080` train; `0009` `1920x1080` validation; `0011` `1920x1080` held-out test); MOSEv2 is the primary occlusion-aware dataset (setup disarmed pending authorization; see [MOSEv2 setup](MOSEV2_DOWNLOAD_SETUP.md)).
- **Legacy M4 (`src/tune.py`, `src/finetune.py`):** Two-phase cached train replay + `0009` validation tuning (`yolo_image_size: 1280` validated 21 Dec 2026) and CPU-feasible SAM 2.1 Tiny fine-tuning (`11,736,165` trainable / `38,962,498` total parameters).
