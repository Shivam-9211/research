# Remaining work

Updated 21 December 2026.

Overall progress is **100% complete** (**0% remaining blockers**). All milestones—Single-person baselines (`45%`), **M1** (`+15%`), **M2** (`+15%`), **M3** (`+10%`), **M4** (`+10%`), and **M5** (`+5%`)—are implemented and verified; see [completed work](COMPLETED.md) and [PROGRESS.md](PROGRESS.md).

## Completed M4 & M5 items (formerly blockers)

- [x] Implemented `src/tune.py` for two-phase pretrained evaluation and coordinate-descent association/lifecycle tuning (`0005` `[0:30]`, `0005` `[100:130]`, `0002` `[0:20]` cached replay → `0009` `[0:30]` validation selecting on `HOTA`, `IDF1`, `mean_mask_iou`), writing `results/tuning/best_config.yaml` and `results/tuning/tuning_results.json`.
- [x] Implemented `src/finetune.py` and `tests/test_finetune_smoke.py` for CPU-feasible SAM 2.1 Tiny fine-tuning (frozen `image_encoder`, `11,736,165` / `38,962,498` trainable parameters across `sam_mask_decoder`, `memory_attention`, `memory_encoder`, `obj_ptr_proj`, `obj_ptr_tpos_proj`, `no_obj_embed_spatial`, `no_obj_ptr`; ignore-aware BCE+Dice+object-score loss; `AdamW(lr=2e-5, weight_decay=1e-4)` over `8` train windows on `0005`/`0002` and `3` val windows on `0009`), saving `models/sam2.1_hiera_tiny_mots_finetuned.pt` (verified `weights_only=True` reload) and `results/finetune/finetune_history.json`.
- [x] Executed and recorded the 3-way comparison (`results/comparison/comparison_summary.json`) across `0009` validation and held-out `0011` (`frames 0..29`, `iou_threshold=0.5`, Windows CPU-only) with exact hardware, frame ranges, and timings declared.
- [x] Verified representative occlusion, arrival/exit/re-entry, and runtime/memory behavior via `tests/test_acceptance_multi.py` (`6` black-box acceptance cases across `4` test functions) and real CPU runs (`47 passed` in `.\.venv\Scripts\python.exe -m pytest -q`).
- [x] Completed final verification (`pytest -q`, `py_compile`, Git hygiene audit confirming `data/`, `models/`, and `results/` stay Git-ignored) and updated all documentation files (`PROGRESS.md`, `STATUS.md`, `COMPLETED.md`, `REMAINING.md`, `README.md`, `docs/architecture.md`, `docs/methodology.md`, `docs/research_log.md`, `docs/limitations.md`).

- **M5 / Review Audit (`21 December 2026`)**: Full code review completed, confirmed bugs fixed (`requirements.txt`, `multi_association.py`, `multi_tracker.py`, `multi_sam.py`, `tracking_output.py`, `main.py`, `metrics_multi.py`, `mots_dataset.py`, `tune.py`, `finetune.py`), `--preview` and `--input-fps` added to `track-multi`, `yolo_image_size` raised to `1280` (validated on `0005`/`0002`/`0009` and confirmed on held-out `0011`: `Rec 0.6474 -> 0.8262`, `HOTA 0.7024 -> 0.7600`), and `11` regression tests added (`tests/test_review_regressions.py`, **`58 passed`** total).

## Optional future work (non-blocking)

- Run full-sequence (`525`/`900`-frame) MOTSChallenge evaluations and longer SAM 2.1 fine-tuning epochs on a CUDA GPU host (local verification was CPU-only at `~0.029–0.044 FPS` on `1920x1080` frames with `yolo_image_size: 1280`).
- Evaluate stronger person detectors (e.g., YOLOv8s/m or tiled inference) to recover remaining ultra-small pedestrians on `0011` (`17.4%` FN at `1280px`) and `0005` (`480p`), and reduce `IDSW` (`3` on `0011`) when small/crowded tracks are active.
- Run targeted CUDA speed/memory optimization (e.g., skipping SAM propagation on `LOST` tracks beyond a short buffer) because propagating 10–14 objects sequentially on CPU dominates frame latency (`~22–34 s/frame` vs `~0.14 s/frame` for YOLOv8n at `1280px`).
- Exercise GUI interactive point-clicking, WSL2, and Google Colab paths directly on those target environments.

See [status](STATUS.md), [progress](PROGRESS.md), [completed work](COMPLETED.md), [limitations](docs/limitations.md), and [research log](docs/research_log.md).
