
# Project progress

## Current milestone

All eight milestones have implementations on `research/sam-similarity-baseline`. Annotated benchmarking is the next research milestone.

## Completed work and files

| File | Purpose |
|---|---|
| `.gitignore` | Excludes environment, checkpoints, videos, embeddings, and generated run artifacts. |
| `requirements.txt`, `requirements-models.txt` | Pinned core dependencies and the optional model stack with a pinned Meta SAM revision. |
| `configs/default.yaml` | Weight paths, SAM architecture, YOLO settings, and association thresholds. |
| `src/__init__.py`, `src/main.py` | Package and CLI orchestration for inspection and three independent experiments. |
| `src/video.py`, `src/geometry.py` | Video metadata and decoding checks, box extraction, mask overlays, and lossless crops. |
| `src/selection.py`, `src/segment.py` | Interactive or numeric point prompts, mask confirmation, first-frame artifacts, and box-prompted SAM masks. |
| `src/detector.py`, `src/features.py`, `src/tracker.py` | Person-only YOLOv8, unit-normalized ResNet-18 features, score ranking, and observation state. |
| `src/native.py` | Native SAM 2.1 video propagation with shared mask initialization. |
| `src/tracking_output.py`, `src/evaluate.py` | Annotated MP4, per-frame CSV, plots, and occlusion-stratified evaluation. |
| `tests/test_core.py`, `tests/test_smoke.py` | Checkpoint-free tests for numeric edge cases, masks, state transitions, decoding, output, and evaluation. |
| `docs/architecture.md`, `docs/methodology.md`, `docs/limitations.md`, `docs/research_log.md` | Pipeline, methodology, limitations, and research decisions. |
| `PROGRESS.md` | Milestone record and current verification. |

The existing `README.md` was expanded with Windows, WSL2 and Colab installation and usage. The checkout and Git history had no `detect_person.py`, so the project adds a new detector adapter. The existing staged `yolov8n.pt` was excluded from all project commits.

## Algorithms

A extracts ResNet-18 appearance from a tight first-frame rectangle and subsequent YOLO boxes. B applies mask-based background suppression before the same 512-dimensional embedding transform. Both divide the dot product by the product of the L2 norms and reject low scores, ties, close runners-up, and implausible short-term displacement. Only accepted observations emit target geometry. C propagates the same confirmed first-frame mask through native SAM 2.1. Evaluation uses box and mask intersection over union, Euclidean center error, frame success and failure, and measured inference throughput.

## Run

```text
python -m src.main inspect data/raw/clip.mp4 --verify
python -m src.main track data/raw/clip.mp4 --baseline B --point 320,180,1 --output results/b --save-masks
python -m src.main track data/raw/clip.mp4 --baseline A --init-mask results/b/first_mask.png --output results/a
python -m src.main track data/raw/clip.mp4 --baseline C --init-mask results/b/first_mask.png --output results/c --save-masks
python -m src.evaluate results/b data/raw/truth.csv
python -m pytest -q
```

## Verification

- Windows Python 3.10 with pinned core dependencies. `python -m pytest -q` passed all 12 tests, with 14 third-party Matplotlib/Pyparsing deprecation warnings. `pip check` passed. The earlier test attempts ran before dependency installation completed and failed because PyYAML or Matplotlib was missing.
- Python compilation passed for `src` and `tests`.
- Windows CPU model smoke runs completed for A, B, and C with Python 3.13.7, PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, Ultralytics 8.4.202, the pinned SAM 2 source, and real checkpoints. The six-frame fixture reused a public-domain portrait and inserted three blank frames. With a refined shared mask, all three tracked the visible frames, emitted no target during the three labeled blank frames, and reacquired on the final frame. The evaluation CLI reported 0/3 complete-occlusion false positives for each baseline. Visible-frame localization was unscored. A single-point initialization selected a small region, and A and B rejected both subsequent visible observations. See [research log](docs/research_log.md) for the fixture and scores.

## Pending experiments and limitations

No annotated benchmark dataset was provided. Benchmark success, localization accuracy, generalization, and model comparisons remain pending. Validate on held-out clips with partial and complete-occlusion labels and distinct tuning clips. The GUI, CUDA, WSL2, and Colab paths were not exercised here. The exact pinned model dependency set still needs an end-to-end install check. Keep native propagation clips short on a 16 GB machine because the upstream predictor keeps decoded frame tensors in RAM.
