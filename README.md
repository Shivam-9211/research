# SAM 2 person tracking research

Track persons in prerecorded video or chronological frame sequences with YOLOv8 detection, SAM 2.1 segmentation/propagation, and ResNet-18 appearance similarity.

The repository preserves the three single-person baselines (`A`: bounding-box appearance, `B`: SAM foreground appearance, `C`: native SAM 2.1 mask propagation) and implements continuous multi-person tracking (`track-multi`), MOTSChallenge evaluation (`--multi`), association tuning (`src.tune`), and CPU-feasible SAM 2.1 Tiny fine-tuning + 3-way comparison (`src.finetune`) (**100% complete** across single-person baselines and Milestones M1–M5).

## Installation

Use Python 3.10 or 3.11 and Git. Clone the repository and run the platform-specific installation commands from its root.

```bash
git clone https://github.com/Shivam-9211/research.git
cd research
```

The model stack pairs PyTorch 2.5.1 with Torchvision 0.20.1 and pins Meta SAM 2 to a specific upstream revision. Install the matching PyTorch wheels first so SAM's build can reuse them. The optional SAM CUDA extension is disabled, and the predictors disable extension-dependent mask postprocessing.

### Windows PowerShell

From the repository root, use these commands for CPU execution (verified on Python 3.10.11 with `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`, `ultralytics==8.3.95`, `scipy==1.15.3`). Substitute `py -3.10` if Python 3.10 is installed.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install setuptools wheel
.venv/Scripts/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
$env:SAM2_BUILD_CUDA = "0"
.venv/Scripts/python -m pip install --no-build-isolation -r requirements-models.txt
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

### WSL2 Ubuntu

Use an installed Python 3.10 or 3.11 with its venv module. Run from the checkout.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-models.txt
mkdir -p models
curl -fL -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

For CUDA, use the matching index from the [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/#v251), such as `https://download.pytorch.org/whl/cu124` with a compatible NVIDIA driver. Verify `python -c "import torch; print(torch.cuda.is_available())"`. The default device is CUDA if PyTorch sees it and CPU otherwise. Set `--device cpu` or `--device cuda` to choose explicitly.

### Google Colab

Run this in a notebook cell and use numeric point prompts. The command creates a Python 3.11 environment independently of Colab's preinstalled Python and packages. Adjust the wheel index for a GPU runtime.

```bash
%%bash
git clone https://github.com/Shivam-9211/research.git
cd research
python -m pip install uv
uv venv --python 3.11 --seed .venv
.venv/bin/python -m pip install setuptools wheel
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 .venv/bin/python -m pip install --no-build-isolation -r requirements-models.txt
mkdir -p models
curl -fL -o models/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

In subsequent Colab shell cells, enter the checkout first and call `.venv/bin/python`. On Windows, use `.venv/Scripts/python` in place of `python` below.

The SAM 2.1 Tiny weight file pairs with the bundled `configs/sam2.1/sam2.1_hiera_t.yaml`. YOLO and Torchvision fetch `yolov8n.pt` and the ImageNet ResNet-18 checkpoint on first use if they are missing. For offline runs, populate the Torchvision cache ahead of time and place the YOLO checkpoint at the configured path. See [Meta SAM 2 installation and checkpoints](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4#installation).

## Run the experiments

### Continuous multi-person tracking, evaluation, tuning & fine-tuning (`track-multi`, `--multi`, `src.tune`, `src.finetune`)

Run `track-multi` on a video file or chronological JPEG directory (such as MOTSChallenge `0005`), writing `annotated.mp4`, 17-column `tracking.csv`, `tracking.json`, 16-bit `masks/{frame_index:06d}.png` (with `--save-masks`), `run.json`, and 3-panel `tracking.png`, then evaluate with `--multi` to produce `evaluation.csv` and `evaluation.json`:

```powershell
.\.venv\Scripts\python.exe -m src.main track-multi data\raw\MOTSChallenge\train\images\0005 --config configs\default.yaml --start-frame 0 --max-frames 30 --input-fps 14 --output results\smoke_m2 --save-masks --preview
.\.venv\Scripts\python.exe -m src.evaluate results\smoke_m2 data\raw\MOTSChallenge\train\instances_txt\0005.txt --multi --seq 0005 --start-frame 0 --max-frames 30 --iou-threshold 0.5
```

See [dataset setup](docs/dataset_setup.md) for downloading and preparing MOTSChallenge. The example uses the base checkpoint from installation. After tuning and fine-tuning, pass `--config results/tuning/best_config.yaml --sam-checkpoint models/sam2.1_hiera_tiny_mots_finetuned.pt` to use the generated artifacts.

`--input-fps` sets the frame rate for image-directory inputs (e.g., `14` FPS for MOTSChallenge sequence `0005`) and is ignored for video files so original container FPS metadata is preserved. `--preview` opens a resizable OpenCV preview window (`Q`, `Esc`, or closing the window closes the preview safely while continuing to save `annotated.mp4`). Reusing an `--output` directory cleans stale run artifacts and `masks/*.png` automatically.

Run M4 association/detector hyperparameter tuning (cached replay on `0005`/`0002` train clips followed by end-to-end validation on `0009`) and CPU-feasible SAM 2.1 Tiny fine-tuning + 3-way comparison (`0009` validation and held-out `0011`):

```powershell
.\.venv\Scripts\python.exe -m src.tune --config configs\default.yaml --mots-root data\raw\MOTSChallenge --train-clips "0005:0:30,0005:100:30,0002:0:20" --val-seq 0009 --val-start-frame 0 --val-max-frames 30 --top-k 3 --device cpu --output results\tuning
.\.venv\Scripts\python.exe -m src.finetune --config configs\default.yaml --tuned-config results\tuning\best_config.yaml --mots-root data\raw\MOTSChallenge --epochs 2 --window-len 4 --max-instances 2 --train-windows-0005 6 --train-windows-0002 2 --val-windows-0009 3 --eval-start-frame 0 --eval-max-frames 30 --device cpu
```

`src.tune` writes `results/tuning/best_config.yaml` and `results/tuning/tuning_results.json`. `src.finetune` saves `models/sam2.1_hiera_tiny_mots_finetuned.pt`, `results/finetune/finetune_history.json`, and `results/comparison/comparison_summary.json` (use `--skip-comparison` to train only or `--compare-only` to re-run the 3-way comparison).

### Single-person baselines (`A`, `B`, `C`)

Put your clip under `data/raw/`. The coordinates in this example must be adjusted to the target in your clip. Each run needs a new output directory under `results/`.

```text
python -m src.main inspect data/raw/clip.mp4 --verify
python -m src.main track data/raw/clip.mp4 --baseline B --point 320,180,1 --output results/b --save-masks
python -m src.main track data/raw/clip.mp4 --baseline A --init-mask results/b/first_mask.png --output results/a
python -m src.main track data/raw/clip.mp4 --baseline C --init-mask results/b/first_mask.png --output results/c --save-masks
python -m src.evaluate results/b data/raw/truth.csv --iou-threshold 0.5
```

For a graphical session, omit `--point`. Left click adds foreground, right click adds background, U undoes the last click, R resets, Enter confirms, and Esc cancels. For headless refinement, repeat `--point X,Y,LABEL`, where 1 is foreground and 0 is background. Review `first_overlay.png` after a headless run and adjust the prompts if needed. Reuse the same confirmed mask to reproduce initialization across all three baselines.

A uses unmasked YOLO crops after frame zero. B uses SAM-refined foreground crops prompted by YOLO boxes. C propagates the shared mask through SAM's native video predictor. Frame zero uses the same mask-derived rectangle for all three. A and B keep the initial ResNet embedding in `reference.npy`. C skips appearance scoring and uses the model's visible-mask prediction.

Outputs include `annotated.mp4`, `tracking.csv`, `tracking.png`, run configuration, and first-frame assets. `--save-masks` writes accepted masks as zero-padded frame-indexed PNGs for B and C. A can provide localization but has no per-frame segmentation after initialization. Keep videos, artifacts, masks, and appearance vectors local under the ignored folders (`data/`, `models/`, `results/`).

See [methodology](docs/methodology.md) for the annotation format and metric definitions, [architecture](docs/architecture.md) for module contracts, and [progress](PROGRESS.md) for verification status.

## Tests

The suite requires PyTorch for checkpoint-free model doubles. Install the CPU wheel and common dependencies if you only want to run tests.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Most tests use synthetic inputs and model doubles without downloading model checkpoints. Two dataset integration tests run automatically when `data/raw/MOTSChallenge` is present and otherwise skip. The tests cover the three single-person baselines, multi-person association and lifecycle, the streaming SAM runner and CLI, MOTSChallenge loading and evaluation, tuning, fine-tuning, and review regressions.

To check Python syntax as well, run `python -m compileall -q src tests` using the same Python environment.
