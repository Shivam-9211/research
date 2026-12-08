
# SAM 2 person tracking research

Track a manually selected person in one prerecorded video with consenting participants or an authorized research dataset. The output uses the video-local ID 1. The experiments compare bounding-box appearance, foreground appearance, and native SAM 2.1 mask propagation.

## Installation

Use Python 3.10 or 3.11 and Git. The model stack pairs PyTorch 2.5.1 with Torchvision 0.20.1 and pins Meta SAM 2 to a specific upstream revision. Install the matching PyTorch wheels first so SAM's build can reuse them. The optional SAM CUDA extension is disabled, and the predictors disable extension-dependent mask postprocessing.

### Windows PowerShell

From the repository root, use these commands for CPU execution. Substitute `py -3.10` if Python 3.10 is installed.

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
git clone --branch research/sam-similarity-baseline https://github.com/Shivam-9211/research.git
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

Outputs include `annotated.mp4`, `tracking.csv`, `tracking.png`, run configuration, and first-frame assets. `--save-masks` writes accepted masks as zero-padded frame-indexed PNGs for B and C. A can provide localization but has no per-frame segmentation after initialization. Keep videos, artifacts, masks, and appearance vectors local under the ignored folders.

See [methodology](docs/methodology.md) for the annotation format and metric definitions and [progress](PROGRESS.md) for verification.

## Lightweight tests

```text
python -m pip install -r requirements.txt
python -m pytest -q
```
