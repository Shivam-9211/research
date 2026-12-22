# MOTSChallenge dataset setup

Selected 20 December 2026 for continuous multi-person tracking and segmentation.

From 22 December 2026, MOTSChallenge is the complementary benchmark. MOSEv2 is the primary dataset for occlusion-aware research. See [MOSEv2 download setup](MOSEV2_DOWNLOAD_SETUP.md).

## Dataset

MOTSChallenge (MOTS20 training sequences) provides chronological pedestrian video frames, instance segmentation masks and track IDs preserved across annotated frames. It is compact enough for starter training, association tuning and evaluation with the current SAM 2.1 Tiny pipeline.

- Official [dataset and annotation format](https://www.vision.rwth-aachen.de/page/mots).
- Official [benchmark statistics and license](https://motchallenge.net/data/MOTS/).
- Authors' [training-only images and annotations ZIP](https://www.vision.rwth-aachen.de/media/resource_files/MOTSChallenge.zip).
- License — CC BY-NC-SA 3.0. Cite Voigtlaender et al., *MOTS: Multi-Object Tracking and Segmentation*, CVPR 2019, and acknowledge the original MOTChallenge data sources. Additional terms may apply to individual sequences.

The official download has been acquired and locally validated. `data/raw/downloads/MOTSChallenge.zip` is `426,935,053` bytes (`SHA-256`: `3a727165b17c093e35802a5855ccfbae8838c8db6fe8821e91e8fe45598676b2`), passed full ZIP integrity verification (`zipfile.ZipFile.testzip() == None`), and extracted to `data/raw/MOTSChallenge/` (`479,106,407` bytes across `5,732` files in `12` directories: `2,862` JPEG frames, `2,862` 16-bit PNG masks, `4` annotation text files, and `4` upstream `.history.voigtlaender` files). The official extracted directory layout is preserved unchanged.

## Experiment split

| Sequence | Frames | Resolution | Person IDs (class `2`) | Role |
|---|---:|---|---:|---|
| `0005` (MOTS20-05) | 837 | 640 × 480 | 103 (`2001`–`2150`) | Training, initial short-clip smoke experiments |
| `0002` (MOTS20-02) | 600 | 1920 × 1080 | 37 (`2002`–`2079`) | Training |
| `0009` (MOTS20-09) | 525 | 1920 × 1080 | 26 (`2001`–`2043`) | Validation and model selection |
| `0011` (MOTS20-11) | 900 | 1920 × 1080 | 62 (`2001`–`2089`) | Held-out evaluation |

These are project-specific splits from the official annotated training set (`0002` and `0005` training, with `0005` used first for short-clip experiments; `0009` validation; `0011` held-out testing). Keep sequences separated and leave the extracted `data/raw/MOTSChallenge/` directory layout unchanged. Start on short consecutive clips from `0005` for the first model runs and expand once memory and runtime are measured. Current models have pretrained weights. Establish their baseline performance before deciding whether supervised fine-tuning is beneficial.

## Local dataset layout

```text
data/raw/
├── downloads/MOTSChallenge.zip
└── MOTSChallenge/train/
    ├── images/{0002,0005,0009,0011}/*.jpg
    ├── instances/{0002,0005,0009,0011}/*.png
    └── instances_txt/{0002,0005,0009,0011}.txt
```

`data/` is already ignored by Git. Store the dataset inside the local repository workspace and track the acquisition records in Markdown. PNG masks are 16-bit instance maps. Preserve their IDs and values: class 2 represents pedestrians, 0 is background, and 10000 is the ignore region. The instance ID is contained in the pixel value modulo 1000. Interpret IDs within each original sequence.

## Condensed agent prompt

> In the existing `Shivam-9211/research` repository, acquire the official MOTSChallenge training dataset from `https://www.vision.rwth-aachen.de/media/resource_files/MOTSChallenge.zip` (426,935,053 bytes). Download with retry/resume into `data/raw/downloads/MOTSChallenge.zip`, verify ZIP integrity and record SHA-256. Extract into `data/raw/` so the included `MOTSChallenge/` directory becomes `data/raw/MOTSChallenge/`. Validate 2,862 JPEG frames, 2,862 matching 16-bit PNG masks and the four text annotation files for sequences `0002`, `0005`, `0009` and `0011`. Check frame/mask correspondence and dimensions, preserving pedestrian instance IDs and ignore regions. Record sequence counts, actual download/extracted bytes, checksum, citation, license and split (train `0002`,`0005`; validation `0009`; held-out `0011`) in `docs/dataset_setup.md`. Use `0005` first for short-clip experiments. Update `PROGRESS.md`, `STATUS.md`, `COMPLETED.md` and `REMAINING.md` with verified work and unresolved checks. Keep archives, images and masks under the ignored `data/` directory, limit this task's tracked changes to Markdown, preserve existing staged files, and report actual download and validation results. Complete dataset preparation before starting model training.

## Acquisition and validation record

| Check | Result |
|---|---|
| Official download URL | HTTP 200, verified (`https://www.vision.rwth-aachen.de/media/resource_files/MOTSChallenge.zip`) |
| Local ZIP path & size | `data/raw/downloads/MOTSChallenge.zip` — `426,935,053` bytes |
| Local ZIP SHA-256 | `3a727165b17c093e35802a5855ccfbae8838c8db6fe8821e91e8fe45598676b2` |
| ZIP archive integrity | Passed (`zipfile.ZipFile.testzip()` returned `None`; `5,745` ZIP entries) |
| Extracted footprint | `data/raw/MOTSChallenge/` — `479,106,407` bytes across `5,732` files (`2,862` `.jpg`, `2,862` `.png`, `4` `.txt`, `4` `.history.voigtlaender`) and `12` directories; official layout unchanged |
| Frame & mask pairing | `2,862` RGB JPEGs and `2,862` 16-bit (`I;16` / `uint16`) PNGs; 100% 1:1 stem correspondence and exact `(width, height)` match per pair |
| Mask pixel encoding | Only background (`0`), pedestrian class `2` (`2000 + instance_id`), and ignore (`10000`) appear across all `2,862` PNG masks (`228` total sequence-local person tracks) |
| Annotation text files | `train/instances_txt/{0002,0005,0009,0011}.txt` (`29,721` total lines in `<frame> <object_id> <class_id> <height> <width> <rle>` format); `0` ID mismatches and `0` RLE pixel-area mismatches against PNG masks |

### Per-sequence validation summary

| Sequence | Frames / Masks | Resolution | Stem range | Unique person tracks (class `2`) | Ignore frames (`10000` / class `10`) | `instances_txt` lines | PNG vs `instances_txt` mismatches |
|---|---:|---|---|---:|---:|---:|---:|
| `0002` | 600 / 600 | 1920 × 1080 | `000001`–`000600` | 37 (`2002`–`2079`, inst `2`–`79`) | 600 / 600 | 7,639 | 0 |
| `0005` | 837 / 837 | 640 × 480 | `000001`–`000837` | 103 (`2001`–`2150`, inst `1`–`150`) | 802 / 837 | 7,372 | 0 |
| `0009` | 525 / 525 | 1920 × 1080 | `000001`–`000525` | 26 (`2001`–`2043`, inst `1`–`43`) | 525 / 525 | 5,299 | 0 |
| `0011` | 900 / 900 | 1920 × 1080 | `000001`–`000900` | 62 (`2001`–`2089`, inst `1`–`89`) | 900 / 900 | 9,411 | 0 |
| **Total** | **2,862 / 2,862** | — | — | **228** | **2,827 / 2,862** | **29,721** | **0** |

See [progress](../PROGRESS.md), [status](../STATUS.md), [completed work](../COMPLETED.md), and [remaining work](../REMAINING.md) for current project status and next tasks.
