# MOSEv2 person-filter pilot results

Windows verification on 29 December 2026, branch `research/mosev2-person-filter`. The checkout started at `b810d3565af0d80e0c44eaa0c5a967d7a5bbddd3`.

## Development classification results

The `baseline` run started with zero completed videos and exited successfully in 160.85 seconds. The preparation and classification logs recorded zero processing errors.

| Measure | Count |
| --- | ---: |
| Videos processed by CLIP | 80 |
| Annotated instances processed | 179 |
| Person candidates | 32 |
| Non-person candidates | 147 |
| Uncertain predictions | 76 |
| Abstentions | 0 |
| Processing errors | 0 |
| Holdout predictions | 0 |

The 76 uncertain predictions are included in the two candidate counts. Review flags can co-occur. The run recorded 70 low-confidence flags, 45 frame disagreements, five single-view targets and one small-mask flag. CLIP scored 685 sampled views. Per-target confidence ranged from 0.503108 to 0.995033. These are uncalibrated model scores.

## Manifests and checkpoint recovery

SQLite integrity and foreign-key checks passed. The two manifests agreed field by field and matched the checkpoint and the complete 179-target development key set from the pinned metadata. The audit found zero missing or duplicate keys. It recomputed candidate categories, confidence and review flags from the finite per-view scores and verified each sampled frame reference against the metadata. The database contained 216 prepared targets, 179 development predictions and zero predictions for holdout or any video outside the pilot.

On the completed Windows data, rerunning the preparation and scoring entry points reported `100 checkpointed, 0 newly scanned` and `80/80 videos already scored`. Guards confirmed zero mask rescans, zero crop reads and zero model loads. The logical SQLite snapshot and all three output digests were identical before and after recovery.

| Output | SHA-256 |
| --- | --- |
| `pilot_split.json` | `cb0e79e6cde407a66f43b968ea8a08c8855bf46cddef5e272953335fc9949eaf` |
| `baseline/manifest.json` | `a0b2c8d40d0a54452f9284b429dda5f1120e9238e7da4c212913cf854d39c647` |
| `baseline/manifest.csv` | `f41811e22f0d6f87374978d73ecd4cd524e6e0b879a4c48a296005ebc272fa51` |

## Pilot split and preparation

The Windows checkpoint search found no previous person-filter run. Preparation exited successfully and committed all 100 pilot videos using seed `20261222`. Both pilot subsets come from the official training split. The frozen JSON and SQLite membership were checked against the seeded selection from the pinned metadata. Development and holdout share zero video IDs.

| Pilot subset | Prepared videos | Annotated targets | Metadata frame pairs |
| --- | ---: | ---: | ---: |
| Development | 80 | 179 | 8,073 |
| Independent holdout | 20 | 37 | 1,855 |
| Total | 100 | 216 | 9,928 |

## CPU environment

The host runs Windows 11 Home Single Language, build 26300, with an Intel Core i5-13420H and 16 GiB of installed RAM. The existing `.venv` had Python 3.10.11 and CPU PyTorch but lacked OpenCLIP. The pilot uses the dedicated `.venv-mosev2` environment created with Python 3.10.11.

| Component | Verified version |
| --- | --- |
| PyTorch | `2.5.1+cpu` |
| Torchvision | `0.20.1+cpu` |
| NumPy | `1.26.4` |
| Pillow | `11.3.0` |
| OpenCLIP | `2.32.0` |
| Hugging Face Hub | `2.8.0` |
| Safetensors | `0.8.0` |

`pip check` reported no broken requirements. PyTorch reported a CPU build and `torch.cuda.is_available() == False`. The baseline uses OpenAI CLIP ViT-B/32, four CPU threads, up to four visible views per target, and a 0.80 review cutoff. Person candidates use a mean person score of at least 0.50.

The cached `open_clip_model.safetensors` at revision `a6f597a30f7b82c51704746581f9a4e41421e878` matched the published 605,143,284-byte size and SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. Scoring uses the verified local cache in offline mode. [Pinned model metadata](https://huggingface.co/api/models/timm/vit_base_patch32_clip_224.openai/revision/a6f597a30f7b82c51704746581f9a4e41421e878?blobs=true)

## Archive integrity

Read-only hashing verified the exact byte length and SHA-256 of all eight files in [the pinned release manifest](scripts/dataset/dataset_manifest.json). The four main archive hashes also matched the verified `SHA256SUMS` file. The dataset revision is `24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704`. The archives are under `%LOCALAPPDATA%\Research\MOSEv2\archives`.

| File | Bytes | Verified SHA-256 |
| --- | ---: | --- |
| `train.tar.gz.aa` | 21,474,836,480 | `d1bdbd3e7a665b63aaf90db87f1a4e1133430e1c23b5bf86e110e8807688bfe5` |
| `train.tar.gz.ab` | 21,474,836,480 | `a9baa1c92ec4be37efdf8a054e93fc8107e28223b8ff313d24a59b8c3fe4a87c` |
| `train.tar.gz.ac` | 15,035,806,516 | `ef8abb89a35267a74c1a9f3c6b00079e2ee9e344cd9dad98d062e5a072c97899` |
| `valid.tar.gz` | 26,743,755,471 | `0677ff50022ac704aa40efa8aac5a1fe75565911835c702e7d40785ac495a38c` |
| `meta_train.json` | 7,306,942 | `f8ac45f8563f22588ca0e275cbd04c307346db5a46d7a11fdd2b3ff1eaebbec2` |
| `meta_valid.json` | 1,483,604 | `22ee710d461a6e9b276c619360a0c758cef0fd95b505ce974dd86f21f552843e` |
| `SHA256SUMS` | 325 | `9b8d73807ce34aa9497ada28f8ac318b204b5611616979fad9306463c677a1dc` |
| `sample_submission_mosev2_valid.zip` | 70,246,389 | `451a06ae953b7d862a2e18ebaaf05187132aeb31cbe3fff8534ec66761466fa3` |

The four main archives totaled 84,729,234,947 bytes. All eight files totaled 84,808,272,207 bytes.

## Extracted dataset

The nested layouts `extracted/train/train` and `extracted/valid/valid` each contain `JPEGImages` and `Annotations`. Both outer extraction markers match the pinned revision. Each split's video directory names matched its metadata exactly. The official train and validation splits share zero video IDs.

| Official split | Videos | Metadata instance IDs | RGB JPEGs | Indexed PNGs | Decoded RGB/mask pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3,666 | 7,631 | 311,843 | 311,843 | 24 |
| Validation | 433 | 575 | 66,526 | 433 | 8 |

Every expected filename was present across both splits, with zero extra image or mask files. The validation release supplies the first-frame annotation only. All 433 local validation annotation directories contain exactly the expected `00000.png`. [MOSEv2 release site](https://mose.video/index.html)

The read-only inventory checked all filenames and a deterministic pixel sample across eight videos per split. The sampled JPEGs decoded in RGB mode. All sampled masks were palette-indexed PNGs whose numeric IDs belonged to their video metadata or background. Each sampled pair matched the metadata dimensions. Pixel checks covered the sampled pairs and the pilot evidence.

## Local output paths

Paths are relative to the repository root.

| Path | Purpose |
| --- | --- |
| `results/mosev2_person/checkpoints.sqlite3` | Pilot evidence, committed development predictions and the manual review table |
| `results/mosev2_person/pilot_split.json` | Frozen split and training metadata digest |
| `results/mosev2_person/baseline/manifest.csv` | Baseline development candidates in tabular form |
| `results/mosev2_person/baseline/manifest.json` | Baseline development candidates and scoring configuration |
| `results/mosev2_person/weights/` | Verified local CLIP checkpoint cache |
| `results/mosev2_verification/` | Local verification scripts and Windows audit logs |

## Automated tests

- Repository suite in the existing Windows environment using `python -m pytest -ra` after the fix. **125 passed, 2 skipped** in 172.80 seconds. The scheduler test is opt-in. The real SAM 3.1 test requires a suitable GPU runtime and checkpoint.
- MOSEv2 person-filter suite in `.venv-mosev2` using `python -m pytest -q tests/test_mosev2_person.py`. **3 passed** in 16.93 seconds.
- The synthetic checkpoint test stops during a video, resumes from the last committed video, and verifies that the second completed scoring rerun makes zero scoring calls. The preparation regression test checks that a completed rerun makes zero mask scan calls and reports the reuse explicitly. The synthetic HTTP test exercises label submission and persistence using test fixtures.

## Human verification

Chrome `159.0.8154.113` rendered four real development targets on Windows. **Pending** opened `pjc50hsl/1` and advanced to `1f9dul1j/1`. **All targets** opened `ae42601c/1`, and **Uncertain** opened `w2bt6b8j/1`. All 16 requested images with overlays and crops rendered. The form controls were present, an invalid submission returned HTTP 403, and a holdout image request from the development reviewer returned HTTP 404. The production review table contained zero labels after the check.

From the repository root, use a stable reviewer ID and keep the terminal open while reviewing.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_person --run baseline review development --reviewer "your-stable-reviewer-id" --port 8765
```

1. Open [the local development reviewer](http://127.0.0.1:8765/) while the server is running. **Pending** contains all unlabeled targets. **Uncertain** opens the flagged subset. **All targets** includes high-confidence candidates and saved labels.
2. Check the video and object IDs, then inspect each available view. The left panel shows the target highlighted in the full frame and the right panel isolates the same target. Use the image evidence to decide the category. Label a human as **Person**, including partial visibility. Use **Non-person** for objects such as dolls, mannequins and statues. Use **Unresolvable** when the track evidence is insufficient. An optional note can record the reason.
3. Select a category to save the label and advance. **Previous** and **Next** navigate without saving. Use **All targets** to revisit a label. Review the full development queue for coverage across both candidate categories and confidence levels.
4. Stop the server with Ctrl+C, then refresh the manifests and compute development metrics for the reviewed targets.

```powershell
& $py -m src.mosev2_person --run baseline export
& $py -m src.mosev2_person --run baseline evaluate development
```

## Pending research

The production manual label table is empty at this handoff. Human development verification and the corresponding accuracy, false-positive, false-negative and abstention analysis remain pending. After development review, the research protocol calls for selecting the scoring configuration, completing and sealing the independent holdout labels, and separately authorizing holdout scoring. Full-dataset classification, tracker evaluation and model training are later research stages.
