# MOSEv2 person-filter pilot results

Windows verification on 29 December 2026, branch `research/mosev2-person-filter`. The checkout started at `b810d3565af0d80e0c44eaa0c5a967d7a5bbddd3`.

## Independent calibrated holdout, 30 December 2026

Verified the frozen `calibrated` CPU configuration with a 0.51 person cutoff and a 0.85 review confidence cutoff. The 37 sealed labels, including reviewer provenance, matched the checkpoint. The 20 holdout videos were all complete, and the two error records matched the scored objects. Of 37 targets, 36 were resolved and one was unresolvable. All 37 received a prediction.

| Measure | Verified result |
| --- | ---: |
| True positives / true negatives | 6 / 28 |
| False positives / false negatives | 2 / 0 |
| Accuracy | 34/36 (94.44%) |
| Person precision | 6/8 (75.00%) |
| Person recall | 6/6 (100.00%) |
| Person F1 | 85.71% |
| Abstentions | 0 |
| Targets flagged for review | 24/37 (64.86%) |
| Errors flagged for review | 2/2 |

Both false positives occurred in one video. Targets within a video may share scene conditions and failure modes. The observed 100% recall covers six people. Under an independent binomial model, six successes in six trials give a two-sided exact 95% interval of about 54.1% to 100%, and the video clustering limits that interpretation. One missed person would drop recall to 83.3% on this sample. Precision is based on eight resolved person predictions. The unresolvable target was excluded from performance metrics and included in the review workload. Independent re-labeling, calibration, and accuracy on the remaining videos are still unmeasured.

The local `results/mosev2_person/holdout_snapshot` folder preserves copies of the sealed labels, holdout evaluation, frozen configuration, pilot membership, and pre-full-run manifests. Its `sha256.json` records all six digests. The sealed CSV SHA-256 is `6a75826f59ed42498ef2d9fad189acde853b3b883f362fcf52c5bc38d47c4737` and the evaluation SHA-256 is `71d0e2199f5c41378cc99b7d3ab35a9ee9c822550acaeb003851b1b05abe4a93`. The remaining-video run keeps this holdout outside its training-scope export. [Full-run operating guide](docs/MOSEV2_PERSON_FILTER.md#process-the-remaining-training-videos)

## Production calibrated run

The Windows checkpoint now contains a separate `calibrated` run with person cutoff 0.51, review confidence cutoff 0.85, and `baseline` as the development score source. Registration reused scores for all 80 development videos and 179 targets with zero dataset reads or CLIP inference. The production evaluation reproduced 17 TP, 146 TN, nine FP, three FN, zero abstentions, and 96 targets with review reasons. All 12 classification errors had review reasons. The 96 describes the flags before human review, and the current labels already cover all 179 targets.

A production rerun with the configuration flags omitted restored the saved configuration and skipped all 80 completed videos. It read zero cached scores and reproduced the same output digests. The baseline files and checkpoint rows, manual labels and corrected-label snapshot matched before and after registration. The holdout was unscored at that handoff. Its subsequent independent evaluation is recorded above.

Local output files are `results/mosev2_person/calibrated/manifest.csv`, `manifest.json`, and `evaluation_development.json`. The verification log is `results/mosev2_person/development_thresholds/production_calibrated.log`. The operating guide contains the commands for [blind review and sealing](docs/MOSEV2_PERSON_FILTER.md#blind-holdout-review-and-sealing) and [later holdout evaluation](docs/MOSEV2_PERSON_FILTER.md#calibrated-holdout-evaluation-after-authorization).

## Corrected development evaluation, 30 December 2026

The reviewer identified human annotation errors in the initial pass and replaced it with a complete re-review of all 179 development targets. The read-only checkpoint audit verified 175 resolved labels, including 20 person and 155 non-person, and four unresolvable labels. The recomputed baseline matched the saved development evaluation and its 15 error IDs. The review table stores one current label and provenance record per target.

The corrected labels and their existing reviewer, note and timestamp fields are preserved locally in `results/mosev2_person/development_thresholds/corrected_development_labels.csv`. Snapshot SHA-256 is `b6aaa5351a0c71fa113a73f7fb62a0f729eee902d4b4601d88cf50ff24766dcf`. The checkpoint and original baseline CSV, JSON and evaluation remained byte-for-byte identical during this analysis. Their digests are recorded in `results/mosev2_person/development_thresholds/baseline_input_sha256.json`.

### Baseline and recommended configuration

Use **0.51** as the person score cutoff and **0.85** as the review confidence cutoff for the next independently evaluated configuration. This preserves the baseline's 17 true positives, removes three false positives, and sends all three remaining missed people to human review.

| Measure | Original baseline | Recommended |
| --- | ---: | ---: |
| Person score cutoff | 0.50 | **0.51** |
| Review confidence cutoff | 0.80 | **0.85** |
| True positives | 17 | 17 |
| True negatives | 143 | 146 |
| False positives | 12 | 9 |
| False negatives | 3 | 3 |
| Accuracy | 91.43% | **93.14%** |
| Person precision | 58.62% | **65.38%** |
| Person recall | 85.00% | 85.00% |
| Person F1 | 69.39% | **73.91%** |
| Abstentions | 0 | 0 |
| Targets flagged for review | 76/179 (42.46%) | 96/179 (53.63%) |
| Remaining errors flagged | 14/15 (93.33%) | 12/12 (100%) |
| False negatives flagged | 2/3 | 3/3 |

Automatic metrics use the 175 resolved human labels. Workload counts apply the flags to all 179 targets as if they were awaiting review. The recommended workload is 20 additional targets. A flag routes a case to a reviewer and leaves its automatic decision in the metric counts. Actual review time and realized accuracy after triage were outside this comparison.

### Threshold sweeps

The analysis reuses the stored mean and per-view person scores. It classifies a target as a person when the mean score reaches the person cutoff. Predicted-class support equals the mean person score for person candidates and one minus that score for non-person candidates. Review flags use support below the review cutoff, frame decisions that cross the active person cutoff, a single visible view, small masks, or missing visible evidence.

The person cutoff sweep covered 0.00 to 1.00 in 0.01 steps with the review cutoff fixed at 0.80. With a 50% minimum precision, the highest available recall was 85%. The sweep selected the highest precision at that recall, with ties favoring the lower cutoff. A cutoff of 0.52 tied 0.51. At 0.53 recall dropped to 80%. Lower cutoffs recovered more people at a substantial precision cost.

| Person cutoff | Precision | Recall | False positives | False negatives |
| ---: | ---: | ---: | ---: | ---: |
| 0.15 | 20.20% | 100% | 79 | 0 |
| 0.27 | 32.20% | 95% | 40 | 1 |
| 0.30 | 33.33% | 90% | 36 | 2 |
| 0.50 | 58.62% | 85% | 12 | 3 |
| 0.51 | 65.38% | 85% | 9 | 3 |
| 0.60 | 68.18% | 75% | 7 | 5 |

The separate review sweep covered 0.50 to 1.00 in 0.01 steps at each fixed person cutoff of 0.50 and 0.51. At 0.51, a review cutoff of 0.85 was the lowest tested value to flag every remaining false negative.

| Review confidence cutoff at person cutoff 0.51 | Targets flagged | Errors flagged | False negatives flagged |
| ---: | ---: | ---: | ---: |
| 0.75 | 61 | 9/12 | 2/3 |
| 0.80 | 76 | 11/12 | 2/3 |
| 0.84 | 90 | 11/12 | 2/3 |
| 0.85 | 96 | 12/12 | 3/3 |
| 0.90 | 126 | 12/12 | 3/3 |

The per-target audit covers all 15 baseline errors and 49 saved views. Seven false positives had largest sampled masks below 3,000 pixels, and three had just one visible view. All three false negatives had largest masks above 260,000 pixels. The views support hypotheses involving truncation, occlusion, low detail, ambiguous objects and loss of scene context. [Per-target error analysis](docs/mosev2-development/ERROR_ANALYSIS.md)

The comparison, full sweeps and graphs are saved with the analysis. From the repository root, regenerate them with `.\.venv\Scripts\python.exe -m src.mosev2_thresholds` using the existing environment with Matplotlib. [Comparison CSV](docs/mosev2-development/comparison.csv), [JSON](docs/mosev2-development/threshold_analysis.json), [sweep CSV](docs/mosev2-development/threshold_sweep.csv), [performance comparison](docs/mosev2-development/performance_comparison.png), [threshold trade-offs](docs/mosev2-development/threshold_tradeoffs.png)

## Original development classification run, 29 December 2026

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

## Original manifest and checkpoint recovery audit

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

- The re-review and threshold analysis tests in `.venv-mosev2` passed all five focused tests with `python -m pytest -q tests/test_mosev2_person.py tests/test_mosev2_thresholds.py`. Coverage includes threshold boundaries, review invariance of automatic decisions, development-only reads, preservation of source bytes, and the original classification and checkpoint behavior.
- Repository suite in the existing Windows environment using `python -m pytest -ra` after the fix. **125 passed, 2 skipped** in 172.80 seconds. The scheduler test is opt-in. The real SAM 3.1 test requires a suitable GPU runtime and checkpoint.
- MOSEv2 person-filter suite in `.venv-mosev2` using `python -m pytest -q tests/test_mosev2_person.py`. **3 passed** in 16.93 seconds.
- The synthetic checkpoint test stops during a video, resumes from the last committed video, and verifies that the second completed scoring rerun makes zero scoring calls. The preparation regression test checks that a completed rerun makes zero mask scan calls and reports the reuse explicitly. The synthetic HTTP test exercises label submission and persistence using test fixtures.

## Original browser verification, 29 December 2026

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

The cutoffs were selected on 175 resolved development targets including 20 people. One additional miss changes development recall by five percentage points. Four unresolvable development cases and related targets within videos limit interpretation. The error audit describes plausible contributors from sampled views. Controlled crop, mask or prompt comparisons, human label agreement, manual review of full-run candidates, and tracker evaluation remain open. This development analysis used only saved development scores. The independent holdout results are reported separately above.
