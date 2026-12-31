# MOSEv2 multi-person and occlusion verification

The first extent batch and occlusion review are now sealed. See the [verified results and Colab diagnostic handoff](MOSEV2_TRACKING_RESULTS.md).

## Frozen selection

The Windows preparation matched the verified person-scope hashes and frozen prediction checkpoint. It checked the 0.51 person and 0.85 review cutoffs and matched the split, exclusion CSV and manifest on all 20 independent classification holdout IDs. It verified that every selected video includes every positive instance ID from its MOSEv2 metadata and checkpoint. The new plan is `results/mosev2_person/tracking_verification/selection.json` with SHA-256 `1bbcff30496655f79e95d2da9eeb8dfa2b9a1c747f4dee0131c343790c6dae09`.

The **43 videos** each contain at least two **unreviewed** high-confidence person predictions. They contain **248 annotated objects** requiring a new extent decision, including nine with an earlier sealed category decision. The other 239 have no prior category label in the verified person scope. A stable, versioned order freezes video membership and batch boundaries. Object order within a video follows its numeric mask IDs.

| Batch | Videos | Objects to review | Objects with a prior category label |
| --- | ---: | ---: | ---: |
| 1 | 10 | 61 | 3 |
| 2 | 10 | 55 | 2 |
| 3 | 10 | 56 | 2 |
| 4 | 10 | 45 | 1 |
| 5 | 3 | 31 | 1 |
| Total | 43 | 248 | 9 |

## Open the review interfaces on Windows

From a PowerShell window, open the first extent batch.

```powershell
Set-Location 'C:\Users\shiva\OneDrive\Desktop\Research'
$py = '.\.venv-mosev2\Scripts\python.exe'
& $py -m src.mosev2_tracking_review review-videos --batch 1 --reviewer 'your-reviewer-id' --port 8768
```

Open [video extent review](http://127.0.0.1:8768/). The video bar shows saved objects per video. Click a video to jump to its first unfinished object, or select any object in the current video to revisit it. The interface shows the highlighted target and an isolated crop from the checkpointed views. It withholds model predictions, confidence scores and prior category decisions. Keep the classification viewer and selection file closed while reviewing.

| Extent label | Use when |
| --- | --- |
| Whole person | At least one view shows the annotated person substantially in full. |
| Partially visible person | The target is identifiable as a person but the views show only part of their extent due to framing, obstruction or limited mask coverage. |
| Isolated body part | The annotated target is itself a hand, foot, limb or another isolated part. |
| Non-person | The annotated target is an animal, object or other distinguishable non-person. |
| Unresolvable | The target or extent remains ambiguous after inspecting the available views. |

Use the note field for ambiguous extent, suspected identity changes or visible people without annotated IDs. An unannotated person is outside the object-label form. The note preserves evidence for later coverage annotation.

Open the event review from a second PowerShell window.

```powershell
Set-Location 'C:\Users\shiva\OneDrive\Desktop\Research'
$py = '.\.venv-mosev2\Scripts\python.exe'
& $py -m src.mosev2_tracking_review review-occlusion --reviewer 'your-reviewer-id' --port 8769
```

Open [occlusion review](http://127.0.0.1:8769/). Each figure shows unmodified RGB on the left and its indexed-mask overlay on the right. Use **Before**, **First during** and **First after** to jump to phases. Use the numbered pages to inspect every consecutive annotated frame, including the interiors of longer events. Each window includes up to three frames on either side, clipped at video boundaries. Click a figure to enlarge the comparison. The page omits the proxy type and the original classifier fields.

| Event label | Use when |
| --- | --- |
| Partial occlusion | An intervening object or person hides part of the target while the target remains visibly identifiable. |
| Complete occlusion | Evidence places the person behind an obstruction while fully hidden, with consistent identity on reappearance. |
| Exit and re-entry | The person leaves the frame or observable scene and later returns. |
| Annotation gap or mask error | RGB still shows the person while the indexed mask is missing, belongs to another target or is visibly inconsistent with the person. |
| Unclear event | The person, cause or identity continuity cannot be established, including apparent scale or pose changes without sufficient evidence of occlusion. |

Record relevant frames and any mixed causes in the note. The label describes the reviewed candidate interval. Confirmed temporal boundaries for a benchmark would require a separate pass. A zero mask by itself is insufficient evidence of complete occlusion.

Both interfaces save explicitly submitted labels in their own SQLite checkpoints. Use **Resume pending** after a restart. Reviewers can correct saved labels before explicit finalization. Finalization requires every item in that batch, then exports `labels.csv` and `label_receipt.json` beside the SQLite file. The selection digest, reviewer, timestamp and revision link the exports to the frozen plan. To open later extent batches, change `--batch 1` to the desired value. When needed, these commands verify preparation or regenerate an already-finalized export.

```powershell
& $py -m src.mosev2_tracking_review prepare
& $py -m src.mosev2_tracking_review export extent --batch 1
& $py -m src.mosev2_tracking_review export occlusion
```

## Occlusion sample

The 18 proxy events cover 18 videos. The frozen sample draws 12 internal gaps, four each of lengths 1–3, 4–10, and over 10 annotated frames. It adds six area dips, three each of lengths 2–3 and 4 or more frames. Candidate durations span 1–91 frames. Selection uses a stable ordering within strata and prioritizes distinct videos. This coverage-oriented set supports event verification and procedure development. It does not estimate population occlusion rates. Both review stores start with zero new labels.

## Screened smoke clips and future evaluation reserve

The plan contains three 24-frame windows, for 72 RGB frame references and six previously confirmed person instance IDs. The selection uses existing dataset directories and mask IDs in place. All 72 RGB/mask pairs decoded with matching dimensions. Six sampled original frames and their mask overlays per window were visually checked for usable target evidence and distinct tracking conditions.

| Video | Frame range | Reference IDs | Screened use |
| --- | --- | --- | --- |
| `3y94xk68` | `00000.jpg`–`00023.jpg` | 1 | One reference is visible in 19 frames, with a visibility interruption when the shot changes. |
| `cftszh8m` | `00000.jpg`–`00023.jpg` | 1, 2 | Two pedestrian references are co-visible in 23 frames, with a vehicle crossing in front. |
| `ojjqpt11` | `00000.jpg`–`00023.jpg` | 1, 2, 3 | Three small pedestrian reference masks are co-visible in all 24 frames of a crowded overhead crossing. |

These are diagnostic windows. Reference IDs identify the existing annotated people, and other visible people may be unannotated. Do not score additional detections as false positives or infer exhaustive negatives from these windows. The screening assigned no extent or occlusion labels.

Eight distinct videos are reserved for future tracking evaluation. Five have internal gap proxies and three do not. Every annotated target in the reserved clips has a resolved category, and their confirmed person labels come from the confident audit. The reservation excludes the 80 development videos, all 43 extent-review videos, the event review sample, the three smoke clips and all 20 independent classification holdout videos. Leave the reserve out of parameter selection. Its person extent, occlusion and annotation coverage require independent checks before evaluation.

## GPU execution plan

Meta specifies Python 3.12+, PyTorch 2.7+, and a CUDA-capable GPU with CUDA 12.6 or newer for the SAM repository. SAM 3.1 Object Multiplex also needs a code revision supporting the 3.1 predictor and access to its gated checkpoint. Use a paired CUDA build of PyTorch and Torchvision for the pretrained ViT-B/16 encoder. [Meta installation requirements](https://github.com/facebookresearch/sam3#installation) · [SAM 3.1 release](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) · [Gated checkpoint](https://huggingface.co/facebook/sam3.1)

On this Windows host, `nvidia-smi` detected an RTX 3050 Laptop GPU with 4,096 MiB VRAM and driver 566.07. Local preflight reported Python 3.10.11, PyTorch 2.5.1+cpu, CUDA unavailable to PyTorch, and no installed `sam3` package or SAM 3.1 checkpoint. Use an isolated Linux or WSL2 GPU environment with headroom, preferably a 24 GiB GPU for the first run. That capacity is a planning choice. Record measured peak allocation and any memory failures. [Project GPU setup](sam31_setup.md)

On the GPU host, expose the same MOSEv2 `JPEGImages` directory and set `MOSEV2_TRAIN_IMAGES` to its path. Run preflight and record the checkpoint hash, SAM package revision, driver, CUDA build, and GPU. Stop on a failing preflight. The commands below are for the later authorized smoke run.

```bash
set -euo pipefail
: "${MOSEV2_TRAIN_IMAGES:?Set this to the MOSEv2 training JPEGImages directory}"
python -m src.main preflight-sam31 --config configs/sam31_vit_kalman.yaml --device cuda --checksum
smoke_root=results/mosev2_person/tracking_smoke
mkdir -p "$smoke_root"

python -m src.main track-sam31 "$MOSEV2_TRAIN_IMAGES/3y94xk68" \
  --config configs/sam31_vit_kalman.yaml --device cuda --ablation A \
  --start-frame 0 --max-frames 12 --output "$smoke_root/preflight_clip"

for clip in 3y94xk68 cftszh8m ojjqpt11; do
  python -m src.main track-sam31 "$MOSEV2_TRAIN_IMAGES/$clip" \
    --config configs/sam31_vit_kalman.yaml --device cuda --ablation A \
    --start-frame 0 --max-frames 24 --save-masks --output "$smoke_root/$clip/native" \
    --save-sam-cache "$smoke_root/$clip/sam31.npz"
  python -m src.main ablate-sam31 "$MOSEV2_TRAIN_IMAGES/$clip" \
    --config configs/sam31_vit_kalman.yaml --device cuda \
    --start-frame 0 --max-frames 24 --modes A B C D E --save-masks \
    --from-sam-cache "$smoke_root/$clip/sam31.npz" --output "$smoke_root/$clip/ablations"
done
```

Verify that each run emits exactly the selected frame count, that person detections and masks appear on visible references, that cached observations match clip order, and that appearance and motion variants produce valid, persistent IDs. Inspect gaps qualitatively and verify that prediction-only tracks do not emit visible masks. Log run files, wall time and peak GPU memory. Use the same SAM observations across ablations and keep the prompt free of ground-truth masks. No live GPU inference or model training was run while preparing this stage.
