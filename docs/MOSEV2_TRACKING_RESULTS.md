# MOSEv2 sealed tracking reviews and diagnostic transfer

## Verified review results

Both SQLite checkpoints passed integrity and foreign-key checks in read-only mode. Their targets, evidence, dataset metadata and review order matched the frozen selection. Every CSV row matched the sealed checkpoint, including reviewer, note, timestamp and revision. The recorded reviewer ID is `your-reviewer-id` in both exports. It identifies the local review session. The latest revision of each label is retained. All 11 tracked source artifact hashes matched before and after preparation.

| Verification artifact | Extent batch 1 | Occlusion review |
| --- | --- | --- |
| Sealed (UTC) | `2026-12-31T07:39:10.773622+00:00` | `2026-12-31T16:32:41.651082+00:00` |
| Final revisions | 60 at revision 1, one at revision 5 | 15 at revision 1, two at revision 2, one at revision 3 |
| Label CSV SHA-256 | `42895d313f6447ea67a55cda6e8d81f2a9b9607e8a3e386f0ff270ccabaadd3b` | `dde65d5f277fdd3a7792fe4e34aabb82fc325d7831ab4c05caa0e060c982319b` |
| Receipt SHA-256 | `427c986203bd025b64634dd406230ade5986879a917f0c7202fa9f5bc2d62eb4` | `79d48c5020759e061fb5e4e9e05db7c16a6776e661530522ac964bdb73c1578c` |
| Logical SQLite dump SHA-256 | `7bd184d6f10f223a9c5472e447913348d10d5ead4432f86ee3bdc00a7d2f5327` | `6fc05012cb62faf17d79a4dd6fcc21ee6db0a0262079d31eb826d49ee6190d5c` |

| Extent decision | Objects |
| --- | ---: |
| Whole person | 19 |
| Partially visible person | 11 |
| Isolated body part | 5 |
| Non-person | 25 |
| Unresolvable | 1 |
| **Total across 10 videos** | **61** |

| Occlusion decision | Sealed events | Eligible for confirmed-occlusion metrics |
| --- | ---: | ---: |
| Partial occlusion | 4 | 4 |
| Complete occlusion | 4 | 3 |
| Exit and re-entry | 2 | 0 |
| Annotation gap or mask error | 6 | 0 |
| Unclear | 2 | 0 |
| **Total** | **18** | **7** |

The occlusion review used **AI-assisted visual interpretation followed by human decisions**. Its results cannot establish independent human agreement. One sealed complete-occlusion decision, `3sjgaexp/1` at frame `00062`, carries a note explicitly stating that an occlusion and a mask error could not be distinguished. The full manifest preserves both the category and note. The seven-event metrics subset excludes that case alongside the unclear, mask-error and exit decisions.

Event endpoints mark the reviewed proxy intervals. They come from the indexed-mask timeline and have no separate frame-by-frame human boundary annotation. These 18 targeted cases provide diagnostic examples. They do not estimate occlusion prevalence or tracker recovery performance.

## Derived scope and outputs

The extent decisions add **28 newly eligible person instances**. An earlier category-confirmed person, `77110e80/4`, is now excluded from whole-instance tracking selection because the extent review identified an isolated body part. Its original sealed category remains in the manifest. The enriched inventory covers **7,594 objects**, with 125 track-eligible instances before applying the dedicated tracking evaluation reserve. The selection manifest contains **117 eligible tracks across 93 videos** after excluding the eight reserve videos. All 20 independent classification holdout videos are excluded. Older category-only person decisions still require extent screening for formal whole-person evaluation.

Generated evidence lives under `results/mosev2_person/tracking_verification/verified_results/`.

| Output | Purpose |
| --- | --- |
| `summary.json` | Counts, review provenance and input and output hashes |
| `person_training_scope_with_extent.csv` and `.json` | Full inventory with separate category and extent decisions, including extent reviewer, timestamp, note and revision |
| `person_track_manifest.csv` and `.json` | Tracking-eligible instances outside the eight-video reserve and 20-video classification holdout |
| `occlusion_event_manifest.csv` and `.json` | All sealed event decisions, review method and metrics eligibility |
| `confirmed_occlusion_events.csv` and `.json` | Seven reviewed partial or complete events eligible for confirmed-occlusion metrics |
| `diagnostic_clips.json` | Original frame ranges and local reference IDs for the smoke clips |
| `mosev2_diagnostic_rgb.zip` | RGB-only transfer with a per-frame hash manifest |

## Screened clips and transfer

All three windows have 24 decoded RGB/mask pairs. Every selected reference has a mask on the first frame of its window. Use the archive from the local results directory. It contains **72 JPEGs** and a small manifest, totaling **20,407,182 bytes**. It contains zero masks, checkpoints, label notes, or holdout/reserve frames.

| Clip | Original JPEG range | Diagnostic use |
| --- | --- | --- |
| `b6w8eb8d` | `00000.jpg`–`00023.jpg` | Two extent-reviewed whole-person references playing football, co-visible in every frame |
| `cftszh8m` | `00000.jpg`–`00023.jpg` | Two pedestrian references and an AI-assisted, human-decided partial occlusion during passing traffic |
| `83y40rzo` | `00024.jpg`–`00047.jpg` | A distant reference before and after an AI-assisted, human-decided complete occlusion |

To regenerate the transfer on Windows without writing to the source dataset, run:

```powershell
Set-Location 'C:\Users\shiva\OneDrive\Desktop\Research'
& .\.venv-mosev2\Scripts\python.exe -m src.mosev2_tracking_results
Get-FileHash -Algorithm SHA256 .\results\mosev2_person\tracking_verification\verified_results\mosev2_diagnostic_rgb.zip
```

Expected archive SHA-256 is `b92cf70a645e960ee5d71a9d257dc6ce360af7de21cea811771174cd62c7973e`. Use the Colab Files pane to upload this ZIP alone to `/content/mosev2_diagnostic_rgb.zip`. The notebook checks the ZIP digest, rejects extra members, and checks every JPEG digest during extraction. The dataset and ZIP stay outside Git. [MOSEv2 acquisition and license notes](MOSEV2_DOWNLOAD_SETUP.md#verified-source-and-license) · [Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Colab GPU execution plan

Open [the MOSEv2 Colab notebook](https://colab.research.google.com/github/Shivam-9211/research/blob/research/mosev2-person-filter/notebooks/mosev2_tracking_colab.ipynb), connect a GPU runtime and use the verified ZIP. The notebook provisions Python 3.12, paired PyTorch 2.10/Torchvision 0.25 CUDA 12.8 wheels, and SAM 3.1 pinned to `8a0d491a3db545df8ef4a72893a01dbb5de8a33d`. It selects standard attention via an isolated config overlay. Register `HF_TOKEN` as a Colab secret after obtaining gated model access. [Meta setup](https://github.com/facebookresearch/sam3#installation) · [Pinned predictor](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/sam3/model_builder.py) · [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v2100) · [Gated checkpoint](https://huggingface.co/facebook/sam3.1)

Run the preflight first and stop if it fails. It reports the GPU, build, pinned install revision and checkpoint hash. Then run a 12-frame live native check followed by one native SAM pass per 24-frame clip. The A–E commands reuse the native observation cache for appearance, motion, fixed fusion and adaptive fusion. This keeps detector observations identical for comparisons. For example, inside the provisioned repository on the GPU host with the notebook's paths:

```bash
set -euo pipefail
: "${RUN_DIR:?Set this to the run directory printed by the notebook}"
cd /content/mosev2-research
PY=/content/mosev2-sam31-venv/bin/python
CFG="$RUN_DIR/sam31_colab.yaml"
CLIP=/content/mosev2-diagnostic-data/frames/b6w8eb8d
OUT="$RUN_DIR/b6w8eb8d"

"$PY" -m src.main preflight-sam31 --config "$CFG" --device cuda --checksum
"$PY" -m src.main track-sam31 "$CLIP" --config "$CFG" --device cuda --ablation A \
  --start-frame 0 --max-frames 24 --save-masks --output "$OUT/native" \
  --save-sam-cache "$OUT/sam31_observations.npz"
"$PY" -m src.main ablate-sam31 "$CLIP" --config "$CFG" --device cuda --start-frame 0 --max-frames 24 \
  --from-sam-cache "$OUT/sam31_observations.npz" --modes A B C D E --save-masks --output "$OUT/ablations"
```

`RUN_DIR` is the run directory created by the notebook. Mode A is native SAM, B adds appearance, C adds Kalman motion, D uses fixed fusion, and E uses occlusion-adaptive fusion. Inspect measured masks, IDs, visibility flags and peak memory from a real run. Additional people can lack annotation IDs, so these runs omit exhaustive false-positive and tracking-accuracy scoring. The transfer, notebook syntax and CPU-side frame intake were verified locally. Live GPU execution and its results remain pending.
