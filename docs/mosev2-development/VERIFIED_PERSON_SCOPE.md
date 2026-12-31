# MOSEv2 uncertainty review and verified person scope

## Sealed uncertainty batch 1

The 100 labels were finalized at `2026-12-30T17:06:39.063964+00:00`. The read-only SQLite integrity and foreign-key checks passed. Saved item IDs, priority ranks 1–100, object keys and view evidence matched the original plan and calibrated checkpoint. The 100 CSV rows matched the SQLite labels, reviewer fields, times, notes and final revisions. The saved reviewer ID was `your-reviewer-id` for all rows. It identifies the local review session and does not establish the reviewer’s identity or independent corroboration. Final revision counts were 98 at revision 1, one at revision 2, and one at revision 4. Review timestamps precede the seal. The checkpoint stores the final revision of each label.

| Artifact | SHA-256 |
| --- | --- |
| `batch_labels.csv` | `99402c18d45e021d731313678865971b5cd1832aadac132d1d6a125267ff6532` |
| `batch_label_receipt.json` | `b597107cdf13e75dfd866bcddda82aeb97cb504c79e4ed50abc0e1a572625e6b` |
| `batch_source.json` | `0b17ba9cce341c59992dc41a13da6981902d741a56cd384aafccda719470f9ea` |
| `uncertain_review_plan.csv` | `be2e842e4e1b4b6003ea59c7ad2b6d3bab890346eb95edbc913f42c0cda3a393` |
| Frozen prediction checkpoint | `25010649b7dc37bd8e673e5c1b69f7df1cbb5b3da77a3fa675f75167c0a0ee27` |

| Frozen CLIP category | Human Person | Human Non-person | Unresolvable |
| --- | ---: | ---: | ---: |
| Person | 9 TP | 33 FP | 8 |
| Non-person | 12 FN | 35 TN | 3 |
| Total | 21 | 68 | 11 |

Review recovered 12 missed person labels across 12 videos. Among the 89 resolved targets, agreement was 49.44% (44/89), person precision 21.43% (9/42), recall 42.86% (9/21), and F1 28.57%. The priority plan selected 50 predictions per model category across 94 videos. The mean person scores were 0.4965–0.5206, around the frozen 0.51 cutoff. Every target was flagged for frame disagreement and confidence below 0.85. These results describe the selected batch. The design intentionally enriches difficult cases and provides no dataset-wide or uncertain-pool estimate.

### Visual review of errors and unresolvable cases

Two representative checkpoint views per case were inspected as masked crops and full-frame overlays, using the lowest and highest saved frame scores. Ranks below refer to the frozen priority plan. The observations describe plausible contributors to the model errors. The sealed category labels were retained.

| Cases | Priority ranks | Observed evidence and likely contributors |
| --- | --- | --- |
| FN, limited body extent | 3, 19, 45, 59, 79 | Rank 3 shows a turned figure with saturated lighting and a fragmented body outline. Ranks 19 and 59 show shoe or leg fragments in animal scenes. Ranks 45 and 79 show isolated hands or forearms, including large masks. Those labels establish human content and warrant an extent check before use in whole-person tracking. |
| FN, small or distant person | 1, 13, 33, 63, 65 | The overhead view (1), walkway with other people (13), crowded hall (33), distant blurred pedestrian (63), and distant child (65) have limited body detail, fragmentation, or a viewpoint that makes the masked silhouette harder to recognize. |
| FN, equipment and fragmented view | 61, 83 | The helmeted figure among motorcycles and the cyclist in red lose visible body extent across views. Bikes, railings, viewpoint and apparent occlusion are plausible contributors. |
| FP, animals and animal fragments | 2, 4, 10, 12, 20, 22, 26, 28, 38, 54, 58, 64, 70, 78, 80, 86, 88, 96, 98 | Primates, poultry, other animals and aquatic shapes can produce upright or limb-like silhouettes. Crossing animals, fencing, branches, darkness, and close-ups remove diagnostic body features. Reflections from wet surfaces or water can change the apparent shape. |
| FP, manufactured objects and scene details | 14, 24, 30, 32, 34, 42, 44, 50, 66, 68, 72, 74, 90, 94 | Context exposed a bottle and retail packaging, a scooter or vehicle parts, architectural details, a gate bar, a piece of fruit, a notice, a soccer ball and a human-like toy. Some small or blurred colored patches had little recognizable detail in isolation. Highlights, perspective and human-shaped contours are plausible contributors. |
| Unresolvable | 16, 36, 39, 46, 48, 52, 60, 62, 67, 76, 85 | Distant sailing or cycling scenes, blurred colored patches, footwear-like shapes, and tiny fragments near a horse or vehicle leave the target identity ambiguous. Nearby people or human-like shapes provide context, but the masked instance itself remains ambiguous. |

## Holdout-free training scope

The separate manifest retains all 7,594 annotated objects from 3,646 eligible-scope videos. It excludes all 20 independent holdout videos by ID, including all 37 of their annotated objects. The original model score, predicted category, review flags and prior verification fields are retained. Fields prefixed `frozen_` describe the published classification state. The `human_label`, `label_source`, and `disposition` fields describe the consolidated state. Reviewer, timestamp, and available revision and note accompany the human labels.

| Disposition | Development re-review | Confident audit | Uncertainty batch 1 | Total |
| --- | ---: | ---: | ---: | ---: |
| Human-confirmed person | 20 | 57 | 21 | 98 |
| Human-confirmed non-person | 155 | 62 | 68 | 285 |
| Human unresolvable | 4 | 1 | 11 | 16 |
| Unverified high-confidence candidate | 0 | 0 | 0 | 3,324 |
| Unreviewed uncertain candidate | 0 | 0 | 0 | 3,871 |

`person_track_eligible` gates selection to the 98 human-confirmed person labels. It indicates eligibility for screening. Whole-person extent, visible-person completeness, and suitability for a specific experiment still require review. Split by video for any future fitting or evaluation. The development, audit and prioritized-batch sources serve different purposes and remain identified.

## Track geometry and temporal visibility

The analysis read indexed masks for the 98 confirmed tracks in 94 videos. It checked the RGB filenames and annotation timeline for those videos and matched each visible-frame count against the frozen checkpoint. A track is a video-local instance ID. Counts and interval endpoints refer to annotated-frame order. The analysis makes no seconds conversion or cross-video identity claim.

| Per-track statistic | Minimum | 25th percentile | Median | 75th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Annotated clip frames | 3 | 43 | 91.5 | 124 | 646 |
| Visible mask frames | 3 | 29.25 | 62.5 | 85.25 | 489 |
| First-to-last visible span, inclusive | 3 | 40 | 77 | 114.5 | 646 |
| Fraction visible over clip | 4.0% | 50.3% | 74.1% | 98.3% | 100% |
| Fraction visible within span | 19.6% | 64.5% | 84.3% | 100% | 100% |
| Longest consecutive visible run | 3 | 17.25 | 35 | 60.75 | 489 |
| Median positive mask area, pixels | 400.5 | 1,822.6 | 6,087.5 | 29,930.9 | 512,574 |
| Largest to smallest positive area ratio | 1.0× | 7.5× | 31.2× | 121.1× | 2,826.4× |

There were 6,906 visible track-frame observations out of 10,839 across clips (63.71%), and 69.00% were visible within the pooled first-to-last spans. No confirmed track had a leading absence on the annotated timeline. Twenty-four tracks had a trailing absence. Three videos contained simultaneously visible confirmed people, and only one of those three had resolved person/non-person labels for every annotated target. Fifty-seven of the 94 videos had every annotated target resolved. Other visible people may still lack a MOSEv2 instance ID.

| Candidate event | Events | Tracks | Event length in annotated frames | Frames from pre-event to next visible or recovered observation |
| --- | ---: | ---: | --- | --- |
| Complete visibility gap | 188 | 67 | 1–352, median 5 | 2–353, median 6 |
| Partial mask-area dip | 21 | 15 | 2–8, median 2 | 3–9, median 3 |

A complete-gap proxy is a run of zero target pixels bounded by nonzero masks. Of the 188 such runs, 69 lasted 1–3 frames, 58 lasted 4–10, and 61 lasted more than 10. Leading and trailing absence is excluded from these counts. A partial-area proxy is a run of at least two consecutive positive masks at or below 50% of that track’s median positive area, bounded by masks at or above 75% of the median. “Recovered” for a partial event means recovered mask area. Gap counts and endpoints establish disappearance and reappearance of the annotated instance. They can also reflect leaving and returning, camera motion, or annotation coverage. Area dips can reflect pose, distance, framing or mask quality. This analysis includes no human-confirmed occlusion annotations.

## Readiness and next review

The subset is sufficient for preliminary pretrained smoke runs of SAM 3.1, ViT-B/16 and Kalman association on a small screened set. It supports dataset and ID integration checks, visible-mask comparisons, and qualitative tracing across short and long gaps. Keep the same inputs for native SAM and the appearance/motion ablations and use the project’s existing GPU preflight. No model or experiment was run for this analysis. [Tracking specification](../SAM31_VIT_KALMAN_RESEARCH_SPEC.md)

Three co-visible videos give little coverage for multi-person identity switches. The verified subset also mixes source-selection processes and lacks independently checked full-person extent, annotation completeness and occlusion type. It cannot support a defensible dataset-wide accuracy estimate, an occlusion-recovery benchmark, or a conclusion about multi-person tracking gains on its own.

1. For more multi-person tracks, start with the 43 eligible-scope videos that each have at least two of the 431 remaining high-confidence predicted-person candidates. Blind-review every annotated target in each chosen video and check for simultaneous people and whole-person extent. This groups work by video and can surface missed co-occurring tracks.
2. For hard examples and recall, take a separate blind tranche from the 2,576 unreviewed uncertain predicted non-persons, starting with existing frame-disagreement ranks near 0.51. Retain a smaller predicted-person tranche for false-positive checks. Batch 1 recovered 12 missed humans from 50 predicted non-persons and confirmed nine from 50 predicted persons. Use those observations to prioritize review, without projecting yield to future batches.
3. For an occlusion study, take a small spread of gap lengths and area dips from several videos and have a reviewer inspect full frames before, during and after each interval. Record partial and complete occlusion separately from exit/re-entry, missing mask evidence and unclear cases. Screen for whole-person extent and annotate or account for missing people before multi-target scoring. Reserve distinct videos for subsequent evaluation and keep the 20 existing holdout videos excluded from fitting and training selection.

The frozen video batches, occlusion sample and screened smoke clips are available in the [tracking verification stage](../MOSEV2_TRACKING_VERIFICATION.md).

## Reproduce the local exports

```powershell
Set-Location 'C:\Users\shiva\OneDrive\Desktop\Research'
& .\.venv-mosev2\Scripts\python.exe -m src.mosev2_person_scope
```

The command uses the saved predictions and reads the original masks. It writes these derived files under `results/mosev2_person/verified_person_scope/`:

- `person_training_scope.csv` and `person_training_scope.json` for the frozen prediction, human label state, eligibility and provenance.
- `uncertainty_batch_01_comparison.csv` for the rank-by-rank comparison.
- `confirmed_person_tracks.csv` and `confirmed_person_videos.csv` for track and video summaries.
- `person_frame_visibility.csv` and `person_visibility_events.csv` for pixel counts and proxy intervals.
- `summary.json` for aggregate counts and the input and output SHA-256 hashes.
