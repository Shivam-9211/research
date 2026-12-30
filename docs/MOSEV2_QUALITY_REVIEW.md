# MOSEv2 human quality review

The full run at `2224a3011afa1d3ee448b02eceac5c064c95b47f` was checked against the published report, seven artifact SHA-256 digests, and all 7,631 manifest entries across 3,666 completed videos. The report SHA-256 is `8da3555ecaff81a5fc92ea124dd663899bd14303740eae2cded1be24e0c371eb`. The prediction checkpoint SHA-256 at verification is `25010649b7dc37bd8e673e5c1b69f7df1cbb5b3da77a3fa675f75167c0a0ee27`. The audit uses the existing calibration at 0.51 for person decisions and 0.85 for review confidence. [Published full-run report](../MOSEV2_FULL_RESULTS.md)

## Open the blind audit

The confident audit has been finalized. Read the [verified results, three case analyses, and statistical limitations](mosev2-development/CONFIDENT_AUDIT_RESULTS.md). The following commands document the original audit workflow.

Run from the repository root in PowerShell. Preparation has already been run on the Windows host. The first command initializes or rechecks the same audit sample and review plan when reproducing the setup.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_audit prepare
& $py -m src.mosev2_audit review --reviewer "your-stable-reviewer-id" --port 8766
```

Open [the local audit](http://127.0.0.1:8766/) while the server is running. Keep the terminal open. The review order is randomized once and saved. The interface shows the tracked target highlighted in the original frame at left and its isolated mask crop at right, with up to four saved representative views.

- Mark **Person** for a human, including when partly visible. Mark **Non-person** for other targets, including statues, mannequins, and dolls. Use **Unresolvable** when the views do not provide enough evidence. A note can record why.
- Each selection saves immediately. Use **Previous** or **Next** to revisit a target and click a replacement label to correct it. **Resume pending** returns to the next unlabeled target. Closing and reopening the server preserves progress and order.
- After reviewing all 120 targets, check your labels and select **Finalize and reveal results**. This locks the labels and opens the comparison. Model predictions, confidence scores, and results stay unavailable in the audit interface before finalization. The ordinary full-review interface also shields pending audit targets. Keep the frozen audit CSV and model manifests closed during the audit.

To check progress or regenerate the finalized outputs in a second PowerShell terminal, run these commands from the repository root.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_audit status
& $py -m src.mosev2_audit evaluate
```

Only run `evaluate` after finalization. It writes `audit_evaluation.json` and `audit_labels_and_predictions.csv` under `results/mosev2_person/quality_review`. The same folder holds the separate `audit.sqlite3` and hash-verification receipt. The main prediction checkpoint, corrected development labels, sealed holdout labels and original dataset are preserved.

## Audit estimates

The frozen sample covers 120 targets across 115 videos and draws 20 targets from each of six strata.

| Confidence band | Predicted-person population | Predicted-non-person population |
| --- | ---: | ---: |
| 0.85–0.90 | 173 | 838 |
| 0.90–0.95 | 193 | 1,123 |
| 0.95–1.00 | 125 | 992 |
| Total | 491 | 2,953 |

The report calculates unweighted model–human agreement, false positives, false negatives, person precision, recall, and F1. The same metrics use population weights equal to each stratum's population divided by its 20 audit targets. Weighted confusion counts estimate totals in the 3,444 confident, unflagged targets from the remaining training videos. Unresolvable answers are counted separately, and agreement, precision, recall and F1 use resolved labels. The all-target agreement bounds treat every unresolvable target as a disagreement for the lower bound and as an agreement for the upper bound. The audit does not cover flagged predictions or establish quality on the entire training split. Multiple sampled objects can come from the same video.

## Prioritized uncertainty review

Use the generated `uncertain_review_plan.csv` and `uncertain_review_summary.json` in `results/mosev2_person/quality_review`. The plan covers 3,971 targets across 2,336 videos.

| Priority within predicted category | Predicted non-person | Predicted person |
| --- | ---: | ---: |
| Frame disagreement | 1,216 | 734 |
| Limited visual evidence such as one visible view or small masks | 35 | 64 |
| Low confidence alone | 1,375 | 547 |
| Total | 2,626 | 1,345 |

Within each category and priority, review scores closest to the frozen 0.51 person cutoff first. The plan alternates predicted non-person and person while both have pending targets, beginning with non-person to look for missed people. The first 100-target batch contains 50 from each category. Continue through the remaining non-person targets after the person list is exhausted.

## Open the blind uncertainty batch

Batch 1 preserves exactly priority ranks 1–100, with 50 predicted people and 50 predicted non-people. Its display order is shuffled once and persists in a separate SQLite database. The five navigation blocks of 20 are for tracking progress. The labels are prioritized triage and are kept apart from the statistically representative confident sample.

Run from the repository root. Batch preparation has already been completed on the Windows host. If you need to recheck it, `& $py -m src.mosev2_uncertain_review prepare` verifies and preserves the sealed confident audit and validates the same ranked batch.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_uncertain_review review --reviewer "your-stable-reviewer-id" --port 8767
```

Open [the local blind uncertainty batch](http://127.0.0.1:8767/). Review the highlighted object and isolated crop across all available saved views. Save **Person**, **Non-person**, or **Unresolvable**. Use **Previous**, **Next**, or the block links to revisit and correct labels. **Resume pending** finds an unlabeled item after stopping and reopening the server. The batch interface hides predictions, confidence scores, and priority ranks during review. The ordinary full reviewer shields pending batch targets. Keep the prediction CSV and ranked plan closed while labeling the batch.

After checking all 100 labels, select **Finalize batch labels** to lock and export them. The batch database, human label CSV, and provenance receipt live under `results/mosev2_person/quality_review/uncertain_batch_01`. The primary checkpoint, finalized confident audit, development labels and holdout labels are separate. The exported batch labels carry no probability weights or accuracy estimate.

Use these commands from another PowerShell window to check progress or regenerate the sealed CSV.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_uncertain_review status
& $py -m src.mosev2_uncertain_review export
```

Run `export` after finalizing. Ranks 101 onward remain in the existing plan for later review.

Batch 1 is now sealed. Use the separate read-only analysis command to verify the existing export, compare it with the frozen predictions and regenerate the holdout-free track inventory. [Verified results and commands](mosev2-development/VERIFIED_PERSON_SCOPE.md)
