# Research questions

## Person-category preprocessing

| Question | Status and evidence |
| --- | --- |
| Can training metadata determine which annotated instances are people? | The verified release metadata lists 3,666 training videos, 311,843 frame entries and 7,631 video-local instance IDs. It supplies frame filenames and positive IDs without person categories. Masks establish instance visibility. Human review establishes evaluation categories. |
| What can the pilot tell us about CLIP errors? | A complete human re-review replaced initial annotations that contained errors. It resolved 175 targets, including 20 people, with four unresolvable. The baseline made 12 false positives and three false negatives and flagged 14 of those errors. Review of all 15 cases identifies plausible visual contributors. Causal tests and independent label agreement remain open. [Error audit](docs/mosev2-development/ERROR_ANALYSIS.md) |
| Can a development threshold improve precision while prioritizing recall? | With a 50% precision floor, a 0.51 person cutoff gave the highest observed recall, 85%, and raised precision from 58.62% to 65.38%. Lower cutoffs that recovered more people added many false positives. A separate 0.85 review cutoff flagged all three missed people and all nine residual false positives at a cost of 96 reviews per 179 targets. The recall estimate is based on 20 people. [Threshold comparison](docs/mosev2-development/comparison.csv) |
| How is the holdout protected during model selection and future training? | The frozen lists contain 80 development and 20 independent holdout video IDs with zero overlap. Threshold selection used only development data. The holdout labels were sealed before inference. The training-scope export removes all 20 holdout videos and carries an explicit exclusion list. |
| How did the frozen configuration perform on independent videos? | The holdout had 36 resolved targets and one unresolvable target. Accuracy was 94.44%, person precision 75.00%, recall 100.00% and F1 85.71%. Only six resolved targets were people. Both false positives came from the same video, and both were flagged. Targets within videos can share failure modes. [Holdout evidence](MOSEV2_PILOT_RESULTS.md#independent-calibrated-holdout-30-december-2026) |
| How accurate are confident predictions on newly processed training videos? | The finalized audit resolved 119 of 120 targets and found 57 TP, 60 TN, two FP and zero FN. Agreement was 98.32% observed and 99.50% weighted to the 3,444-target confident population. Both errors were in the 0.85–0.90 predicted-person band. The weighted estimate covers confident targets only. [Audit findings](docs/mosev2-development/CONFIDENT_AUDIT_RESULTS.md) |
| What did the first prioritized uncertainty review reveal? | This blind near-cutoff batch yielded 9 TP, 35 TN, 33 FP, 12 FN and 11 unresolvable targets. Most errors involved changing context, animal or object silhouettes, distant targets, or limited body extent. The 12 recovered missed person labels inform triage. Estimating accuracy in the uncertain population requires a separate probability sample. [Batch analysis](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md#sealed-uncertainty-batch-1) |
| What verified mask tracks are available for preliminary experiments? | The holdout-free inventory contains 98 category-confirmed person tracks in 94 videos. Three videos have confirmed people visible simultaneously. This supports screened pretrained smoke runs and qualitative recovery checks. More co-visible tracks and whole-person screening are needed for multi-person comparisons. [Track inventory](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md#track-geometry-and-temporal-visibility) |
| How many intervals can be reviewed for true occlusion? | Indexed masks reveal 188 internal disappearance and reappearance intervals across 67 tracks and 21 sharp partial area dips across 15 tracks. These are candidates for visual verification. Event type, mask coverage and actual occlusion duration require a separate human annotation pass. [Review strategy](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md#readiness-and-next-review) |

See [the pilot protocol](docs/MOSEV2_PERSON_FILTER.md).

## Dataset selection and acquisition, 22 December 2026

| Question | Status and evidence |
| --- | --- |
| Which dataset is primary for occlusion-aware person tracking? | **Resolved.** MOSEv2 is the primary dataset. MOTSChallenge remains the complementary pedestrian segmentation and tracking benchmark. The project retains its existing MOTSChallenge evaluation splits. |
| Can the local Windows host acquire MOSEv2 unattended while preserving progress? | **Acquisition verified.** On 29 December 2026, fresh reads matched all eight local files to the pinned byte sizes and SHA-256 digests. Both extraction markers matched and the extracted filenames agreed with training and validation metadata. The December 22 audit verified scheduler recovery with a temporary dummy worker. Recovery before user sign-in remains an environment limitation. |
| What acquisition footprint is known? | **Verified locally.** The four main archives total 84,729,234,947 bytes. All eight release files total 84,808,272,207 bytes. The extracted training inventory has 311,843 RGB frames and 311,843 masks. Validation has 66,526 RGB frames and 433 first-frame masks. |
| May MOSEv2 be used for this research? | **Documented.** The official dataset card explicitly imposes non-commercial research use and CC BY-NC-SA 4.0. Its machine-readable tag differs, so the project follows the explicit restrictive terms pending clarification. See the [license discussion and source links](docs/MOSEV2_DOWNLOAD_SETUP.md). |

## Tracking study questions

- How much does the proposed occlusion-aware tracker improve identity continuity and re-identification across occlusion intervals on MOSEv2?
- How does its performance compare with the existing baselines on the complementary MOTSChallenge benchmark using the documented sequence-level splits?
- Which MOSEv2 person-category instances and sequences are suitable for evaluation, and what are their actual occlusion durations and annotation coverage?

These tracking questions remain open. Candidate filtering is a preprocessing stage. Tracking, occlusion and re-identification metrics remain pending. See the [research specification](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md) and [Windows pilot results](MOSEV2_PILOT_RESULTS.md).
