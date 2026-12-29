# Research questions

## Person-category preprocessing

| Question | Status and evidence |
| --- | --- |
| Can training metadata determine which annotated instances are people? | The verified release metadata lists 3,666 training videos, 311,843 frame entries and 7,631 video-local instance IDs. It supplies frame filenames and positive IDs without person categories. Masks establish instance visibility. Human review establishes evaluation categories. |
| What can the pilot tell us about CLIP errors? | The 179 development targets yielded 32 person candidates, 147 non-person candidates, 76 flagged predictions and zero abstentions. The flags overlap the candidate counts. The checkpoint has zero human labels. Accuracy, false positives, false negatives, true person counts and the share of errors caught by review flags remain open. |
| How is the holdout protected during model selection? | The frozen lists contain 80 development and 20 independent holdout video IDs with zero overlap. The 37 prepared holdout targets have zero predictions. The blind reviewer shows image evidence, the protocol seals the human labels before inference, and the first holdout inference locks the selected run. Development labels will inform threshold and prompt selection. |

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
