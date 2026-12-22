# Research questions

## Dataset selection and acquisition, 22 December 2026

| Question | Status and evidence |
| --- | --- |
| Which dataset is primary for occlusion-aware person tracking? | **Resolved.** MOSEv2 is the primary dataset. MOTSChallenge remains the complementary pedestrian segmentation and tracking benchmark. The project retains its existing MOTSChallenge evaluation splits. |
| Can the local Windows host acquire MOSEv2 unattended while preserving progress? | **Setup verified.** The downloader uses a pinned revision, persistent checkpoint, actual partial-file length, validated HTTP Range responses, retry/backoff and a Windows Task Scheduler task. Recovery before user sign-in remains an environment limitation. |
| What acquisition footprint is known? | **Verified from the pinned manifest.** Main archives total 84,729,234,947 bytes. All eight manifest items total 84,808,272,207 bytes. The exact extraction footprint remains pending archive acquisition and header scanning. |
| May MOSEv2 be used for this research? | **Documented.** The official dataset card explicitly imposes non-commercial research use and CC BY-NC-SA 4.0. Its machine-readable tag differs, so the project follows the explicit restrictive terms pending clarification. See the [license discussion and source links](docs/MOSEV2_DOWNLOAD_SETUP.md). |

## Tracking study questions

- How much does the proposed occlusion-aware tracker improve identity continuity and re-identification across occlusion intervals on MOSEv2?
- How does its performance compare with the existing baselines on the complementary MOTSChallenge benchmark using the documented sequence-level splits?
- Which MOSEv2 person-category instances and sequences are suitable for evaluation, and what are their actual occlusion durations and annotation coverage?

These tracking questions remain open. Person-category preprocessing, split verification, and new model evaluation require the acquired dataset. See the [research specification](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md) and [MOSEv2 acquisition notes](docs/MOSEV2_DOWNLOAD_SETUP.md).
