# Research bug tracker

## MOSEv2 person-filter pilot

| ID | Status | Finding and disposition |
| --- | --- | --- |
| MOSE-011 | Resolved | The Windows host verified all archive sizes and hashes, checked both extracted splits, prepared 100 pilot videos and scored all 80 development videos. CSV and JSON agree on 179 unique targets. The completed checkpoint rerun performed zero new scans or inference. See [the evidence](MOSEV2_PILOT_RESULTS.md). |
| MOSE-012 | Addressed in preprocessing | Indexed PNG palette colors and RGB conversion can lose instance IDs. The filter reads numeric pixels directly and keeps zero as background. Tests preserve both palette indices and 16-bit instance IDs, including a target above 255, and verify review routing for targets with no visible mask. |
| MOSE-013 | Open, classification quality | The calibrated development run had nine false positives and three false negatives, all flagged at the 0.85 review cutoff. The independent holdout had two false positives from one video and zero false negatives among six people. Both errors were flagged. The small positive count and within-video dependence limit the result, and full-run review is still needed. [Holdout findings](MOSEV2_PILOT_RESULTS.md#independent-calibrated-holdout-30-december-2026) |
| MOSE-014 | Resolved | Repeating completed preparation printed one progress line per cached video. Preparation now reports reused checkpoints and newly scanned videos explicitly. The regression test reproduced the misleading output and now passes with mask scanning blocked during the rerun. |
| MOSE-015 | Resolved in setup | A fresh Windows virtual environment tried to build `typing-extensions` from source and failed to find `flit_core` on the PyTorch CPU index. The setup guide uses that index for the CPU wheels and installs their dependencies from the default Python package index. |
| MOSE-016 | Corrected by human re-review | The initial development labels contained human annotation errors. The reviewer replaced them with a complete re-review of 179 targets. The current labels and provenance were verified and preserved in a local snapshot. The schema retains the latest revision per target, so the correction count and inter-reviewer agreement remain unmeasured. |
| MOSE-017 | Addressed in review tooling | The original confident sample is grouped by prediction and its full-review links can expose model output. The dedicated audit shuffles the display order, withholds model fields and results until all labels are finalized, and stores audit annotations separately. The ordinary full reviewer also shields the pending audit targets. |
| MOSE-018 | Open, human verification | The first blind batch of 100 is sealed. It found 33 false positives and recovered 12 missed person labels. There are 3,871 original queue targets still unreviewed. The prioritized batch stays outside the 99.50% weighted confident-audit estimate. [Batch findings](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md#sealed-uncertainty-batch-1) |
| MOSE-019 | Open, confident false positives | The finalized audit found two confident non-person marbles predicted as people, plus one unresolvable distant sailing-scene target. All three were in the 0.85–0.90 predicted-person band and escaped the existing review flags. Cropping and lost scale or context are plausible contributors. [Case analysis](docs/mosev2-development/CONFIDENT_AUDIT_RESULTS.md#review-of-the-three-cases) |
| MOSE-020 | Addressed in export | The original frozen training-scope export predates the separate review stores. A verified overlay now keeps review states and provenance distinct, gates person-track selection to human-confirmed persons, and excludes all 20 holdout videos. [Manifest](docs/mosev2-development/VERIFIED_PERSON_SCOPE.md#holdout-free-training-scope) |
| MOSE-021 | Open, tracking annotation coverage | The dedicated blind extent review distinguishes whole people, partly visible people and isolated body parts across all 248 objects in 43 videos. A second review queues 18 proxy events with complete consecutive-frame windows. All new human decisions are pending. [Tracking review](docs/MOSEV2_TRACKING_VERIFICATION.md) |
| MOSE-022 | Open, GPU execution | Three screened smoke clips and eight separate evaluation-reserve videos are frozen. Local preflight found CPU-only PyTorch, no installed SAM 3 package and no SAM 3.1 checkpoint. Use the isolated GPU plan when those prerequisites are available. [GPU execution plan](docs/MOSEV2_TRACKING_VERIFICATION.md#gpu-execution-plan) |

See [MOSEv2 person-filter commands](docs/MOSEV2_PERSON_FILTER.md).

## MOSEv2 acquisition audit, 22 December 2026

The setup audit used local dummy transfers and the disarmed production configuration. The authorized production start is recorded below.

| ID | Status | Finding and disposition |
| --- | --- | --- |
| MOSE-001 | Resolved | Interrupted HTTP responses and expired signed URLs could otherwise lose progress. The downloader checkpoints partial files, retries with backoff, resolves a fresh URL and checks the resumed range. |
| MOSE-002 | Resolved | Worker termination can leave the last checkpoint behind the physical file length. Recovery reconciles the actual partial size and preserves the bytes already written. |
| MOSE-003 | Resolved | Multiple worker processes could append to the same file. Task Scheduler ignores additional instances and the worker acquires an OS-owned byte lock. |
| MOSE-004 | Resolved | An incorrect origin commit, ETag or HTTP range could append unrelated bytes. The worker validates the pinned source and response before opening the partial file for appending. |
| MOSE-005 | Resolved | Incomplete or corrupted files could be promoted as complete. Exact size and SHA-256 are required for promotion, and modified final files are reverified. Corrupt files are retained for review. |
| MOSE-006 | Resolved | Insufficient disk space could interrupt acquisition. A preflight of remaining manifest bytes plus a 5 GiB reserve and continuous free-space checks protect progress. |
| MOSE-007 | Resolved | A disabled scheduled task may still have an exiting instance. Pause now removes the arm file, disables the task, checks its active instances through Task Scheduler, and waits or stops the worker before reporting completion. Repeated start/resume avoids launching another active instance. |
| MOSE-008 | Resolved | A transient CDN response outside the original list of specific 5xx codes could block unattended retry. All 5xx responses now use exponential backoff with the existing range and source checks. |
| MOSE-009 | Open, environment limitation | Windows denied registering the boot trigger under the non-elevated account. Logon recovery and five-minute periodic recovery are configured. Recovery before user sign-in requires an appropriately authorized account and registration. No security settings were changed. |
| MOSE-010 | Resolved | The December 22 range checks succeeded. The December 29 Windows audit matched all eight downloaded files to the pinned sizes and SHA-256 values and verified the extracted video directories, the filename inventory, and a sample of decoded RGB frames and indexed PNGs. See [the evidence](MOSEV2_PILOT_RESULTS.md). |

All 10 recovery and integrity tests passed in 91.550 seconds during setup. The isolated scheduler test verified real periodic recovery after forced termination of the dummy Python worker. Production was disarmed at the end of that audit.

## Authorized production start, 22 December 2026

- GitHub and local branch `research/sam31-vit-kalman` matched downloader commit `f7f832fd086fe71daf4c4030ba95b3021c42fe16`. The production scripts and recovery tests had no local modifications.
- The pinned dataset revision `24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704`, all eight zero-byte checkpoints, disk space (322,485,178,368 bytes), scheduler configuration and exclusive worker lock passed the preflight.
- Each archive returned HTTP 206 for bytes 4,096–8,191, with the expected revision, object ETag, total length and 4,096-byte response. Two additional 4,096-byte reads confirmed the production worker's open-ended requests for the first archive. Probe bytes were discarded in memory.
- The production task `Research-MOSEv2-Download` was started at 22:46:17 local time, using `pythonw.exe` (PID 22924). Task Scheduler reported Running, the arm file was present, and no duplicate downloader was observed.
- The first archive grew from 172,389 bytes at 22:46:19 to 4,972,901 bytes at 22:46:26. The checkpoint at 22:46:28 recorded 7,250,277 bytes (0.033762% of the first archive), status downloading and zero retries.
- The worker is unattended. Its five-minute recovery trigger and user-logon trigger are enabled. Recovery after network interruption and forced process termination is supported by the verified implementation and local recovery tests. No production interruption or computer restart was deliberately induced.
- At the time of this start, archive verification and extraction were pending. The December 29 evidence is in [the pilot results](MOSEV2_PILOT_RESULTS.md). The acquisition checkpoint and log remain under `%LOCALAPPDATA%\Research\MOSEv2`.

See [MOSEv2 download setup](docs/MOSEV2_DOWNLOAD_SETUP.md) and [recovery tests](tests/test_mosev2_download.py) for reproducible checks and control commands.
