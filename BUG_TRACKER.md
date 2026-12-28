# Research bug tracker

## MOSEv2 person-filter pilot

| ID | Status | Finding and disposition |
| --- | --- | --- |
| MOSE-011 | Open, Windows execution | The Windows operator reported the download complete. The current Cloud executor is unavailable and has no access to `%LOCALAPPDATA%\Research\MOSEv2`. Read-only archive verification, extraction checks, the 100-video preparation, 80-video development scoring and real manifest counts remain pending on Windows. |
| MOSE-012 | Addressed in preprocessing | Indexed PNG palette colors and RGB conversion can lose instance IDs. The filter reads numeric pixels directly and keeps zero as background. Tests preserve both palette indices and 16-bit instance IDs, including a target above 255, and verify review routing for targets with no visible mask. |
| MOSE-013 | Open, classification quality | CLIP returned a 0.734 person score on a solid-color synthetic crop, which fell into the review range. Confidence and disagreement flags require validation against blind labels on the 20 held-out pilot videos. The full run requires the holdout error report for the chosen run. |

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
| MOSE-010 | Partially resolved | All four real archive endpoints returned HTTP 206 with the exact requested byte range and total size. The first archive also passed the worker's open-ended Range requests at offsets 0 and 8,192. The precise extracted size and full archive checksum verification remain pending acquisition. |

All 10 recovery and integrity tests passed in 91.550 seconds during setup. The isolated scheduler test verified real periodic recovery after forced termination of the dummy Python worker. Production was disarmed at the end of that audit.

## Authorized production start, 22 December 2026

- GitHub and local branch `research/sam31-vit-kalman` matched downloader commit `f7f832fd086fe71daf4c4030ba95b3021c42fe16`. The production scripts and recovery tests had no local modifications.
- The pinned dataset revision `24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704`, all eight zero-byte checkpoints, disk space (322,485,178,368 bytes), scheduler configuration and exclusive worker lock passed the preflight.
- Each archive returned HTTP 206 for bytes 4,096–8,191, with the expected revision, object ETag, total length and 4,096-byte response. Two additional 4,096-byte reads confirmed the production worker's open-ended requests for the first archive. Probe bytes were discarded in memory.
- The production task `Research-MOSEv2-Download` was started at 22:46:17 local time, using `pythonw.exe` (PID 22924). Task Scheduler reported Running, the arm file was present, and no duplicate downloader was observed.
- The first archive grew from 172,389 bytes at 22:46:19 to 4,972,901 bytes at 22:46:26. The checkpoint at 22:46:28 recorded 7,250,277 bytes (0.033762% of the first archive), status downloading and zero retries.
- The worker is unattended. Its five-minute recovery trigger and user-logon trigger are enabled. Recovery after network interruption and forced process termination is supported by the verified implementation and local recovery tests. No production interruption or computer restart was deliberately induced.
- Archive checksum completion, extraction and subsequent research experiments are pending. Checkpoints and logs are local under `%LOCALAPPDATA%\Research\MOSEv2`.

See [MOSEv2 download setup](docs/MOSEV2_DOWNLOAD_SETUP.md) and [recovery tests](tests/test_mosev2_download.py) for reproducible checks and control commands.
