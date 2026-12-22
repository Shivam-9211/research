# Research bug tracker

## MOSEv2 acquisition audit, 22 December 2026

All verification uses local dummy transfers and the disarmed production configuration. The pinned dataset archive transfer remains pending explicit authorization.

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
| MOSE-010 | Pending dataset acquisition | The archive CDN's real byte-range response and the precise extracted size will be verified after download authorization. The extractor checks archive hashes, tar member paths and available storage before writing. |

All 10 recovery and integrity tests passed in 91.550 seconds. The isolated scheduler test verified real periodic recovery after forced termination of the dummy Python worker. No reboot was initiated. Production remains disarmed with all eight checkpoint records at zero bytes.

See [MOSEv2 download setup](docs/MOSEV2_DOWNLOAD_SETUP.md) and [recovery tests](tests/test_mosev2_download.py) for reproducible checks and control commands.
