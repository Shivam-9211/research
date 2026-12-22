# MOSEv2 download setup

Recorded 22 December 2026. **Setup only, disarmed, zero archive bytes downloaded.**

MOSEv2 is the primary dataset for occlusion-aware person tracking. MOTSChallenge remains the complementary pedestrian benchmark with the existing [project-specific splits](dataset_setup.md). MOSEv2 provides segmentation tracks in complex video scenes, including crowding, occlusion, disappearance and reappearance. The research adapter must select person-category instances from the official annotations and preserve original video IDs and frame order.

## Verified source and license

- Dataset repository: [FudanCVL/MOSEv2](https://huggingface.co/datasets/FudanCVL/MOSEv2).
- Pinned revision: [24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704](https://huggingface.co/datasets/FudanCVL/MOSEv2/tree/24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704).
- File sizes and LFS hashes from the [Hugging Face dataset API](https://huggingface.co/api/datasets/FudanCVL/MOSEv2/revision/24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704?blobs=true) and revision-specific HTTP HEAD responses. The HEAD responses advertise byte ranges and return the pinned commit, size and object ETag. No archive bodies were requested.
- All four archive SHA-256 values agree with the official [SHA256SUMS](https://huggingface.co/datasets/FudanCVL/MOSEv2/resolve/24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704/SHA256SUMS). The metadata files were retrieved separately, hashed, and matched against their upstream Git blob IDs. The sample submission ZIP hash is from the LFS metadata.

The dataset card explicitly specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and non-commercial research use only. Its machine-readable license tag says CC BY-SA 4.0, so follow the more specific, restrictive license statement pending clarification from the authors. Provide attribution, link the applicable license, identify modifications, restrict use to non-commercial purposes, and share distributed adaptations under the same license. Cite Ding et al., *MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes* ([arXiv:2508.05630](https://arxiv.org/abs/2508.05630), 2025). The project keeps dataset contents local.

## Pinned files

The complete list, exact URLs, sizes, hashes and origin ETags are in [dataset_manifest.json](../scripts/dataset/dataset_manifest.json). The canonical URL for each file is the pinned resolver prefix followed by its filename. Short-lived CDN redirects are deliberately resolved fresh on every transfer attempt.

```text
https://huggingface.co/datasets/FudanCVL/MOSEv2/resolve/24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704/
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| train.tar.gz.aa | 21,474,836,480 | d1bdbd3e7a665b63aaf90db87f1a4e1133430e1c23b5bf86e110e8807688bfe5 |
| train.tar.gz.ab | 21,474,836,480 | a9baa1c92ec4be37efdf8a054e93fc8107e28223b8ff313d24a59b8c3fe4a87c |
| train.tar.gz.ac | 15,035,806,516 | ef8abb89a35267a74c1a9f3c6b00079e2ee9e344cd9dad98d062e5a072c97899 |
| valid.tar.gz | 26,743,755,471 | 0677ff50022ac704aa40efa8aac5a1fe75565911835c702e7d40785ac495a38c |
| meta_train.json | 7,306,942 | f8ac45f8563f22588ca0e275cbd04c307346db5a46d7a11fdd2b3ff1eaebbec2 |
| meta_valid.json | 1,483,604 | 22ee710d461a6e9b276c619360a0c758cef0fd95b505ce974dd86f21f552843e |
| SHA256SUMS | 325 | 9b8d73807ce34aa9497ada28f8ac318b204b5611616979fad9306463c677a1dc |
| sample_submission_mosev2_valid.zip | 70,246,389 | 451a06ae953b7d862a2e18ebaaf05187132aeb31cbe3fff8534ec66761466fa3 |

The three training fragments together are 57,985,479,476 bytes. The four main archives total **84,729,234,947 bytes (84.73 GB / 78.91 GiB)**. Full manifest acquisition, including annotation metadata, checksum list and sample submission, totals **84,808,272,207 bytes (84.81 GB / 78.98 GiB)**.

## Windows environment and storage

| Item | Verified value |
| --- | --- |
| Operating system | Windows 11 Home Single Language, build 26300 |
| Repository | `C:\Users\shiva\OneDrive\Desktop\Research` |
| Git remote | `https://github.com/Shivam-9211/research.git` |
| Branch inspected | `research/sam31-vit-kalman` |
| Standalone Python | 3.13.7, also Python 3.10 installed for model work |
| Drive | C:, NTFS |
| Available space at verification | 278,782,316,544 bytes (278.78 GB / 259.64 GiB) |
| Download preflight | Remaining manifest bytes plus 5 GiB reserve (90,176,981,327 bytes from empty) |

The exact unpacked byte count is unavailable in the upstream metadata. As a planning allowance, twice the main compressed archive size is 169,458,469,894 bytes. Retaining all downloaded files plus that allowance and a 5 GiB reserve would require 259,635,451,221 bytes, leaving approximately 19.1 GB at the verified free-space reading. This allowance is an estimate. After acquisition, the extractor streams the tar headers to measure the actual entries and conservative allocated-size requirements before writing files. Extraction is conditional on that check and available space at the time. The split training stream is joined in memory, so no extra 58 GB combined archive is needed.

The repository is OneDrive-backed. To keep the archives off the sync path, setup chose the local app-data directory outside the Git checkout. The repository-local machine settings are under the existing Git-ignored `data/` directory. No credentials are required for the public pinned revision.

```text
%LOCALAPPDATA%\Research\MOSEv2\
  archives\                 Verified archives, metadata and .part files
  checkpoint.json           Persistent revision, per-file progress and checksum
  download.log              Rotating worker log (5 MiB, three backups)
  worker.lock               OS-exclusive process lock
  armed                     Present only after start/resume (currently absent)
  extracted\train\          Training split after successful extraction
  extracted\valid\          Validation split after successful extraction

Research\data\mosev2-control\settings.json   Git-ignored local task configuration
```

## Task Scheduler and recovery

Task `Research-MOSEv2-Download` is registered and disabled. It runs the standalone Python 3.13 `pythonw.exe` with the absolute worker script and local data root. Its current-user interactive-token principal uses least privilege and stores no password. Logon recovery and indefinite five-minute recovery triggers are enabled within the task definition. The task ignores parallel invocations, has no execution time limit, allows battery operation and starts when available. A separate OS-owned file lock also rejects duplicate worker processes.

Windows denied boot-trigger registration under the current unelevated account. The configured logon trigger provides automatic restart after reboot when the user signs in. True pre-logon operation would need an appropriately authorized account with network access and permission to register a boot-triggered task, and is currently unavailable. No system security settings were changed.

The worker exits immediately if the arm file is absent. Pausing removes it before disabling the task and allows the active worker to checkpoint, with a bounded fallback stop. On restart, the actual partial-file length determines the next offset. The pinned commit and ETag must match before any response body is appended. The worker validates the range start, end, total and response length. A server returning an entire file for a resumed offset is rejected. Network errors and transient HTTP failures retry with exponential backoff up to five minutes. Each retry resolves a fresh signed URL. The checkpoint is written atomically after flushing data, approximately every five seconds and on other state transitions. The final filename is assigned only after exact length and SHA-256 verification. Unexpected termination releases the process lock automatically.

A file with invalid size or checksum is retained, and status changes to blocked. Inspect the checkpoint and log before manually moving a known bad part to a quarantine location. A cryptographic checksum identifies corruption but cannot locate the damaged byte, so a damaged full file may require a new transfer after inspection.

## Controls

Run from the repository root in Windows PowerShell. Setup has already been executed.

```powershell
# Re-register and disarm if setup needs repair
.\scripts\dataset\setup_download.ps1

# Start only when download authorization is given
.\scripts\dataset\start_download.ps1

# Pause and prevent automatic restart
.\scripts\dataset\pause_download.ps1

# Resume saved .part files
.\scripts\dataset\resume_download.ps1

# Inspect current state without starting anything
.\scripts\dataset\download_status.ps1
```

After all archives are complete, pause the worker and then explicitly extract. Extraction rehashes all four main archives, scans the tar headers for disk requirements, rejects unsafe paths and nonregular entries, and streams into staging directories before renaming each verified split into place. An interrupted extraction retains its staging folder for inspection. The metadata and sample submission remain in archives.

```powershell
.\scripts\dataset\pause_download.ps1
python .\scripts\dataset\extract_mosev2.py --root "$env:LOCALAPPDATA\Research\MOSEv2"
```

## Verification before downloading

All recovery tests were performed using a local HTTP server, small dummy files and temporary roots. The production task remained disabled.

| Test | Result |
| --- | --- |
| Interrupted network response and expired redirect | Passed. Retry resumed at the saved byte offset. |
| Forced process termination and stale checkpoint | Passed. Actual partial length recovered, including bytes beyond the last checkpoint. |
| Concurrent worker attempts | Passed. OS lock rejected a second process. |
| Corrupted transfer | Passed. SHA-256 mismatch blocked promotion, and the full partial was preserved. |
| Insufficient disk space | Passed. Existing bytes preserved and no request issued. |
| Pause, simulated scheduled launch and resume | Passed. Disarmed launch did no network work and rearming resumed at the preserved offset. |
| Wrong source revision and ignored Range | Passed. No partial bytes were overwritten. |
| Split archive extraction and unsafe paths | Passed. Local dummy split archive reconstructed correctly and unsafe paths rejected. |

```powershell
python .\tests\test_mosev2_download.py
```

Seven tests passed. A separate temporary task cloned from the production Task Scheduler definition also launched the Python worker, transferred and verified a local dummy file, and performed no HTTP requests on a subsequent disarmed launch. The test task was removed. The real pinned checksum metadata endpoint returned valid HTTP 206 responses for offsets 0 and 32. Archive CDN range behavior will be checked at first authorized archive transfer. No reboot was initiated during setup. The archive directory is empty and every production checkpoint is pending with zero downloaded bytes.

## Follow-up audit (22 December 2026)

The production setup was re-registered while disarmed. The eight local checkpoint records match the manifest and remain at zero bytes. The pinned metadata API and SHA256SUMS independently matched all eight manifest records and four official archive hashes. Available C: space at this audit was 323,077,369,856 bytes (323.08 GB).

The pause script now checks actual running task instances after disabling the task, so it can wait for the worker to flush its checkpoint even when Task Scheduler immediately reports the disabled state. Repeated start or resume avoids launching another instance. The downloader now treats every HTTP 5xx response as retryable while continuing to validate the source and resumed range. Additional local tests cover these responses, the origin ETag and modified completed files.

The opt-in Windows scheduler test copies the scripts into a temporary directory, replaces the manifest with a local dummy source, and registers a uniquely named test task with a one-minute recovery interval. It exercises the actual setup, start, pause, status and resume scripts, terminates the isolated Python worker to simulate an unexpected shutdown, and checks that a scheduled recovery resumes the partial transfer. The temporary task is removed during cleanup.

**Audit result:** 10 of 10 tests passed in 91.550 seconds, including the real scheduler recovery test. All six PowerShell scripts passed parsing and the Python modules passed bytecode compilation.

```powershell
$env:MOSEV2_TEST_SCHEDULER = '1'
python .\tests\test_mosev2_download.py
Remove-Item Env:MOSEV2_TEST_SCHEDULER
```

See [BUG_TRACKER.md](../BUG_TRACKER.md) and [RESEARCH_QUESTIONS.md](../RESEARCH_QUESTIONS.md) for verified findings and outstanding questions. No actual archive download or reboot was initiated during the audit.
