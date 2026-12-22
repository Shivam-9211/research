# Bug, Blocker and Fix Tracker

Updated: 22 December 2026  
Scope: SAM 3.1 + ViT-B/16 + Kalman Filter research, MOSEv2 acquisition, and legacy baseline verification.

This is a living tracker. Keep the existing legacy baseline results separate from the new architecture. A missing implementation or prerequisite is labeled a blocker/gap, not a confirmed runtime bug. A fix is closed only with reproducible evidence.

## Current decision — download NOT authorized to start after readiness check

The user requested starting MOSEv2 only if everything was fine. The repository audit at `main` commit `a5e3cdc0cb6ab6d5661fc1b4a5f7581166ec8ea1` found no downloader scripts, downloader tests, checkpoint manifest, scheduled-task setup or MOSEv2 download setup document in the published repository. Both visible branches (`main` and `research/sam-similarity-baseline`) were checked; searches for MOSE, download and sam31 branches found no matching branches. No download has been initiated. Unpushed local changes and the Windows scheduler state cannot be determined from GitHub.

## Open issues and readiness gaps

Priority: P0 = blocks the immediate requested operation; P1 = critical to research validity/implementation; P2 = important quality improvement. Status OPEN means unresolved; VERIFY means evidence is required, not that a bug has been reproduced.

| ID | Priority | Type | Status | Finding | Fix / closure evidence |
| --- | --- | --- | --- | --- | --- |
| DL-001 | P0 | Missing implementation | OPEN | No published MOSEv2 download/setup code on either visible branch. | Push the setup-only code and docs; review the files and run the downloader tests. See the required files below. |
| DL-002 | P0 | Recovery readiness gap | VERIFY | No evidence of byte-level resume, checkpoint durability, retries, or recovery on interruption. | Demonstrate interrupted local HTTP test, partial byte preservation, resumed byte offsets, checksum verification, retry/backoff, and fail-safe handling when range requests are rejected. |
| DL-003 | P0 | Local execution prerequisite | VERIFY | Windows Task Scheduler registration, disarmed state, reboot recovery, process locking and permissions have not been verified on the target laptop. | Run setup locally, verify task configuration, test startup/logon recovery and pause guard on dummy data. After explicit start, schedule must restart worker after reboot/network recovery without agents or terminal. Record any logon dependency. |
| DL-004 | P0 | Storage / source integrity | VERIFY | Official Hugging Face listing is about 84.8 GB, but exact pinned archive lengths, SHA256SUMS, server range support and free disk space on the target PC have not been verified. | Pin dataset version; record exact filenames, byte lengths and hashes; confirm permitted usage, enough archive and extraction space, and source access. No full archive transfer for setup. |
| DL-005 | P1 | Data safety / Git hygiene | VERIFY | Current .gitignore includes data/, models/, results/ and common archives, but multipart archives (.tar.gz.aa/.ab/.ac) and .part files must never be written outside ignored local paths. | Put temporary files, archives, checkpoints, logs, and extracted frames under ignored data/ directories. Verify with git check-ignore and catch any tracked large artifacts; never commit secrets. |
| DL-006 | P1 | Integrity / extraction gap | OPEN | No published multipart extraction and archive verification procedure for MOSEv2. | Verify each part against official SHA256, safely stream/assemble in correct order, reject path traversal, test interruption-safe extraction, and validate frame/mask layout. Keep download and extraction separate commands. |
| ENV-001 | P1 | Environment incompatibility | OPEN | Legacy status documents Python 3.10.11, PyTorch 2.5.1+cpu and CUDA unavailable; SAM 3.1 official environment needs a compatible CUDA GPU and newer stack. | Isolated compatible GPU environment, authorized checkpoint access, revision/checksum, GPU preflight and actual SAM 3.1 smoke test. CPU mocks do not prove GPU inference. |
| MODEL-001 | P1 | Missing new implementation | OPEN | Published code is still SAM 2.1 + YOLOv8 + ResNet-18; new specification exists but new SAM 3.1/ViT/Kalman modules were not found. | Implement and test a separate SAM 3.1 path without legacy model fallback. Preserve existing baseline. See [specification](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md). |
| DATA-001 | P1 | Dataset adaptation gap | OPEN | MOSEv2 chosen as primary occlusion dataset after comparison with YouTube-VIS 2021; person-target metadata and instance annotations not inspected locally. | Download verified files after authorization; inspect metadata and masks, build person-subset manifests, maintain sequence-level splits, and document target-only annotation limitations. Do not use unannotated people as automatic false positives. |
| DATA-002 | P1 | Evaluation protocol gap | OPEN | MOSEv2 standard VOS uses selected, initial-frame target annotations; public validation ground truth is limited. Our all-person text-prompt tracking is a different task. | Keep target-conditioned VOS evaluation distinct from automatic discovery. Use a reproducible local holdout from labeled training sequences for occlusion/re-ID, official validation server where appropriate, and MOTSChallenge for all-person tracking. Do not prompt using test GT in automatic mode. |
| EVAL-001 | P1 | Scientific evaluation incomplete | OPEN | Legacy documented comparison used just 30 frames each on MOTS 0009 and 0011; no new architecture benchmarks are available. | Evaluate native SAM 3.1 and full ablations with fixed splits, full/long sequences and independent test data; quantify identity recovery, ID switches, HOTA, IDF1, J&F variant where appropriate, recall, mask IoU and runtime. |
| EVAL-002 | P1 | Data leakage risk | VERIFY | Legacy held-out sequence 0011 was inspected to diagnose errors; a new untouched benchmark is needed for strong final claims. | Freeze train/dev/validation splits and parameters, reserve test data before experimentation, and log evaluations and selection decisions. Never choose configuration using final test outcomes. |
| DOC-001 | P2 | Status clarity | OPEN | Legacy README/STATUS report 100% implementation complete for the old design; the new model and MOSEv2 pipeline are not complete. | During implementation, update all status docs to distinguish legacy code completion, new code readiness, download status and research evaluation status. |

## Required downloader files before launch

- [ ] `scripts/dataset/download_mosev2.py`
- [ ] `scripts/dataset/setup_download.ps1`
- [ ] `scripts/dataset/start_download.ps1`
- [ ] `scripts/dataset/pause_download.ps1`
- [ ] `scripts/dataset/resume_download.ps1`
- [ ] `scripts/dataset/download_status.ps1`
- [ ] `scripts/dataset/extract_mosev2.py`
- [ ] `scripts/dataset/dataset_manifest.json`
- [ ] `docs/MOSEV2_DOWNLOAD_SETUP.md`
- [ ] Automated downloader tests, including local dummy HTTP interruption and integrity failures.

Paths above are the requested proposed paths; an equivalent implementation with clear documented commands is acceptable.

### Download release gate

- [ ] Latest downloader branch/commit available on GitHub and code review passed.
- [ ] Mock/local dummy tests cover byte resume, abrupt termination, retries, corrupt files, duplicates, insufficient disk, pause/resume.
- [ ] Official files, revision and hashes verified; storage adequate.
- [ ] Actual Windows machine preflight and scheduler verification passed, with durable state, disarmed until start, and no credentials stored in Git.
- [ ] User start instruction is honored only after all checks pass. Start on persistent local Windows machine, not a temporary cloud workspace. Verify worker/task and progress from durable logs. Do not claim bytes have downloaded unless verified.

## Historical resolved legacy issues (documented, not independently rerun in this audit)

The existing [STATUS.md](STATUS.md) and [PROGRESS.md](PROGRESS.md) report a 21 Dec 2026 audit and 58 passing lightweight tests. The historical fixes below remain part of the regression baseline. Do not reinterpret them as verified results for the new architecture.

| ID | Legacy finding | Reported remedy / component |
| --- | --- | --- |
| LEG-001 | Missing direct SciPy dependency | Added dependency in requirements. |
| LEG-002 | Duplicate suppression / missing appearance collapse | Revised association gates and normalization in multi_association.py. |
| LEG-003 | Stale motion timestamp and SAM-only overlap collision | Corrected multi_tracker.py. |
| LEG-004 | NaN/Inf FPS and growing SAM session state | Input validation, bounded state, inference mode in multi_sam.py. |
| LEG-005 | Stale output files and invalid mask dtype/shape | Cleaning and mask guards, tracking_output.py / main.py / tune.py. |
| LEG-006 | Fully ignored GT and duplicate prediction IDs | Evaluation handling in metrics_multi.py. |
| LEG-007 | JPEG extension parity | Dataset adapter fix. |
| LEG-008 | Test sequence leakage and initial checkpoint floor | Guarded tune/finetune; verified frame stems. |

Reported historical recall improvement (0011 short clip) was 64.74% to 82.62% after changing YOLO input resolution. It does not prove the proposed SAM 3.1 architecture works.

## Issue update convention

For any new issue record ID, discovery date, affected commit/files, severity, steps to reproduce, expected vs actual behavior, evidence, fix commit, regression test, and status. Never remove history when closing an issue. Replace OPEN/VERIFY with FIXED only after recording the verification command/result. Keep blockers separate from enhancements and research hypotheses.

## Sources

- [Official MOSEv2 files](https://huggingface.co/datasets/FudanCVL/MOSEv2/tree/main)
- [MOSEv2 website](https://mose.video/)
- [SAM 3.1 official repository](https://github.com/facebookresearch/sam3)
- [Legacy status](STATUS.md)
- [New architecture specification](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md)
