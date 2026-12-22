# Research Questions and Approach Log

Updated: 22 December 2026  
Project: Occlusion-aware multi-person tracking using SAM 3.1, ViT-B/16 and Kalman filtering.  
Purpose: Track questions, decisions, methods, evidence, and remaining experiments. "Decision made" is not the same as empirical proof. Add evidence and commit links when new experiments are completed.

## Research problem

Can a SAM-based person tracker preserve stable video-local person identities in complex scenes, including partial and complete occlusion, by combining video mask propagation, appearance representation, uncertainty-aware Kalman prediction and adaptive association?

Our original work implemented a YOLOv8 + SAM 2.1 + ResNet-18 + heuristic constant-velocity tracker. This remains a baseline. The new specification is committed to main but the new pipeline has not yet been implemented or benchmarked in the published repository.

## A. Questions resolved at the design / methodology level

| ID | Question | Selected approach / answer | Status and evidence |
| --- | --- | --- | --- |
| RQ-01 | What problem are we solving? | Continuous multi-person tracking, identity preservation and re-identification after occlusion; measure visible masks and internal prediction separately. | Scope defined. |
| RQ-02 | How can people be detected without YOLO? | SAM 3.1 semantic concept prompt "person"; use its native instance discovery and multiplex propagation. SAM 2.1 only segments candidates without intrinsic person-class prompts. | Model selected, not implemented. See official SAM 3.1 repository and spec. |
| RQ-03 | How should segmentation and mask propagation work? | SAM 3.1 produces visible instance masks and carries temporal memory through sequential frames. Validate masks/scores/IDs and separate native SAM IDs from persistent research IDs. | Design defined, needs integration tests. |
| RQ-04 | How can the same person be recognized across frames? | ViT-B/16 pretrained appearance representation, masked RGB crops, 768-dimensional class-token embedding, L2 normalization and cosine similarity. Keep reliable anchor/EMA features, freeze updates when contaminated. | Selected. Fine-tune only if evidence warrants, on annotated training identities. |
| RQ-05 | How to track an invisible person? | Independent per-person Kalman predict/correct model (center, size, velocity, covariance); prediction-only during invisibility. No invented visible masks. | Selected math; implementation and tests pending. |
| RQ-06 | How to combine visual and motion evidence? | Gated Hungarian assignment using mask or box IoU, ViT cosine similarity and Mahalanobis motion consistency. Compare fixed versus visibility-aware adaptive weighting. | Proposed hypothesis; not proven. |
| RQ-07 | How to recover identity after occlusion? | Retain reliable appearance features, predict position/covariance, reassociate on reappearance with ambiguity rejection; manage NEW/TRACKED/OCCLUDED/LOST/REENTERED/EXITED lifecycle. | Proposed; needs long-gap and crowded tests. |
| RQ-08 | Why not train from scratch? | Start with pretrained SAM and ViT, calibrate statistical tracking and association on development data, then selectively fine-tune. This isolates contribution and reduces compute burden. | Decision made; training plan pending. |
| RQ-09 | Is Kinetics-400 appropriate as the primary dataset? | No for direct supervised segmentation/identity tracking: standard dataset supplies action labels per clip, not person instance masks or tracking IDs. Optional curated pseudo-label research later. | Decision made; exact resized 161 GB edition not verified. |
| RQ-10 | MOSEv2 or YouTube-VIS 2021? | Select MOSEv2 as primary occlusion research dataset: emphasizes disappearance/reappearance and complex scenes, has 5,024 videos and 701,976+ masks across 200 categories. YouTube-VIS 2021 (3,859 videos, approximately 232k annotations) is stronger for category-wide instance discovery; keep MOTSChallenge complementary for fully annotated person tracking. | Decision made after official dataset comparison; no download yet. |
| RQ-11 | How should MOSEv2 be used for a person-only system? | Inspect metadata and selected masks, establish person-target subset and sequence-level splits. MOSEv2 target annotations do not necessarily cover every visible person. Separate standard mask-initialized VOS and text-prompt all-person evaluation. | Protocol proposed; actual counts and available annotations pending. |
| RQ-12 | Which metrics should be used? | HOTA/DetA/AssA, IDF1, ID switches, recall, precision/F1, mask IoU, occlusion recovery rate/delay, processing FPS, GPU memory; for VOS use official region/boundary and disappearance/reappearance scores on matched protocol. | Defined; report denominators and standard metric definitions. |
| RQ-13 | How can we show our actual contribution? | Ablate native SAM 3.1, +ViT, +Kalman, +both fixed weights, +adaptive weights; compare identical inputs, prompt, frames and hardware where possible. | Experiment designed, pending results. Novelty requires a literature comparison. |
| RQ-14 | How avoid data leakage? | Split by whole video/sequence, never use test GT to initialize automatic detection, tune on development/validation only. Reserve an untouched final benchmark, since prior 0011 errors were inspected. | Methodology defined. |
| RQ-15 | How to run on available hardware? | Legacy machine recorded CPU-only Windows Python 3.10/PyTorch 2.5.1; separate supported SAM 3.1 GPU environment, CPU-friendly tests, verified real-GPU runs. | Compatibility gap remains. |
| RQ-16 | How download MOSEv2 without an AI agent? | Persistent resumable downloader, checkpoint files and Windows Task Scheduler recovery, validated official source revision and SHA256. Use disarm/pause/start controls. | Approach selected; **not yet published or verified**. See [bug tracker](BUG_TRACKER.md). |

## B. Questions investigated in the legacy baseline (documented historical evidence)

These figures are from the repository's written experiment records, not independently reproduced in the current review.

| ID | Question investigated | Approach | Finding / limitation |
| --- | --- | --- | --- |
| LQ-01 | Can three single-person tracking baselines be built? | A: bounding box appearance; B: SAM foreground appearance; C: native SAM propagation with shared initialization. | Implemented and smoke-tested as documented. |
| LQ-02 | How to handle multiple people and arrivals/re-entry? | Two-stage Hungarian matching, duplicate suppression, state machine and SAM registration/reseeding. | Legacy implementation and regression tests documented. |
| LQ-03 | Can association weights/thresholds be tuned? | Cached replay and coordinate search on 0005/0002; validate on 0009. | A candidate improved train replay but performed worse on validation; default configuration retained. |
| LQ-04 | Does SAM 2.1 fine-tuning help? | Frozen image encoder, 2 epochs, 8 training windows of 4 frames and 3 validation windows. | Validation loss dropped from 0.0682 to 0.0629; held-out short-clip HOTA changed from 0.7018 to 0.7024. This is preliminary, not proof of generalization. |
| LQ-05 | Why were pedestrians missed? | Analyze missed vs matched box sizes; validate higher detector resolution on train/val, then run held-out confirmation. | On 0011 frames 0–29, increasing YOLO input from 640 to 1280 improved recall 64.74% to 82.62% and HOTA 70.24% to 76.00%; ID switches rose from 0 to 3. Resolution, not fine-tuning alone, drove the larger gain. |
| LQ-06 | Is the historical tracker CPU feasible and tested? | Model smoke runs plus checkpoint-free unit/regression tests. | 58 passed / 14 warnings reported; processing speed was far below real time and only short clips were compared. |

## C. Open scientific questions — must be answered experimentally

- [ ] SQ-01: What is baseline SAM 3.1 performance under the relevant automatic person-detection vs target-conditioned VOS protocols?
- [ ] SQ-02: How much does ViT-B/16 improve identity consistency over native SAM IDs?
- [ ] SQ-03: How much does a true Kalman filter reduce ID switches and recovery delay during short, medium and prolonged occlusions?
- [ ] SQ-04: Does adaptive association improve HOTA/IDF1 or recovery rate relative to fixed weights?
- [ ] SQ-05: Which visibility/reliability features best distinguish occlusion from exit, low confidence or missed detection?
- [ ] SQ-06: When is a prediction too uncertain to safely associate a returning target? How do camera motion and multi-shot cuts affect Kalman predictions?
- [ ] SQ-07: Is ViT re-ID fine-tuning needed? Do person masks improve appearance embeddings over ordinary crops?
- [ ] SQ-08: How many MOSEv2 person tracks/sequences support reliable supervision, and how does performance generalize to independent MOTS sequences?
- [ ] SQ-09: What are GPU inference speed, memory capacity and scalability across crowded scenes?
- [ ] SQ-10: What is the literature-verified original research contribution beyond integrating three existing algorithms?

## D. Dataset acquisition decision and immediate next step

Official source: [FudanCVL/MOSEv2](https://huggingface.co/datasets/FudanCVL/MOSEv2/tree/main). Approximate repository size is 84.8 GB (recheck actual lengths/revision). The 3 train parts sum to approximately 58 GB, validation archive is approximately 26.7 GB. Public validation annotations support the official target-conditioned evaluation protocol; use appropriate local labeled holdout or official server rather than assuming unseen validation masks are publicly available.

GitHub was inspected on 22 Dec 2026 at main commit `a5e3cdc0cb6ab6d5661fc1b4a5f7581166ec8ea1`. Only main and the SAM 2.1 baseline branch were visible; the downloader scripts/tests and SAM 3.1 implementation were absent. **Download not started** because readiness could not be verified. First publish setup-only downloader code, verify tests and Windows preflight/scheduler, then run the approved explicit start command on the target machine.

## E. Research and engineering update template

For each question record: question ID/date, hypothesis, method and why, exact dataset/split/commit/config, measured evidence (actual values and test command), limitations, conclusion, next step, and status (OPEN, DESIGN DECIDED, EXPERIMENT RUN, REPRODUCED). For bugs and operational readiness, update [BUG_TRACKER.md](BUG_TRACKER.md). Do not replace unanswered questions with invented findings.

## References

- [Research specification](docs/SAM31_VIT_KALMAN_RESEARCH_SPEC.md)
- [Historical progress](PROGRESS.md) and [status](STATUS.md)
- [MOSEv2 paper](https://arxiv.org/abs/2508.05630)
- [MOSEv2 official website](https://mose.video/)
- [YouTube-VIS official dataset statistics](https://youtube-vos.org/dataset/vis/)
- [Kinetics original paper](https://arxiv.org/abs/1705.06950)
- [SAM 3.1 official release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
