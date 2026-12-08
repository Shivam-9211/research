
# Research log

## Initial baseline

- The repository contained a README and a staged YOLOv8n checkpoint. The initial Git history contained no detector code.
- A and B share the detector, pretrained appearance encoder, rejection logic, and initialization geometry to isolate the effect of suppressing crop backgrounds. C receives the confirmed mask from the same point-prompted initialization.
- Background suppression may reduce background-driven mismatches. Partial occlusion and segmentation errors may remove useful appearance cues. Test both hypotheses on held-out video.
- Native propagation can drift or predict a false visible mask during complete occlusion. The evaluation measures those false positives explicitly.
- Short-term displacement is a continuity check. Long occlusions, similar clothing, pose changes, and detector misses remain open research gaps.

## CPU integration smoke test

Built a six-frame 512 × 512 MP4 at 5 FPS from the public-domain NASA portrait bundled as `skimage.data.astronaut()`. Frames 0, 1, and 5 used the portrait. Frames 2–4 were blank. The model runs shared one first-frame mask. The first run used `--point 225,217,1`. The refined run used `--point 220,116,1 --point 224,265,1 --point 118,230,1`. [Fixture source and rights](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The single point produced a 5,001-pixel mask. Both appearance variants rejected the visible candidates on frames 1 and 5. The refined prompts produced a 100,557-pixel mask and all three baselines tracked frames 0, 1, and 5. A and B reported UNCERTAIN, UNCERTAIN, LOST on the blank frames. C reported LOST on all three.

| Refined run | Similarity on frame 1 | Similarity on frame 5 | False positives on blank frames |
|---|---:|---:|---:|
| A | 0.9763 | 0.9720 | 0/3 |
| B | 0.9627 | 0.9500 | 0/3 |
| C | | | 0/3 |

Only the blank frames were labeled for the model smoke evaluation. Visible box IoU, mask IoU, and center error were therefore unavailable. The fixture verifies execution, initialization sensitivity, and missing-target output. Benchmark results and comparative performance claims require annotated real video.
