
# Research log

## Initial baseline

- The repository contained a README and a staged YOLOv8n checkpoint. The initial Git history contained no detector code.
- A and B share the detector, pretrained appearance encoder, rejection logic, and initialization geometry to isolate the effect of suppressing crop backgrounds. C receives the confirmed mask from the same point-prompted initialization.
- Hypothesis to evaluate on held-out video. Background suppression may reduce background-driven mismatches, while partial occlusion or segmentation errors may remove useful appearance cues.
- Native propagation can drift or predict a false visible mask during complete occlusion. The evaluation measures those false positive frames explicitly.
- Short-term displacement is a continuity check. Long occlusions, similar clothing, pose changes, and detector misses remain open research gaps.
- No annotated research videos were supplied. Benchmark results and comparative performance claims are pending.
