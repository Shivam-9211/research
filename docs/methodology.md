
# Methodology

## Reference and assignment

Frame indices are zero based. Boxes use half-open pixel coordinates `(x1,y1,x2,y2)`. After target selection, take the tight mask bounding rectangle. For baseline B, set background pixels inside that crop to zero while preserving foreground pixel values. Baseline A uses the original pixels inside the rectangle. Both use the same ImageNet resize, center crop, scaling, and normalization. The pooled ResNet-18 layer produces a unit-normalized vector of length 512.

For every subsequent frame, YOLO emits only person detections. Baseline B encodes the image once and prompts the SAM image predictor with each detection box. Skip empty masks and invalid features. Cosine similarity is the dot product divided by both L2 norms. Accept the best candidate only when its score strictly exceeds the configured threshold, its lead over the runner-up meets the ambiguity margin, and its center is consistent with the last accepted observation while the movement gate is active. A tie is always rejected. The gate expires after a short configurable gap. The first-frame appearance vector stays fixed.

Rejected observations transition from UNCERTAIN to LOST after the configured number of consecutive misses or rejections. Both states have blank predicted geometry. Baseline C reports TRACKED when native SAM emits a nonempty visible mask and LOST when it emits an empty mask. A lost observation can result from occlusion, exit, missed detection, or model error.

## Annotation format and evaluation

Supply a CSV with these columns and one row per annotated frame. Mask files are optional binary PNGs, relative to the CSV. Label each annotated frame in an occlusion interval with the respective state. Omit unlabeled frames and out-of-scene frames unless the protocol defines their meaning separately.

| frame_index | occlusion | x1 | y1 | x2 | y2 | mask_path |
|---|---|---|---|---|---|---|
| 0 | none | 10 | 20 | 100 | 170 | masks/000000.png |
| 1 | partial | 15 | 20 | 80 | 170 | masks/000001.png |
| 2 | complete | | | | | |

Visible annotations use visible-region boxes and masks. A visible frame succeeds when its box IoU meets the specified threshold, with missed visible observations assigned IoU zero. Center error is averaged over visible frames with an emitted box. For complete occlusion, success means no accepted target output. Report the false positive rate for that group. Mask IoU compares available masks against annotated visible pixels. A missed observation represents an empty prediction. Omit mask annotations when evaluating A, which has no segmentation capability after initialization.

Results include per-frame diagnostics and overall and per-occlusion summaries. Report inference throughput as the number of timed frames divided by their summed inference time. Initialization, video encoding, C frame staging, and plotting are outside this timing. Frame-zero timing and unavailable scores are blank. Timestamps use frame index divided by source FPS.

Compare A, B, and C with the same videos, shared initialization, identical annotation protocol, and declared hardware. Tune thresholds on development clips before evaluating a held-out test set.
