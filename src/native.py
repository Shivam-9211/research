
"""Native SAM 2.1 propagation conditioned on the shared first-frame mask."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .geometry import mask_box
from .video import save_image


def propagate(first, frames, mask, config, device):
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        config["sam_config"], config["sam_checkpoint"], device=device,
        apply_postprocessing=False
    )
    # Feed the same OpenCV-decoded frame order to SAM and the output writer.
    # Meta's directory loader requires numbered JPEGs. Keep original pixels for overlays.
    with TemporaryDirectory(dir=config["scratch_directory"]) as scratch:
        root = Path(scratch)
        for index, frame in enumerate(frames, 1):
            save_image(root / f"{index:06d}.png", frame)
            save_image(root / f"{index:06d}.jpg", frame)
        if not (root / "000001.jpg").exists():
            return
        save_image(root / "000000.jpg", first)
        state = predictor.init_state(
            str(root), offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=mask)
        predictions = iter(predictor.propagate_in_video(state, start_frame_idx=0))
        next(predictions)  # Frame 0 was already written with the confirmed mask.
        while True:
            start = perf_counter()
            prediction = next(predictions, None)
            if prediction is None:
                break
            index, _, logits = prediction
            visible = (logits[0, 0] > 0).cpu().numpy()
            elapsed = perf_counter() - start
            box = mask_box(visible)
            import cv2
            frame = cv2.imdecode(np.frombuffer(
                (root / f"{index:06d}.png").read_bytes(), dtype=np.uint8
            ), cv2.IMREAD_COLOR)
            yield index, frame, dict(
                state="TRACKED" if box is not None else "LOST", box=box,
                mask=visible if box is not None else None, elapsed=elapsed
            )
