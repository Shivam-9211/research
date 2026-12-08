
import json

import cv2
import numpy as np
import pytest

from src.evaluate import evaluate, summarize
from src.main import main
from src.tracking_output import FrameOutput, plot_tracking
from src.video import open_video


def test_video_artifacts_and_evaluation(tmp_path, capsys):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    writer.write(frame)
    writer.write(frame)
    writer.release()

    main(["inspect", str(path), "--verify"])
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["decoded_frames"] == 2
    assert metadata["duration"] == pytest.approx(0.2)

    mask = np.zeros(frame.shape[:2], dtype=bool)
    mask[5:15, 5:15] = True
    with open_video(path) as (info, frames), FrameOutput(tmp_path, info, True) as output:
        output.write(0, next(frames), state="TRACKED", box=(5, 5, 15, 15), mask=mask)
        output.write(1, next(frames), state="LOST", elapsed=0.25)

    plot_tracking(tmp_path)
    assert (tmp_path / "tracking.png").stat().st_size > 0
    with open_video(tmp_path / "annotated.mp4") as (_, frames):
        assert sum(1 for _ in frames) == 2
    truth = tmp_path / "truth.csv"
    truth.write_text(
        "frame_index,occlusion,x1,y1,x2,y2,mask_path\n"
        "0,partial,5,5,15,15,masks/000000.png\n"
        "1,complete,,,,,\n", encoding="utf-8"
    )
    results = summarize(evaluate(tmp_path, truth, 0.5))
    assert results["success_rate"] == 1
    assert results["mean_box_iou"] == 1
    assert results["mean_mask_iou"] == 1
    assert results["complete_occlusion_false_positive_rate"] == 0
    assert results["processing_fps"] == 4


@pytest.mark.parametrize("exists", [False, True])
def test_invalid_input(tmp_path, exists):
    path = tmp_path / "bad.mp4"
    if exists:
        path.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        with open_video(path):
            pytest.fail("Invalid video opened")
