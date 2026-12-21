"""Checkpoint-free unit and smoke tests for src.tune and src.finetune."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml

from src.finetune import (
    TrainingWindow,
    compare_models,
    compute_step_loss,
    configure_trainable_modules,
    run_window_step,
    save_safe_checkpoint,
)
from src.geometry import Box
from src.mots_dataset import MOTSFrameGT, ManifestSequenceDataset
from src.multi_tracker import Detection
from src.tune import (
    CachedClip,
    config_diff,
    coordinate_search_candidates,
    evaluate_config_on_cached_clips,
    merge_config,
    parse_clip_spec,
    score_tuple,
    select_best_config,
)


def _make_rect_mask(h: int, w: int, box: Box) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


def _unit_feat(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=512).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def test_tune_config_helpers_and_best_selection() -> None:
    clips = parse_clip_spec("0005:0:30,0002:10:None")
    assert clips == [("0005", 0, 30), ("0002", 10, None)]

    base = {
        "yolo_confidence": 0.25,
        "acceptance_threshold": 0.75,
        "multi_person": {"w_iou": 0.45, "w_app": 0.35, "w_motion": 0.20},
    }
    merged = merge_config(base, {"yolo_confidence": 0.20, "w_iou": 0.55})
    assert merged["yolo_confidence"] == 0.20
    assert merged["multi_person"]["w_iou"] == 0.55
    assert merged["multi_person"]["w_app"] == 0.35

    diff = config_diff(base, merged)
    assert diff == {"yolo_confidence": 0.20, "multi_person": {"w_iou": 0.55}}

    # Tie-break: same HOTA -> higher IDF1 wins; same HOTA+IDF1 -> higher mean_mask_iou wins
    candidates = [
        {"name": "c1", "report": {"hota": 0.60, "idf1": 0.70, "mean_mask_iou": 0.80}},
        {"name": "c2", "report": {"hota": 0.60, "idf1": 0.75, "mean_mask_iou": 0.75}},
        {"name": "c3", "report": {"hota": 0.60, "idf1": 0.75, "mean_mask_iou": 0.85}},
    ]
    best = select_best_config(candidates)
    assert best["name"] == "c3"
    assert score_tuple(best["report"]) == (0.60, 0.75, 0.85)


def test_tune_cached_replay_and_coordinate_search(tmp_path: Path) -> None:
    h, w = 64, 64
    f_p1 = _unit_feat(11)
    f_p2 = _unit_feat(22)

    gt_frames: list[MOTSFrameGT] = []
    det_frames: list[list[Detection]] = []
    for t in range(4):
        b1 = (4 + t * 2, 8, 22 + t * 2, 44)
        b2 = (34 - t, 10, 52 - t, 46)
        m1 = _make_rect_mask(h, w, b1)
        m2 = _make_rect_mask(h, w, b2)
        gt_frames.append(
            MOTSFrameGT(
                frame_index=t,
                frame_num_1based=t + 1,
                image_path=None,
                instances={2001: m1, 2002: m2},
                boxes={2001: b1, 2002: b2},
                ignore_mask=np.zeros((h, w), dtype=bool),
            )
        )
        # Make one person have lower confidence (0.18) so lowering yolo_confidence helps recall
        det_frames.append(
            [
                Detection(
                    box=b1,
                    confidence=0.80,
                    mask=m1,
                    feature=f_p1,
                    mask_area=int(np.count_nonzero(m1)),
                ),
                Detection(
                    box=b2,
                    confidence=0.18,
                    mask=m2,
                    feature=f_p2,
                    mask_area=int(np.count_nonzero(m2)),
                ),
            ]
        )

    ds = ManifestSequenceDataset(gt_frames, seq="0005", start_frame=0)
    clip = CachedClip(
        seq="0005",
        start_frame=0,
        max_frames=4,
        frame_shape=(h, w),
        fps=30.0,
        frame_detections=det_frames,
        dataset=ds,  # type: ignore[arg-type]
    )

    base_cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    base_metrics = evaluate_config_on_cached_clips(base_cfg, [clip])
    assert base_metrics["detection_recall"] < 0.8

    baseline_entry, top_cands = coordinate_search_candidates(base_cfg, [clip], top_k=2)
    assert len(top_cands) >= 1
    assert top_cands[0]["train_metrics"]["hota"] >= baseline_entry["train_metrics"]["hota"]

    best_yaml = tmp_path / "best_config.yaml"
    best_yaml.write_text(
        yaml.safe_dump(top_cands[0]["config"], sort_keys=False), encoding="utf-8"
    )
    reloaded = yaml.safe_load(best_yaml.read_text(encoding="utf-8"))
    assert reloaded["yolo_confidence"] <= 0.18


def test_finetune_loss_gating_and_ignore_mask() -> None:
    h, w = 16, 16
    gt_mask = np.zeros((h, w), dtype=bool)
    gt_mask[2:6, 2:6] = True
    ignore_mask = np.zeros((h, w), dtype=bool)
    ignore_mask[0:8, 8:16] = True  # right half ignored

    # 1. Visible frame: ignore pixels should not affect loss or gradients
    logits_a = torch.zeros((1, 1, 8, 8), requires_grad=True)
    obj_a = torch.tensor([[0.5]], requires_grad=True)
    loss_a, info_a = compute_step_loss(logits_a, obj_a, gt_mask, ignore_mask)
    assert info_a["is_visible"] is True
    assert info_a["loss_bce"] > 0.0
    assert info_a["loss_dice"] > 0.0
    loss_a.backward()
    assert logits_a.grad is not None
    # Top-right quadrant (rows 0:4, cols 4:8 in 8x8 low-res) corresponds to ignore_mask -> 0 grad!
    assert torch.allclose(logits_a.grad[:, :, :4, 4:], torch.zeros(1, 1, 4, 4))
    assert float(logits_a.grad[:, :, 4:, 4:].abs().sum().item()) > 0.0
    assert float(logits_a.grad[:, :, :, :4].abs().sum().item()) > 0.0
    assert obj_a.grad is not None and float(obj_a.grad.item()) < 0.0

    # 2. Occluded/absent frame (gt_area == 0 outside ignore_mask): mask loss gated off
    gt_only_in_ignore = np.zeros((h, w), dtype=bool)
    gt_only_in_ignore[2:5, 10:14] = True  # completely inside ignore region
    logits_occ = torch.zeros((1, 1, 8, 8), requires_grad=True)
    obj_occ = torch.tensor([[1.0]], requires_grad=True)
    loss_occ, info_occ = compute_step_loss(
        logits_occ, obj_occ, gt_only_in_ignore, ignore_mask
    )
    assert info_occ["is_visible"] is False
    assert info_occ["loss_bce"] == 0.0
    assert info_occ["loss_dice"] == 0.0
    loss_occ.backward()
    assert logits_occ.grad is None
    assert obj_occ.grad is not None and float(obj_occ.grad.item()) > 0.0


class _TinyTrainableSAM2(torch.nn.Module):
    """Minimal SAM2-like module exercising configure_trainable_modules & run_window_step."""

    def __init__(self) -> None:
        super().__init__()
        self.image_size = 16
        self.use_high_res_features_in_sam = False
        self.image_encoder = torch.nn.Conv2d(3, 4, kernel_size=1)
        self.sam_mask_decoder = torch.nn.Conv2d(4, 1, kernel_size=1)
        self.memory_attention = torch.nn.Conv2d(4, 4, kernel_size=1)
        self.memory_encoder = torch.nn.Conv2d(1, 4, kernel_size=1)
        self.obj_ptr_proj = torch.nn.Linear(4, 4)
        self.obj_ptr_tpos_proj = torch.nn.Linear(4, 4)
        self.no_obj_embed_spatial = torch.nn.Parameter(torch.zeros(1, 4))
        self.no_obj_ptr = torch.nn.Parameter(torch.zeros(1, 4))
        self.score_head = torch.nn.Linear(4, 1)

    def _prepare_backbone_features(self, backbone_out):
        feat = backbone_out["backbone_fpn"][0]
        b, c, h, w = feat.shape
        vf = [feat.flatten(2).permute(2, 0, 1)]
        vp = [torch.zeros_like(vf[0])]
        return backbone_out, vf, vp, [(h, w)]

    def _track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dict,
        num_frames,
        track_in_reverse,
        prev_sam_mask_logits,
    ):
        h, w = feat_sizes[0]
        feat = current_vision_feats[0].permute(1, 2, 0).view(1, 4, h, w)
        if not is_init_cond_frame and output_dict["cond_frame_outputs"]:
            mem = output_dict["cond_frame_outputs"][0]["maskmem_features"]
            feat = self.memory_attention(feat + mem.mean(dim=(-2, -1), keepdim=True))
        low_res = self.sam_mask_decoder(feat)
        high_res = torch.nn.functional.interpolate(
            low_res, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )
        pooled = feat.mean(dim=(-2, -1))
        obj_ptr = self.obj_ptr_proj(pooled) + self.no_obj_ptr * 0.1
        obj_score = self.score_head(pooled)
        current_out = {"point_inputs": point_inputs, "mask_inputs": mask_inputs}
        sam_outputs = (low_res, high_res, torch.ones(1, 1), low_res, high_res, obj_ptr, obj_score)
        return current_out, sam_outputs, None, None

    def _encode_memory_in_output(
        self,
        current_vision_feats,
        feat_sizes,
        point_inputs,
        run_mem_encoder,
        high_res_masks,
        object_score_logits,
        current_out,
    ):
        mem = self.memory_encoder(torch.sigmoid(high_res_masks))
        mem = mem + self.no_obj_embed_spatial[..., None, None] * 0.0
        current_out["maskmem_features"] = mem
        current_out["maskmem_pos_enc"] = [torch.zeros_like(mem)]


def test_finetune_freeze_window_step_and_weights_only_ckpt(tmp_path: Path) -> None:
    model = _TinyTrainableSAM2()
    # Patch image_encoder forward to return backbone dict
    orig_enc = model.image_encoder

    class _EncWrap(torch.nn.Module):
        def __init__(self, conv):
            super().__init__()
            self.conv = conv

        def forward(self, x):
            y = self.conv(x)
            return {"backbone_fpn": [y], "vision_pos_enc": [torch.zeros_like(y)]}

    model.image_encoder = _EncWrap(orig_enc)
    trainable = configure_trainable_modules(model)
    assert len(trainable) > 0
    assert not model.image_encoder.training
    for p in model.image_encoder.parameters():
        assert not p.requires_grad
    for p in model.sam_mask_decoder.parameters():
        assert p.requires_grad

    # Create 3-frame synthetic dataset on disk (frame 0 visible, frame 1 occluded, frame 2 visible)
    h, w = 16, 16
    frames_gt: list[MOTSFrameGT] = []
    for t in range(3):
        img_path = tmp_path / f"{t + 1:06d}.jpg"
        cv2.imwrite(str(img_path), np.full((h, w, 3), 120 + t * 20, dtype=np.uint8))
        if t == 1:
            instances = {}
            boxes = {}
        else:
            m = _make_rect_mask(h, w, (2, 2, 10, 10))
            instances = {2001: m}
            boxes = {2001: (2, 2, 10, 10)}
        frames_gt.append(
            MOTSFrameGT(
                frame_index=t,
                frame_num_1based=t + 1,
                image_path=img_path,
                instances=instances,
                boxes=boxes,
                ignore_mask=np.zeros((h, w), dtype=bool),
            )
        )

    ds = ManifestSequenceDataset(frames_gt, seq="0005", start_frame=0)
    win = TrainingWindow(
        seq="0005",
        start_frame=0,
        window_len=3,
        instance_ids=(2001,),
        has_occlusion=True,
    )
    _, metrics = run_window_step(model, win, ds, device="cpu", training=True)  # type: ignore[arg-type]
    assert metrics["visible_steps"] == 1.0
    assert metrics["occluded_steps"] == 1.0
    assert metrics["loss"] > 0.0
    assert all(p.grad is None for p in model.image_encoder.parameters())
    assert model.sam_mask_decoder.weight.grad is not None
    assert model.memory_encoder.weight.grad is not None

    ckpt_path = tmp_path / "safe_ckpt.pt"
    save_safe_checkpoint(
        model,
        ckpt_path,
        meta={
            "epoch": 1,
            "val_loss": float(metrics["loss"]),
            "train_seqs": ["0005", "0002"],
            "note": "plain primitives only",
        },
    )
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "model" in loaded and "meta" in loaded
    assert loaded["meta"]["epoch"] == 1
    model.load_state_dict(loaded["model"])


def test_compare_models_deduplicates_identical_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_cfg_path = tmp_path / "default.yaml"
    tuned_cfg_path = tmp_path / "best_config.yaml"
    pretrained_ckpt = tmp_path / "pretrained.pt"
    finetuned_ckpt = tmp_path / "finetuned.pt"
    pretrained_ckpt.write_bytes(b"pretrained")
    finetuned_ckpt.write_bytes(b"finetuned")

    cfg_dict = {
        "device": "cpu",
        "yolo_confidence": 0.25,
        "acceptance_threshold": 0.75,
        "multi_person": {"w_iou": 0.45, "w_app": 0.35, "w_motion": 0.20},
    }
    default_cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
    tuned_cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=True), encoding="utf-8")

    calls: list[tuple[str, str, Path | None]] = []

    def fake_eval(
        cfg,
        mots_root,
        *,
        seq: str,
        start_frame: int,
        max_frames: int | None,
        output_dir: Path,
        device: str,
        sam_checkpoint: Path | None = None,
        iou_threshold: float = 0.5,
    ):
        calls.append((seq, output_dir.name, sam_checkpoint))
        is_finetuned = sam_checkpoint == finetuned_ckpt
        return {
            "output_dir": str(output_dir),
            "wall_time_s": 2.5 if is_finetuned else 1.5,
            "report": {
                "hota": 0.62 if is_finetuned else 0.58,
                "idf1": 0.70 if is_finetuned else 0.65,
                "mean_mask_iou": 0.80,
                "detection_precision": 0.85,
                "detection_recall": 0.75,
                "idsw": 1 if is_finetuned else 2,
                "processing_fps": 1.2,
            },
        }

    monkeypatch.setattr("src.finetune.run_full_validation_eval", fake_eval)

    comparison_out = tmp_path / "comparison"
    summary = compare_models(
        default_config_path=default_cfg_path,
        tuned_config_path=tuned_cfg_path,
        pretrained_checkpoint=pretrained_ckpt,
        finetuned_checkpoint=finetuned_ckpt,
        mots_root=tmp_path / "mots",
        output_dir=comparison_out,
        eval_seqs=("0009", "0011"),
    )

    assert len(calls) == 4
    for seq in ("0009", "0011"):
        seq_calls = [c for c in calls if c[0] == seq]
        assert len(seq_calls) == 2
        assert [c[1] for c in seq_calls] == [
            f"{seq}_pretrained_default",
            f"{seq}_finetuned_tuned",
        ]

    written = json.loads((comparison_out / "comparison_summary.json").read_text(encoding="utf-8"))
    assert written == summary
    for seq in ("0009", "0011"):
        seq_res = written["results"][seq]
        assert set(seq_res.keys()) == {
            "pretrained_default",
            "pretrained_tuned",
            "finetuned_tuned",
        }
        assert "identical_to" not in seq_res["pretrained_default"]
        assert "identical_to" not in seq_res["finetuned_tuned"]
        assert seq_res["pretrained_tuned"]["identical_to"] == "pretrained_default"
        assert (
            seq_res["pretrained_tuned"]["output_dir"]
            == seq_res["pretrained_default"]["output_dir"]
        )
        assert (
            seq_res["pretrained_tuned"]["wall_time_s"]
            == seq_res["pretrained_default"]["wall_time_s"]
        )
        assert (
            seq_res["pretrained_tuned"]["report"]
            == seq_res["pretrained_default"]["report"]
        )
