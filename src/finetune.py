"""CPU-feasible SAM 2.1 Tiny fine-tuning on MOTSChallenge and 3-way evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .mots_dataset import (
    IGNORE_CLASS_ID,
    IGNORE_PIXEL_VALUE,
    PEDESTRIAN_CLASS_ID,
    PEDESTRIAN_ID_MIN,
    PEDESTRIAN_ID_MAX,
    TEST_SEQS,
    MOTSSequenceDataset,
    _parse_mots_txt,
)
from .multi_sam import SAM2_IMAGE_MEAN, SAM2_IMAGE_STD
from .tune import load_config, resolve_device, run_full_validation_eval


@dataclass(frozen=True)
class TrainingWindow:
    """Consecutive K-frame clip window with selected active pedestrian IDs."""

    seq: str
    start_frame: int
    window_len: int
    instance_ids: tuple[int, ...]
    has_occlusion: bool


def configure_trainable_modules(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Freeze image_encoder & static prompts; train decoder, memory, and score heads."""
    model.requires_grad_(False)

    trainable_module_names = (
        "sam_mask_decoder",
        "memory_attention",
        "memory_encoder",
        "obj_ptr_proj",
        "obj_ptr_tpos_proj",
    )
    for name in trainable_module_names:
        mod = getattr(model, name, None)
        if mod is not None:
            mod.requires_grad_(True)

    for param_name in ("no_obj_embed_spatial", "no_obj_ptr"):
        param = getattr(model, param_name, None)
        if isinstance(param, torch.nn.Parameter):
            param.requires_grad_(True)

    model.train()
    image_encoder = getattr(model, "image_encoder", None)
    if image_encoder is not None:
        image_encoder.eval()
        image_encoder.requires_grad_(False)

    return [p for p in model.parameters() if p.requires_grad]


def preprocess_bgr_tensor(bgr_frame: np.ndarray, image_size: int = 1024) -> torch.Tensor:
    """Convert BGR uint8 HxWx3 frame into normalized float32 [1, 3, S, S] tensor."""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .permute(2, 0, 1)
        .to(dtype=torch.float32)
        / 255.0
    )
    mean = torch.tensor(SAM2_IMAGE_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(SAM2_IMAGE_STD, dtype=torch.float32)[:, None, None]
    return ((tensor - mean) / std).unsqueeze(0)


def _prepare_trainable_backbone_features(
    model: Any, raw_backbone_out: dict[str, Any]
) -> tuple[dict[str, Any], list[torch.Tensor], list[torch.Tensor], list[tuple[int, int]]]:
    """Apply trainable conv_s0/conv_s1 on frozen encoder outputs and flatten."""
    backbone_out = {
        "backbone_fpn": list(raw_backbone_out["backbone_fpn"]),
        "vision_pos_enc": list(raw_backbone_out["vision_pos_enc"]),
    }
    if getattr(model, "use_high_res_features_in_sam", False):
        backbone_out["backbone_fpn"][0] = model.sam_mask_decoder.conv_s0(
            backbone_out["backbone_fpn"][0]
        )
        backbone_out["backbone_fpn"][1] = model.sam_mask_decoder.conv_s1(
            backbone_out["backbone_fpn"][1]
        )
    return model._prepare_backbone_features(backbone_out)


def compute_step_loss(
    low_res_masks: torch.Tensor,
    object_score_logits: torch.Tensor,
    gt_mask: np.ndarray,
    ignore_mask: np.ndarray,
    *,
    obj_score_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute ignore-masked BCE+Dice loss gated by visibility + object-score BCE loss.

    - `object_score_logits`: `[B, 1]` always supervised against `1.0` if `gt_area > 0`
      outside `ignore_mask`, else `0.0`.
    - `low_res_masks`: `[B, 1, H_lr, W_lr]` BCE + Dice loss evaluated strictly on
      `~ignore_mask` pixels and **only** when `is_visible = (gt_area > 0)`.
    """
    device = low_res_masks.device
    gt_bool = np.asarray(gt_mask, dtype=bool)
    ign_bool = np.asarray(ignore_mask, dtype=bool)
    if gt_bool.shape != ign_bool.shape:
        raise ValueError(
            f"gt_mask shape {gt_bool.shape} != ignore_mask shape {ign_bool.shape}"
        )

    visible_gt = gt_bool & (~ign_bool)
    gt_area = int(np.count_nonzero(visible_gt))
    is_visible = gt_area > 0

    obj_target = torch.tensor(
        [[1.0 if is_visible else 0.0]], dtype=torch.float32, device=device
    )
    loss_obj = F.binary_cross_entropy_with_logits(
        object_score_logits.view(1, 1).float(), obj_target
    )

    if not is_visible:
        total = obj_score_weight * loss_obj
        return total, {
            "is_visible": False,
            "gt_area": 0,
            "loss_total": float(total.detach().cpu().item()),
            "loss_obj": float(loss_obj.detach().cpu().item()),
            "loss_bce": 0.0,
            "loss_dice": 0.0,
        }

    h_lr, w_lr = low_res_masks.shape[-2:]
    gt_t = torch.from_numpy(visible_gt.astype(np.float32))[None, None].to(device)
    ign_t = torch.from_numpy(ign_bool.astype(np.float32))[None, None].to(device)

    gt_lr = (
        F.interpolate(gt_t, size=(h_lr, w_lr), mode="bilinear", align_corners=False)
        >= 0.5
    ).float()
    valid_lr = (
        F.interpolate(ign_t, size=(h_lr, w_lr), mode="nearest") < 0.5
    ).float()

    # Clamp extreme NO_OBJ_SCORE (-1024.0) placeholders to avoid numerical spikes
    logits = torch.clamp(low_res_masks.float(), min=-20.0, max=20.0)
    valid_sum = valid_lr.sum()
    if float(valid_sum.item()) <= 0.0:
        loss_bce = logits.new_zeros(())
        loss_dice = logits.new_zeros(())
    else:
        bce_map = F.binary_cross_entropy_with_logits(logits, gt_lr, reduction="none")
        loss_bce = (bce_map * valid_lr).sum() / valid_sum

        probs = torch.sigmoid(logits) * valid_lr
        target = gt_lr * valid_lr
        inter = (probs * target).sum()
        union = probs.sum() + target.sum()
        loss_dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)

    total = obj_score_weight * loss_obj + loss_bce + loss_dice
    return total, {
        "is_visible": True,
        "gt_area": gt_area,
        "loss_total": float(total.detach().cpu().item()),
        "loss_obj": float(loss_obj.detach().cpu().item()),
        "loss_bce": float(loss_bce.detach().cpu().item()),
        "loss_dice": float(loss_dice.detach().cpu().item()),
    }


def _scan_sequence_windows(
    mots_root: Path,
    seq: str,
    *,
    window_len: int = 5,
    max_windows: int = 8,
    max_instances: int = 3,
    stride: int = 20,
    min_frame0_area: int = 128,
) -> list[TrainingWindow]:
    """Scan a MOTS sequence via instances_txt to sample K-frame training/val windows."""
    base_dir = mots_root / "train" if (mots_root / "train").is_dir() else mots_root
    txt_path = base_dir / "instances_txt" / f"{seq}.txt"
    by_frame, _ = _parse_mots_txt(txt_path)
    images_dir = base_dir / "images" / seq
    frame_files = sorted(
        (
            p
            for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda p: int(p.stem),
    )
    frame_nums = [int(p.stem) for p in frame_files]
    total_frames = len(frame_files)
    if total_frames < window_len:
        return []

    frame_pids: dict[int, set[int]] = {}
    for fnum, entries in by_frame.items():
        pids = {
            obj_id
            for obj_id, class_id, _, _, _ in entries
            if class_id == PEDESTRIAN_CLASS_ID
            and PEDESTRIAN_ID_MIN <= obj_id < PEDESTRIAN_ID_MAX
            and class_id != IGNORE_CLASS_ID
            and obj_id != IGNORE_PIXEL_VALUE
        }
        frame_pids[fnum] = pids

    occlusion_candidates: list[TrainingWindow] = []
    regular_candidates: list[TrainingWindow] = []
    ds = MOTSSequenceDataset(mots_root, seq=seq, start_frame=0, max_frames=None, source="png")

    for start in range(0, total_frames - window_len + 1, stride):
        f0_1based = frame_nums[start]
        pids_0 = sorted(frame_pids.get(f0_1based, set()))
        if not pids_0:
            continue

        # Check frame-0 visibility outside ignore mask and later occlusion/disappearance
        f0_gt = ds[start]
        valid_0: list[tuple[int, int]] = []
        for pid in pids_0:
            mask0 = f0_gt.instances.get(pid)
            if mask0 is None:
                continue
            area0 = int(np.count_nonzero(mask0 & (~f0_gt.ignore_mask)))
            if area0 >= min_frame0_area:
                valid_0.append((pid, area0))
        if not valid_0:
            continue

        occluded_pids: list[int] = []
        steady_pids: list[int] = []
        for pid, _ in sorted(valid_0, key=lambda x: x[1], reverse=True):
            absent_later = any(
                pid not in frame_pids.get(frame_nums[start + dt], set())
                for dt in range(1, window_len)
            )
            if absent_later:
                occluded_pids.append(pid)
            else:
                steady_pids.append(pid)

        selected = (occluded_pids + steady_pids)[:max_instances]
        win = TrainingWindow(
            seq=seq,
            start_frame=start,
            window_len=window_len,
            instance_ids=tuple(selected),
            has_occlusion=bool(occluded_pids),
        )
        if occluded_pids:
            occlusion_candidates.append(win)
        else:
            regular_candidates.append(win)

    n_occ = min(len(occlusion_candidates), max(1, max_windows // 3))
    chosen = occlusion_candidates[:n_occ]
    remaining = max_windows - len(chosen)
    if remaining > 0:
        if len(regular_candidates) <= remaining:
            chosen.extend(regular_candidates)
        else:
            idxs = np.linspace(0, len(regular_candidates) - 1, remaining, dtype=int)
            chosen.extend(regular_candidates[int(i)] for i in idxs)
    return chosen[:max_windows]


def run_window_step(
    model: Any,
    window: TrainingWindow,
    dataset: MOTSSequenceDataset,
    *,
    device: str,
    training: bool,
    obj_score_weight: float = 0.25,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Run forward pass (and backward if training=True) on one K-frame window."""
    image_size = int(getattr(model, "image_size", 1024))
    K = window.window_len

    frames_gt = [dataset[window.start_frame + t] for t in range(K)]
    raw_backbones: list[dict[str, Any]] = []
    with torch.no_grad():
        for fg in frames_gt:
            assert fg.image_path is not None
            bgr = cv2.imdecode(
                np.frombuffer(fg.image_path.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if bgr is None:
                raise ValueError(f"Failed to read frame {fg.image_path}")
            img_t = preprocess_bgr_tensor(bgr, image_size=image_size).to(device)
            raw_backbones.append(model.image_encoder(img_t))

    num_inst = len(window.instance_ids)
    total_loss_val = 0.0
    total_obj_val = 0.0
    total_bce_val = 0.0
    total_dice_val = 0.0
    visible_steps = 0
    occluded_steps = 0
    steps_count = 0

    last_loss_tensor: torch.Tensor | None = None

    for pid in window.instance_ids:
        gt0 = frames_gt[0].instances.get(pid)
        if gt0 is None:
            continue
        vis0 = gt0 & (~frames_gt[0].ignore_mask)
        if not np.any(vis0):
            continue

        mask0_t = torch.from_numpy(vis0.astype(np.float32))[None, None].to(device)
        if mask0_t.shape[-2:] != (image_size, image_size):
            mask0_t = F.interpolate(
                mask0_t,
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            mask0_t = (mask0_t >= 0.5).float()

        output_dict: dict[str, dict[int, dict[str, Any]]] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }

        # Frame 0 conditioning
        _, vf0, vp0, fs0 = _prepare_trainable_backbone_features(model, raw_backbones[0])
        out0, sam0, _, _ = model._track_step(
            frame_idx=0,
            is_init_cond_frame=True,
            current_vision_feats=vf0,
            current_vision_pos_embeds=vp0,
            feat_sizes=fs0,
            point_inputs=None,
            mask_inputs=mask0_t,
            output_dict=output_dict,
            num_frames=K,
            track_in_reverse=False,
            prev_sam_mask_logits=None,
        )
        out0["pred_masks"] = sam0[3]
        out0["pred_masks_high_res"] = sam0[4]
        out0["obj_ptr"] = sam0[5]
        out0["object_score_logits"] = sam0[6]
        model._encode_memory_in_output(
            current_vision_feats=vf0,
            feat_sizes=fs0,
            point_inputs=None,
            run_mem_encoder=True,
            high_res_masks=sam0[4],
            object_score_logits=sam0[6],
            current_out=out0,
        )
        output_dict["cond_frame_outputs"][0] = out0

        inst_losses: list[torch.Tensor] = []
        for t in range(1, K):
            _, vf_t, vp_t, fs_t = _prepare_trainable_backbone_features(
                model, raw_backbones[t]
            )
            out_t, sam_t, _, _ = model._track_step(
                frame_idx=t,
                is_init_cond_frame=False,
                current_vision_feats=vf_t,
                current_vision_pos_embeds=vp_t,
                feat_sizes=fs_t,
                point_inputs=None,
                mask_inputs=None,
                output_dict=output_dict,
                num_frames=K,
                track_in_reverse=False,
                prev_sam_mask_logits=None,
            )
            low_res_masks = sam_t[3]
            high_res_masks = sam_t[4]
            obj_ptr = sam_t[5]
            object_score_logits = sam_t[6]

            fg_t = frames_gt[t]
            gt_t = fg_t.instances.get(pid)
            if gt_t is None:
                gt_t = np.zeros_like(fg_t.ignore_mask, dtype=bool)

            step_loss, info_m = compute_step_loss(
                low_res_masks,
                object_score_logits,
                gt_t,
                fg_t.ignore_mask,
                obj_score_weight=obj_score_weight,
            )
            inst_losses.append(step_loss)
            total_loss_val += info_m["loss_total"]
            total_obj_val += info_m["loss_obj"]
            total_bce_val += info_m["loss_bce"]
            total_dice_val += info_m["loss_dice"]
            steps_count += 1
            if info_m["is_visible"]:
                visible_steps += 1
            else:
                occluded_steps += 1

            if t < K - 1:
                out_t["pred_masks"] = low_res_masks
                out_t["pred_masks_high_res"] = high_res_masks
                out_t["obj_ptr"] = obj_ptr
                out_t["object_score_logits"] = object_score_logits
                model._encode_memory_in_output(
                    current_vision_feats=vf_t,
                    feat_sizes=fs_t,
                    point_inputs=None,
                    run_mem_encoder=True,
                    high_res_masks=high_res_masks,
                    object_score_logits=object_score_logits,
                    current_out=out_t,
                )
                output_dict["non_cond_frame_outputs"][t] = out_t

        if inst_losses:
            inst_loss = sum(inst_losses) / (len(inst_losses) * max(1, num_inst))
            last_loss_tensor = inst_loss
            if training:
                inst_loss.backward()

    denom = max(1, steps_count)
    vis_denom = max(1, visible_steps)
    metrics = {
        "loss": float(total_loss_val / denom),
        "obj_loss": float(total_obj_val / denom),
        "bce_loss": float(total_bce_val / vis_denom) if visible_steps else 0.0,
        "dice_loss": float(total_dice_val / vis_denom) if visible_steps else 0.0,
        "visible_steps": float(visible_steps),
        "occluded_steps": float(occluded_steps),
    }
    return last_loss_tensor, metrics


def save_safe_checkpoint(
    model: torch.nn.Module,
    checkpoint_out: Path,
    meta: dict[str, Any],
) -> None:
    """Save checkpoint with plain Python primitives in `meta` for `weights_only=True`."""
    checkpoint_out = Path(checkpoint_out)
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = json.loads(json.dumps(meta))
    torch.save(
        {
            "model": model.state_dict(),
            "meta": clean_meta,
        },
        checkpoint_out,
    )


def collect_hardware_info(device: str) -> dict[str, Any]:
    """Collect actual host CPU/RAM/PyTorch environment metadata."""
    total_ram_gb: float | None = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        total_ram_gb = None

    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_threads": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": device,
    }


def run_finetuning(
    *,
    config_path: Path,
    mots_root: Path,
    checkpoint_out: Path,
    output_dir: Path,
    epochs: int = 2,
    window_len: int = 5,
    max_instances: int = 3,
    train_windows_0005: int = 10,
    train_windows_0002: int = 4,
    val_windows_0009: int = 6,
    lr: float = 2e-5,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    device_req: str | None = None,
) -> dict[str, Any]:
    """Fine-tune SAM 2.1 Tiny on MOTSChallenge 0005/0002 and select best checkpoint on 0009."""
    from sam2.build_sam import build_sam2_video_predictor

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_out = Path(checkpoint_out)

    cfg = load_config(config_path)
    device = resolve_device(device_req, cfg)
    sam_config = str(cfg["sam_config"])
    base_checkpoint = str(cfg["sam_checkpoint"])

    torch.manual_seed(0)
    np.random.seed(0)

    print("[finetune] Sampling MOTSChallenge training & validation windows...", flush=True)
    train_seqs = ("0005", "0002")
    val_seq = "0009"
    for seq in (*train_seqs, val_seq):
        if seq in TEST_SEQS:
            raise ValueError(f"Refusing to fine-tune/select on held-out test sequence {seq!r}")
    wins_0005 = _scan_sequence_windows(
        mots_root,
        "0005",
        window_len=window_len,
        max_windows=train_windows_0005,
        max_instances=max_instances,
        stride=15,
    )
    wins_0002 = _scan_sequence_windows(
        mots_root,
        "0002",
        window_len=window_len,
        max_windows=train_windows_0002,
        max_instances=max_instances,
        stride=25,
    )
    val_wins = _scan_sequence_windows(
        mots_root,
        "0009",
        window_len=window_len,
        max_windows=val_windows_0009,
        max_instances=max_instances,
        stride=25,
    )
    train_wins = wins_0005 + wins_0002
    if not train_wins or not val_wins:
        raise RuntimeError("Failed to construct training or validation windows")

    datasets = {
        "0005": MOTSSequenceDataset(mots_root, seq="0005", source="png"),
        "0002": MOTSSequenceDataset(mots_root, seq="0002", source="png"),
        "0009": MOTSSequenceDataset(mots_root, seq="0009", source="png"),
    }

    print(f"[finetune] Loading SAM 2.1 Tiny in train mode from {base_checkpoint}...", flush=True)
    model = build_sam2_video_predictor(
        sam_config,
        base_checkpoint,
        device=device,
        mode="train",
        apply_postprocessing=False,
    )
    trainable_params = configure_trainable_modules(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def eval_validation() -> dict[str, float]:
        model.eval()
        losses: list[float] = []
        obj_losses: list[float] = []
        bce_losses: list[float] = []
        dice_losses: list[float] = []
        with torch.no_grad():
            for w in val_wins:
                _, m = run_window_step(
                    model, w, datasets[w.seq], device=device, training=False
                )
                losses.append(m["loss"])
                obj_losses.append(m["obj_loss"])
                bce_losses.append(m["bce_loss"])
                dice_losses.append(m["dice_loss"])
        return {
            "val_loss": float(np.mean(losses)),
            "val_obj_loss": float(np.mean(obj_losses)),
            "val_bce_loss": float(np.mean(bce_losses)),
            "val_dice_loss": float(np.mean(dice_losses)),
        }

    t_start = perf_counter()
    epoch0_val = eval_validation()
    print(
        f"[finetune] Epoch 0 (pretrained) val_loss={epoch0_val['val_loss']:.4f} "
        f"(obj={epoch0_val['val_obj_loss']:.4f}, bce={epoch0_val['val_bce_loss']:.4f}, dice={epoch0_val['val_dice_loss']:.4f})",
        flush=True,
    )

    history: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": None, **epoch0_val, "elapsed_s": 0.0}
    ]
    best_val_loss = float(epoch0_val["val_loss"])
    best_epoch = 0
    improved_over_pretrained = False
    rng = np.random.default_rng(0)

    for epoch in range(1, epochs + 1):
        ep_start = perf_counter()
        configure_trainable_modules(model)
        order = rng.permutation(len(train_wins))
        tr_losses: list[float] = []
        tr_obj: list[float] = []
        tr_bce: list[float] = []
        tr_dice: list[float] = []

        for step_num, idx in enumerate(order, start=1):
            win = train_wins[int(idx)]
            optimizer.zero_grad(set_to_none=True)
            _, m = run_window_step(
                model, win, datasets[win.seq], device=device, training=True
            )
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
            optimizer.step()
            tr_losses.append(m["loss"])
            tr_obj.append(m["obj_loss"])
            tr_bce.append(m["bce_loss"])
            tr_dice.append(m["dice_loss"])
            if step_num % 5 == 0 or step_num == len(order):
                print(
                    f"[finetune] Epoch {epoch} step {step_num}/{len(order)} "
                    f"({win.seq}@{win.start_frame}) loss={m['loss']:.4f}",
                    flush=True,
                )

        val_m = eval_validation()
        train_loss_mean = float(np.mean(tr_losses))
        ep_elapsed = perf_counter() - ep_start
        ep_record = {
            "epoch": int(epoch),
            "train_loss": train_loss_mean,
            "train_obj_loss": float(np.mean(tr_obj)),
            "train_bce_loss": float(np.mean(tr_bce)),
            "train_dice_loss": float(np.mean(tr_dice)),
            **val_m,
            "elapsed_s": float(ep_elapsed),
        }
        history.append(ep_record)
        print(
            f"[finetune] Epoch {epoch} done in {ep_elapsed:.1f}s | "
            f"train_loss={train_loss_mean:.4f} | val_loss={val_m['val_loss']:.4f}",
            flush=True,
        )

        if val_m["val_loss"] < best_val_loss:
            best_val_loss = val_m["val_loss"]
            best_epoch = epoch
            improved_over_pretrained = True
            save_safe_checkpoint(
                model,
                checkpoint_out,
                meta={
                    "base_checkpoint": base_checkpoint,
                    "sam_config": sam_config,
                    "epoch": int(epoch),
                    "train_loss": train_loss_mean,
                    "val_loss": val_m["val_loss"],
                    "improved_over_pretrained": True,
                    "train_seqs": ["0005", "0002"],
                    "val_seq": "0009",
                    "num_train_windows": len(train_wins),
                    "num_val_windows": len(val_wins),
                    "window_len": int(window_len),
                    "max_instances_per_window": int(max_instances),
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                },
            )
            print(
                f"[finetune] Saved best checkpoint (epoch {epoch}, val_loss={best_val_loss:.4f}) -> {checkpoint_out}",
                flush=True,
            )

    if not improved_over_pretrained:
        print(
            f"[finetune] No epoch beat pretrained val_loss={best_val_loss:.4f}; saving base weights to {checkpoint_out}",
            flush=True,
        )
        base_model = build_sam2_video_predictor(
            sam_config,
            base_checkpoint,
            device=device,
            mode="eval",
            apply_postprocessing=False,
        )
        save_safe_checkpoint(
            base_model,
            checkpoint_out,
            meta={
                "base_checkpoint": base_checkpoint,
                "sam_config": sam_config,
                "epoch": 0,
                "train_loss": None,
                "val_loss": best_val_loss,
                "improved_over_pretrained": False,
                "train_seqs": ["0005", "0002"],
                "val_seq": "0009",
                "num_train_windows": len(train_wins),
                "num_val_windows": len(val_wins),
                "window_len": int(window_len),
                "max_instances_per_window": int(max_instances),
                "lr": float(lr),
                "weight_decay": float(weight_decay),
            },
        )
        del base_model

    # Verify saved checkpoint loads cleanly via build_sam2_video_predictor (weights_only=True)
    del model
    reloaded = build_sam2_video_predictor(
        sam_config,
        str(checkpoint_out),
        device=device,
        mode="eval",
        apply_postprocessing=False,
    )
    del reloaded

    total_time_s = perf_counter() - t_start
    summary = {
        "hardware": collect_hardware_info(device),
        "base_checkpoint": base_checkpoint,
        "checkpoint_out": str(checkpoint_out),
        "sam_config": sam_config,
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "improved_over_pretrained": bool(improved_over_pretrained),
        "total_time_s": float(total_time_s),
        "train_windows": [
            {
                "seq": w.seq,
                "start_frame": w.start_frame,
                "window_len": w.window_len,
                "instance_ids": list(w.instance_ids),
                "has_occlusion": w.has_occlusion,
            }
            for w in train_wins
        ],
        "val_windows": [
            {
                "seq": w.seq,
                "start_frame": w.start_frame,
                "window_len": w.window_len,
                "instance_ids": list(w.instance_ids),
                "has_occlusion": w.has_occlusion,
            }
            for w in val_wins
        ],
        "history": history,
    }
    (output_dir / "finetune_history.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def compare_models(
    *,
    default_config_path: Path,
    tuned_config_path: Path,
    pretrained_checkpoint: Path,
    finetuned_checkpoint: Path,
    mots_root: Path,
    output_dir: Path,
    eval_seqs: tuple[str, ...] = ("0009", "0011"),
    eval_start_frame: int = 0,
    eval_max_frames: int | None = 30,
    iou_threshold: float = 0.5,
    device_req: str | None = None,
) -> dict[str, Any]:
    """Run 3-way evaluation across pretrained, tuned, and fine-tuned+tuned on 0009 and 0011."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    default_cfg = load_config(default_config_path)
    tuned_cfg = (
        load_config(tuned_config_path)
        if Path(tuned_config_path).is_file()
        else default_cfg
    )
    device = resolve_device(device_req, default_cfg)

    variants: list[tuple[str, dict[str, Any], Path]] = [
        ("pretrained_default", default_cfg, Path(pretrained_checkpoint)),
        ("pretrained_tuned", tuned_cfg, Path(pretrained_checkpoint)),
        ("finetuned_tuned", tuned_cfg, Path(finetuned_checkpoint)),
    ]

    results_by_seq: dict[str, dict[str, Any]] = {}
    for seq in eval_seqs:
        seq_results: dict[str, Any] = {}
        seq_eval_cache: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
        for variant_name, cfg, ckpt in variants:
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint not found for {variant_name}: {ckpt}")
            cache_key = (json.dumps(cfg, sort_keys=True), str(ckpt.resolve()))
            if cache_key in seq_eval_cache:
                prior_variant_name, res = seq_eval_cache[cache_key]
                print(
                    f"[compare]   {seq} {variant_name}: identical to {prior_variant_name} (reusing result)",
                    flush=True,
                )
                seq_results[variant_name] = {
                    "checkpoint": str(ckpt),
                    "output_dir": res["output_dir"],
                    "wall_time_s": res["wall_time_s"],
                    "report": res["report"],
                    "identical_to": prior_variant_name,
                }
                continue
            run_out = output_dir / f"{seq}_{variant_name}"
            print(
                f"[compare] Running {variant_name} on {seq} [{eval_start_frame}:{eval_max_frames}]...",
                flush=True,
            )
            res = run_full_validation_eval(
                cfg,
                mots_root,
                seq=seq,
                start_frame=eval_start_frame,
                max_frames=eval_max_frames,
                output_dir=run_out,
                device=device,
                sam_checkpoint=ckpt,
                iou_threshold=iou_threshold,
            )
            seq_eval_cache[cache_key] = (variant_name, res)
            rep = res["report"]
            print(
                f"[compare]   {seq} {variant_name}: HOTA={rep['hota']:.4f} "
                f"IDF1={rep['idf1']:.4f} MaskIoU={rep['mean_mask_iou'] or 0.0:.4f} "
                f"Prec={rep['detection_precision']:.4f} Rec={rep['detection_recall']:.4f} "
                f"IDSW={rep['idsw']} FPS={rep['processing_fps'] or 0.0:.3f} "
                f"({res['wall_time_s']:.1f}s)",
                flush=True,
            )
            seq_results[variant_name] = {
                "checkpoint": str(ckpt),
                "output_dir": res["output_dir"],
                "wall_time_s": res["wall_time_s"],
                "report": rep,
            }
        results_by_seq[seq] = seq_results

    summary = {
        "hardware": collect_hardware_info(device),
        "default_config_path": str(default_config_path),
        "tuned_config_path": str(tuned_config_path),
        "pretrained_checkpoint": str(pretrained_checkpoint),
        "finetuned_checkpoint": str(finetuned_checkpoint),
        "eval_start_frame": int(eval_start_frame),
        "eval_max_frames": eval_max_frames,
        "iou_threshold": float(iou_threshold),
        "results": results_by_seq,
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--tuned-config",
        type=Path,
        default=Path("results/tuning/best_config.yaml"),
    )
    parser.add_argument("--mots-root", type=Path, default=Path("data/raw/MOTSChallenge"))
    parser.add_argument("--output", type=Path, default=Path("results/finetune"))
    parser.add_argument(
        "--checkpoint-out",
        type=Path,
        default=Path("models/sam2.1_hiera_tiny_mots_finetuned.pt"),
    )
    parser.add_argument(
        "--comparison-out",
        type=Path,
        default=Path("results/comparison"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--window-len", type=int, default=5)
    parser.add_argument("--max-instances", type=int, default=3)
    parser.add_argument("--train-windows-0005", type=int, default=10)
    parser.add_argument("--train-windows-0002", type=int, default=4)
    parser.add_argument("--val-windows-0009", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-start-frame", type=int, default=0)
    parser.add_argument("--eval-max-frames", type=int, default=30)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip fine-tuning and run only the 3-way 0009/0011 comparison.",
    )
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Run fine-tuning only without the 3-way comparison.",
    )
    args = parser.parse_args(argv)

    if not args.compare_only:
        run_finetuning(
            config_path=args.config,
            mots_root=args.mots_root,
            checkpoint_out=args.checkpoint_out,
            output_dir=args.output,
            epochs=args.epochs,
            window_len=args.window_len,
            max_instances=args.max_instances,
            train_windows_0005=args.train_windows_0005,
            train_windows_0002=args.train_windows_0002,
            val_windows_0009=args.val_windows_0009,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device_req=args.device,
        )

    if not args.skip_comparison:
        base_cfg = load_config(args.config)
        eval_max = None if args.eval_max_frames <= 0 else args.eval_max_frames
        compare_models(
            default_config_path=args.config,
            tuned_config_path=args.tuned_config,
            pretrained_checkpoint=Path(base_cfg["sam_checkpoint"]),
            finetuned_checkpoint=args.checkpoint_out,
            mots_root=args.mots_root,
            output_dir=args.comparison_out,
            eval_seqs=("0009", "0011"),
            eval_start_frame=args.eval_start_frame,
            eval_max_frames=eval_max,
            iou_threshold=args.iou_threshold,
            device_req=args.device,
        )


if __name__ == "__main__":
    main()
