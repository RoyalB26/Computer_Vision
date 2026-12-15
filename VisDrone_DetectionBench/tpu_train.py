"""PyTorch/XLA (TPU) Training Engine for VisDrone_DetectionBench (Baseline & Proposed).

Features:
  - 100% static tensor shapes (fixed `max_gt=300`, `drop_last=True`, masked static losses).
  - CPU-side DataLoader collate for GT padding & xyxy conversion (zero CPU-TPU sync).
  - Native PyTorch/XLA multi-core (`xmp.spawn`), `MpDeviceLoader`, `xm.optimizer_step`, `bfloat16`.
  - Saves BaseModel-compatible `.pth` checkpoints directly usable by `VisDrone_DetectionBench/infer.py`.
  - Clean fallback to CUDA/CPU when `torch_xla` is unavailable (for local dry-run verification).

Usage:
    python VisDrone_DetectionBench/tpu_train.py --config VisDrone_DetectionBench/configs/proposed_tpu.yaml
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

# Ensure workspace root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from BaseModel.dataset import build_dataset
from BaseModel.model import build_model
from BaseModel.utils import Config, set_random_seed
import VisDrone_DetectionBench  # noqa: F401 - register models & datasets
from VisDrone_DetectionBench.architectures import _run_ultralytics_backbone_neck
from VisDrone_DetectionBench.tpu_loss import (
    TPUBenchDetectionLoss,
    TPUPatchGuidanceLoss,
    TPUSlotGuidanceLoss,
)


def _sync_tpu_step(backend: str, xm: Any = None) -> None:
    """Flush/synchronize TPU device queue so micro-batches never pile up in HBM."""
    if backend == "torch_xla" and xm is not None:
        xm.mark_step()
    elif backend == "torch_tpu":
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()


def _detect_tpu_backend() -> str:
    """Detect available TPU backend: 'torch_xla', 'torch_tpu', or 'fallback'."""
    try:
        import torch_xla  # noqa: F401
        return "torch_xla"
    except ImportError:
        pass
    try:
        import torch_tpu  # noqa: F401
        if hasattr(torch, "tpu"):
            _ = torch.zeros(1, device="tpu")
            return "torch_tpu"
    except Exception:
        pass
    return "fallback"


class TPUVisDroneCollate:
    """CPU-side static-shape collate_fn for TPU/XLA.

    Converts normalized [cx, cy, w, h] GT boxes to fixed-size padded (B, max_gt, 4) pixel xyxy
    on `lr_size` so TPU graphs never recompile.
    """

    def __init__(self, lr_size: Tuple[int, int] = (960, 960), max_gt: int = 300):
        self.lr_h, self.lr_w = int(lr_size[0]), int(lr_size[1])
        self.max_gt = int(max_gt)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        bs = len(batch)
        images = torch.stack([item["image"] for item in batch], dim=0)

        gt_bboxes = torch.zeros((bs, self.max_gt, 4), dtype=torch.float32)
        gt_labels = torch.zeros((bs, self.max_gt, 1), dtype=torch.int64)
        mask_gt = torch.zeros((bs, self.max_gt, 1), dtype=torch.float32)

        for i, item in enumerate(batch):
            tgt = item["target"]
            boxes = tgt.get("boxes")
            labels = tgt.get("labels")
            if boxes is None or labels is None or len(boxes) == 0:
                continue
            n = min(len(boxes), self.max_gt)
            b = boxes[:n].float()
            cx = b[:, 0] * float(self.lr_w)
            cy = b[:, 1] * float(self.lr_h)
            bw = b[:, 2] * float(self.lr_w)
            bh = b[:, 3] * float(self.lr_h)
            xyxy = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0.0, float(self.lr_w))
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0.0, float(self.lr_h))

            gt_bboxes[i, :n] = xyxy
            gt_labels[i, :n, 0] = labels[:n].long()
            mask_gt[i, :n, 0] = 1.0

        return {
            "image": images,
            "gt_bboxes": gt_bboxes,
            "gt_labels": gt_labels,
            "mask_gt": mask_gt,
        }


def _forward_model_tpu(
    model: nn.Module,
    images: torch.Tensor,
    gt_bboxes: torch.Tensor,
    gt_labels: torch.Tensor,
    mask_gt: torch.Tensor,
    det_loss_fn: TPUBenchDetectionLoss,
    slot_loss_fn: Optional[TPUSlotGuidanceLoss],
    patch_loss_fn: Optional[TPUPatchGuidanceLoss],
    anchor_points: torch.Tensor,
    stride_tensor: torch.Tensor,
    lr_size: Tuple[int, int],
) -> Dict[str, torch.Tensor]:
    """Static-shape forward pass + loss for BenchBaselineYOLO11n, VisDroneBenchYOLO11n, or BenchSlotDeformHRYOLO11n."""
    x = model._prepare_inputs(images, is_train=True)
    head = model.yolo_model.model[-1]
    bs = x.shape[0]

    if hasattr(model, "forward_features_and_head"):
        # BenchSlotDeformHRYOLO11n (Proposed)
        _, boxes_raw, scores_raw, slot_info, _ = model.forward_features_and_head(x)
        out = det_loss_fn(boxes_raw, scores_raw, anchor_points, stride_tensor, gt_bboxes, gt_labels, mask_gt)

        if slot_loss_fn is not None and getattr(model, "slot_loss_weight", 0.0) > 0:
            sl = slot_loss_fn(slot_info, gt_bboxes, gt_labels, mask_gt, lr_size)
            out["loss"] = out["loss"] + model.slot_loss_weight * sl["loss_slot"]
            out["loss_slot"] = sl["loss_slot"].detach()

        if patch_loss_fn is not None and "patch_info" in slot_info:
            pw = getattr(model, "patch_loss_weight", 0.0)
            pcw = getattr(model, "patch_cls_loss_weight", 0.0)
            if pw > 0 or pcw > 0:
                pl = patch_loss_fn(model.patch_sampler, slot_info["patch_info"], gt_bboxes, gt_labels, mask_gt, lr_size)
                if pw > 0:
                    out["loss"] = out["loss"] + pw * pl["loss_patch"]
                    out["loss_patch"] = pl["loss_patch"].detach()
                if pcw > 0 and "loss_patch_cls" in pl:
                    out["loss"] = out["loss"] + pcw * pl["loss_patch_cls"]
                    out["loss_patch_cls"] = pl["loss_patch_cls"].detach()
        return out

    # BenchBaselineYOLO11n or VisDroneBenchYOLO11n
    if hasattr(model, "_maybe_resize"):
        x = model._maybe_resize(x)
    _, p3, p4, p5 = _run_ultralytics_backbone_neck(model.yolo_model, x)
    feats = [p3, p4, p5]
    boxes_raw = torch.cat([head.cv2[i](feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)], dim=-1)
    scores_raw = torch.cat([head.cv3[i](feats[i]).view(bs, model.num_classes, -1) for i in range(head.nl)], dim=-1)
    return det_loss_fn(boxes_raw, scores_raw, anchor_points, stride_tensor, gt_bboxes, gt_labels, mask_gt)


def _compute_static_anchors(lr_size: Tuple[int, int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute static (N, 2) anchor points and (N, 1) stride tensor for P3/P4/P5."""
    strides = (8.0, 16.0, 32.0)
    lr_h, lr_w = int(lr_size[0]), int(lr_size[1])
    ap_list: List[torch.Tensor] = []
    st_list: List[torch.Tensor] = []
    for s in strides:
        gh, gw = int(lr_h // s), int(lr_w // s)
        sy = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * s
        sx = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * s
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        ap_list.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        st_list.append(torch.full((gh * gw, 1), s, device=device, dtype=torch.float32))
    return torch.cat(ap_list, dim=0), torch.cat(st_list, dim=0)


def _train_worker(index: int, cfg_dict: Dict[str, Any], args_ns: argparse.Namespace, backend: str) -> None:
    """Single-process or XLA multi-core training worker."""
    # Silence benign torch_tpu 2.14 C++ shim warning on non-leaf intermediate tensors
    warnings.filterwarnings(
        "ignore",
        message=r".*The \.grad attribute of a Tensor that is not a leaf Tensor is being accessed.*",
    )
    cfg = Config(cfg_dict)
    is_xla = backend == "torch_xla"

    if is_xla:
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl

        device = xm.xla_device()
        rank = xm.get_ordinal()
        world_size = xm.xrt_world_size()
        is_main = xm.is_master_ordinal()
    else:
        xm = None
        pl = None
        if backend == "torch_tpu":
            device = torch.device("tpu")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        rank = 0
        world_size = 1
        is_main = True

    seed = int(getattr(cfg, "seed", 0)) + rank
    set_random_seed(seed=seed, deterministic=False)

    work_dir = args_ns.work_dir or getattr(cfg, "work_dir", "./work_dirs/visdrone_bench_tpu")
    if is_main:
        os.makedirs(work_dir, exist_ok=True)
        cfg.dump(os.path.join(work_dir, "config_archived.yaml"))
        print(f"[TPUTrain] backend={backend} | world_size={world_size} | device={device} | work_dir={work_dir}")

    # Determine LR feature size (backbone_size if > 0 else train img_size)
    img_sz_cfg = cfg.data.train.dataset.get("img_size", [1280, 1280])
    hr_size = (img_sz_cfg, img_sz_cfg) if isinstance(img_sz_cfg, int) else (int(img_sz_cfg[0]), int(img_sz_cfg[1]))
    backbone_sz = int(cfg.model.get("backbone_size", 0))
    lr_size = (backbone_sz, backbone_sz) if backbone_sz > 0 else hr_size

    # Build Model
    model = build_model(cfg.model).to(device)
    model.train()

    if is_main:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[TPUTrain] Model={cfg.model.type} | Params={n_params / 1e6:.2f}M | HR={hr_size} | LR={lr_size}")

    # Build Static-Shape Losses
    num_classes = int(cfg.model.get("num_classes", 10))
    reg_max = int(model.yolo_model.model[-1].reg_max)
    det_loss_fn = TPUBenchDetectionLoss(
        num_classes=num_classes,
        reg_max=reg_max,
        box_weight=float(cfg.model.get("box_weight", 7.5)),
        cls_weight=float(cfg.model.get("cls_weight", 0.5)),
        dfl_weight=float(cfg.model.get("dfl_weight", 1.5)),
    ).to(device)
    slot_loss_fn = TPUSlotGuidanceLoss(num_classes=num_classes).to(device) if hasattr(model, "slot_guidance") else None
    patch_loss_fn = TPUPatchGuidanceLoss(num_classes=num_classes).to(device) if hasattr(model, "patch_sampler") else None
    anchor_points, stride_tensor = _compute_static_anchors(lr_size, device)

    # Build Dataset & Static-Shape DataLoader
    train_ds = build_dataset(cfg.data.train.dataset)
    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        if world_size > 1
        else None
    )
    batch_size = int(cfg.data.train.get("batch_size", 8))
    num_workers = int(cfg.data.train.get("num_workers", 4))
    max_gt = int(getattr(cfg, "tpu_max_gt", 300))
    collate_fn = TPUVisDroneCollate(lr_size=lr_size, max_gt=max_gt)

    loader_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": (sampler is None),
        "sampler": sampler,
        "num_workers": num_workers,
        "drop_last": True,
        "collate_fn": collate_fn,
        "pin_memory": (not is_xla) and torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(cfg.data.train.get("prefetch_factor", 2))
    train_loader = DataLoader(train_ds, **loader_kwargs)

    # Optimizer & Cosine LR with Warmup
    opt_cfg = cfg.optimizer
    base_lr = float(opt_cfg.get("lr", 0.01))
    opt_type = str(opt_cfg.get("type", "SGD")).lower()
    if opt_type == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=float(opt_cfg.get("weight_decay", 0.0005)),
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=base_lr,
            momentum=float(opt_cfg.get("momentum", 0.937)),
            weight_decay=float(opt_cfg.get("weight_decay", 0.0005)),
            nesterov=bool(opt_cfg.get("nesterov", True)),
        )

    max_epochs = int(args_ns.epochs or cfg.train_cfg.get("max_epochs", 100))
    warmup_epochs = int(getattr(cfg.train_cfg, "warmup_epochs", 3))
    eta_min = float(cfg.lr_scheduler.get("eta_min", 0.0001)) if "lr_scheduler" in cfg else 0.0001
    grad_clip = float(cfg.train_cfg.get("grad_clip", 10.0))
    use_bf16 = bool(cfg.train_cfg.get("use_amp", True))
    accumulate = max(1, int(cfg.train_cfg.get("accumulate", 1)))
    save_interval = int(getattr(cfg.train_cfg, "save_interval", 5))
    log_interval = int(cfg.train_cfg.get("log_interval", 20))
    max_steps = args_ns.max_steps

    best_loss = float("inf")
    start_epoch = 0

    if is_xla:
        autocast_device = "xla"
        autocast_dtype = torch.bfloat16
        autocast_enabled = use_bf16
    elif device.type == "tpu":
        autocast_device = "tpu"
        autocast_dtype = torch.bfloat16
        autocast_enabled = use_bf16
        if autocast_enabled:
            try:
                with torch.amp.autocast(device_type="tpu", dtype=torch.bfloat16):
                    pass
            except Exception:
                autocast_enabled = False
    elif device.type == "cuda":
        autocast_device = "cuda"
        autocast_dtype = torch.bfloat16
        autocast_enabled = use_bf16
    else:
        autocast_device = "cpu"
        autocast_dtype = torch.bfloat16
        autocast_enabled = False

    if getattr(args_ns, "resume", None) and os.path.isfile(args_ns.resume):
        ckpt_in = torch.load(args_ns.resume, map_location="cpu")
        sd = ckpt_in.get("state_dict", ckpt_in)
        model.load_state_dict(sd, strict=False)
        if isinstance(ckpt_in, dict) and "optimizer" in ckpt_in:
            try:
                optimizer.load_state_dict(ckpt_in["optimizer"])
            except Exception as exc:
                if is_main:
                    print(f"[TPUTrain] Warning: could not restore optimizer state ({exc})")
        if isinstance(ckpt_in, dict) and "epoch" in ckpt_in:
            start_epoch = int(ckpt_in["epoch"])
        if is_main:
            print(f"[TPUTrain] Resumed from {args_ns.resume} (start_epoch={start_epoch})")

    for epoch in range(start_epoch, max_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        # Warmup + Cosine LR schedule
        if epoch < warmup_epochs:
            lr = base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
        else:
            progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
            lr = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        loader = pl.MpDeviceLoader(train_loader, device) if is_xla else train_loader
        t0 = time.time()
        loss_sum = 0.0
        steps_done = 0

        optimizer.zero_grad(set_to_none=True)
        total_steps = len(train_loader)
        pbar = (
            tqdm(
                loader,
                total=min(total_steps, max_steps) if max_steps is not None else total_steps,
                desc=f"Epoch [{epoch + 1}/{max_epochs}] [TPU]",
                dynamic_ncols=True,
                leave=True,
            )
            if (is_main and tqdm is not None)
            else loader
        )
        for step, batch in enumerate(pbar):
            images = batch["image"] if is_xla else batch["image"].to(device, non_blocking=True)
            gt_bboxes = batch["gt_bboxes"] if is_xla else batch["gt_bboxes"].to(device, non_blocking=True)
            gt_labels = batch["gt_labels"] if is_xla else batch["gt_labels"].to(device, non_blocking=True)
            mask_gt = batch["mask_gt"] if is_xla else batch["mask_gt"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=autocast_device, dtype=autocast_dtype, enabled=autocast_enabled):
                loss_dict = _forward_model_tpu(
                    model=model,
                    images=images,
                    gt_bboxes=gt_bboxes,
                    gt_labels=gt_labels,
                    mask_gt=mask_gt,
                    det_loss_fn=det_loss_fn,
                    slot_loss_fn=slot_loss_fn,
                    patch_loss_fn=patch_loss_fn,
                    anchor_points=anchor_points,
                    stride_tensor=stride_tensor,
                    lr_size=lr_size,
                )
                loss = loss_dict["loss"]

            loss.backward()
            steps_done += 1
            is_last_step = (step + 1 == total_steps) or (max_steps is not None and steps_done >= max_steps)
            if (step + 1) % accumulate == 0 or is_last_step:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if is_xla:
                    xm.optimizer_step(optimizer)
                else:
                    optimizer.step()
                    _sync_tpu_step(backend, xm)
                optimizer.zero_grad(set_to_none=True)
            else:
                # Flush micro-batch graph so activations are freed from TPU HBM before next micro-batch
                _sync_tpu_step(backend, xm)

            if (step + 1) % log_interval == 0 or is_last_step:
                val_l = float(loss.detach().float().cpu().item())
                loss_sum += val_l
                if is_main:
                    dt = time.time() - t0
                    parts = " | ".join(
                        f"{k}={float(v.detach().float().cpu().item()):.3f}" for k, v in loss_dict.items() if k != "loss"
                    )
                    print(
                        f"Epoch [{epoch + 1}/{max_epochs}] Step [{step + 1}/{len(train_loader)}] "
                        f"lr={lr:.5f} loss={val_l:.3f} ({parts}) [{dt:.1f}s]",
                        flush=True,
                    )

            if max_steps is not None and steps_done >= max_steps:
                break

        epoch_loss = loss_sum / max(1, (steps_done // max(1, log_interval)) or 1)
        if is_main:
            print(f"[TPUTrain] Epoch {epoch + 1}/{max_epochs} finished in {time.time() - t0:.1f}s")

        # Save BaseModel-compatible checkpoints (key 'state_dict' expected by BaseModel.utils.load_checkpoint)
        ckpt = {
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        last_path = os.path.join(work_dir, "last.pth")
        if is_xla:
            xm.save(ckpt, last_path)
        elif is_main:
            torch.save(ckpt, last_path)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(work_dir, "best.pth")
            if is_xla:
                xm.save(ckpt, best_path)
            elif is_main:
                torch.save(ckpt, best_path)

        if (epoch + 1) % save_interval == 0 or (epoch + 1) == max_epochs:
            ep_path = os.path.join(work_dir, f"epoch_{epoch + 1}.pth")
            if is_xla:
                xm.save(ckpt, ep_path)
            elif is_main:
                torch.save(ckpt, ep_path)

        if max_steps is not None:
            break


def parse_args():
    parser = argparse.ArgumentParser(description="TPU/XLA Training Script for VisDrone_DetectionBench")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config (e.g. configs/proposed_tpu.yaml)")
    parser.add_argument("--work-dir", type=str, default=None, help="Override work_dir")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--epochs", type=int, default=None, help="Override max_epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="Limit steps per epoch (for dry-run smoke testing)")
    parser.add_argument("--nprocs", type=int, default=None, help="TPU cores for xmp.spawn (default: auto)")
    parser.add_argument("--cfg-options", nargs="+", default=None, help="Override config options key=value")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_options(args.cfg_options)

    backend = _detect_tpu_backend()
    if backend == "torch_xla":
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(_train_worker, args=(cfg.to_dict(), args, backend), nprocs=args.nprocs)
    else:
        _train_worker(0, cfg.to_dict(), args, backend)


if __name__ == "__main__":
    main()
