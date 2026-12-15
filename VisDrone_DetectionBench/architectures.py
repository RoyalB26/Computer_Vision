"""High-Res Aerial Detection Architectures for VisDrone_DetectionBench
(Ultralytics DetectionModel + v8DetectionLoss + fast GPU NMS).

Registered models (all inherit VisDroneBenchYOLO11n -> BaseModel):
  1. BenchBaselineYOLO11n      — Clean YOLOv11n with optional on-GPU resize (`backbone_size`).
  2. BenchSlotYOLO11n / BenchSlotDeformHRYOLO11n — Proposed Post-Neck Slot Attention + FiLM + ASA Gate.
  3. BenchSlotDeformHRPaperYOLO11n (alias: SlotDeformHRYOLO11n) — Condensed Paper Slot-Guided Deformable HR Micro-Patch Sampling (VisDrone_slot_deform_hr/model.py).
  3. BenchQueryDetYOLO11n      — Cascade Sparse Query-Guided P2 (QueryDet / CEASC paradigm).
  4. BenchClusterCropYOLO11n   — Density-Guided 2-Stage Cluster Cropping (DMNet / ClusDet).
  5. BenchGFNetYOLO11n         — Glance and Focus Network (GFNet, NeurIPS 2020) with recurrent
                                 sequential focus policy for reducing spatial redundancy.

Every model supports `pretrained="yolo11n.pt"` or `pretrained="hf:dronefreak/visdrone-yolo11n"`,
uses Ultralytics v8DetectionLoss, and outputs normalized [cx, cy, w, h] detections in predict().
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops

from BaseModel.core import MODELS
from .model import VisDroneBenchYOLO11n
from .slot_guidance import (
    CondensedSlotGuidanceLoss,
    CondensedSlotGuidanceModule,
    PostNeckSlotFiLMRefiner,
    SlotAuxiliaryLoss,
    SlotGuidanceLoss,
    SlotGuidanceModule,
)
from .deformable_sampler import DeformableHRPatchSampler


# ==============================================================================
# Shared Helpers for Ultralytics DetectionModel feature extraction & GT formatting
# ==============================================================================

def _run_ultralytics_backbone_neck(
    yolo_model: nn.Module,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Ultralytics YOLO11n layers 0..22 and return (P2, P3_neck, P4_neck, P5_neck).

    Layer indices for yolo11n.yaml:
      - Layer 2  : stride-4  P2 (64 ch)
      - Layer 16 : stride-8  Neck P3 (64 ch)
      - Layer 19 : stride-16 Neck P4 (128 ch)
      - Layer 22 : stride-32 Neck P5 (256 ch)
      - Layer 23 : Detect head (`from=[16, 19, 22]`)
    """
    y: List[Optional[torch.Tensor]] = []
    layers = yolo_model.model
    save = getattr(yolo_model, "save", [])
    head_idx = len(layers) - 1  # Detect head is last layer (23)

    for idx in range(head_idx):
        m = layers[idx]
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if (m.i in save or idx in (2, 16, 19, 22)) else None)

    p2 = y[2]
    head_from = layers[head_idx].f  # [16, 19, 22]
    p3, p4, p5 = y[head_from[0]], y[head_from[1]], y[head_from[2]]
    return p2, p3, p4, p5


def _prepare_gt_xyxy(
    targets: Optional[List[Dict[str, Any]]],
    img_size: Tuple[int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert BaseModel targets (normalized cxcywh) to padded pixel xyxy tensors.

    Returns:
        gt_bboxes: (B, M, 4) float32 pixel xyxy on `img_size`
        gt_labels: (B, M, 1) int64
        mask_gt  : (B, M, 1) float32 (1.0 for valid GT, 0.0 for padding)
    """
    if not targets:
        return (
            torch.zeros((0, 0, 4), device=device, dtype=torch.float32),
            torch.zeros((0, 0, 1), device=device, dtype=torch.long),
            torch.zeros((0, 0, 1), device=device, dtype=torch.float32),
        )

    bs = len(targets)
    img_h, img_w = float(img_size[0]), float(img_size[1])
    max_n = max((len(t.get("boxes", [])) for t in targets), default=0)

    gt_bboxes = torch.zeros((bs, max_n, 4), device=device, dtype=torch.float32)
    gt_labels = torch.zeros((bs, max_n, 1), device=device, dtype=torch.long)
    mask_gt = torch.zeros((bs, max_n, 1), device=device, dtype=torch.float32)

    if max_n == 0:
        return gt_bboxes, gt_labels, mask_gt

    for i, t in enumerate(targets):
        boxes = t.get("boxes")
        labels = t.get("labels")
        if boxes is None or labels is None or len(boxes) == 0:
            continue
        n = len(boxes)
        b = boxes.to(device=device, dtype=torch.float32).view(-1, 4)
        cx, cy, bw, bh = b[:, 0] * img_w, b[:, 1] * img_h, b[:, 2] * img_w, b[:, 3] * img_h
        xyxy = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0.0, img_w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0.0, img_h)

        gt_bboxes[i, :n] = xyxy
        gt_labels[i, :n, 0] = labels.to(device=device, dtype=torch.long).view(-1)
        mask_gt[i, :n, 0] = 1.0

    return gt_bboxes, gt_labels, mask_gt


def _build_p3_fg_mask(
    gt_bboxes: torch.Tensor,
    mask_gt: torch.Tensor,
    h3: int,
    w3: int,
    img_size: Tuple[int, int],
    max_area_px: Optional[float] = None,
) -> torch.Tensor:
    """Rasterize GT boxes (optionally filtered by area <= max_area_px) onto P3 mask [B, 1, H3, W3]."""
    device = gt_bboxes.device
    img_h, img_w = float(img_size[0]), float(img_size[1])
    valid = mask_gt.squeeze(-1).bool()
    if max_area_px is not None and gt_bboxes.shape[1] > 0:
        areas = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp(min=0.0) * (
            gt_bboxes[..., 3] - gt_bboxes[..., 1]
        ).clamp(min=0.0)
        valid = valid & (areas <= float(max_area_px))

    if gt_bboxes.shape[1] == 0 or not valid.any():
        return torch.zeros((gt_bboxes.shape[0], 1, h3, w3), device=device, dtype=torch.float32)

    ys = (torch.arange(h3, device=device, dtype=torch.float32) + 0.5) * (img_h / float(h3))
    xs = (torch.arange(w3, device=device, dtype=torch.float32) + 0.5) * (img_w / float(w3))
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx_f = gx.reshape(1, 1, -1)
    gy_f = gy.reshape(1, 1, -1)

    in_box = (
        valid.unsqueeze(-1)
        & (gx_f >= gt_bboxes[:, :, 0:1]) & (gx_f <= gt_bboxes[:, :, 2:3])
        & (gy_f >= gt_bboxes[:, :, 1:2]) & (gy_f <= gt_bboxes[:, :, 3:4])
    )
    return in_box.any(dim=1).float().view(-1, 1, h3, w3)


def _decode_and_nms(
    boxes_raw: torch.Tensor,
    scores_raw: torch.Tensor,
    anchor_points: torch.Tensor,
    stride_tensor: torch.Tensor,
    dfl_layer: nn.Module,
    lr_h: int,
    lr_w: int,
    conf_t: float,
    iou_t: float,
    max_d: int,
    multi_label: bool = False,
    max_nms: int = 5000,
) -> List[Dict[str, torch.Tensor]]:
    """Decode DFL box distributions + run fast GPU batched_nms -> normalized [cx, cy, w, h]."""
    bs = boxes_raw.shape[0]
    device = boxes_raw.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        boxes_f = torch.nan_to_num(boxes_raw.float(), nan=0.0, posinf=50.0, neginf=-50.0)
        scores_f = torch.nan_to_num(scores_raw.float(), nan=-10.0, posinf=30.0, neginf=-30.0)
        pred_dist = dfl_layer(boxes_f).transpose(1, 2)  # (B, N, 4)
        lt, rb = pred_dist.chunk(2, dim=-1)
        ap = (anchor_points.unsqueeze(0) if anchor_points.ndim == 2 else anchor_points).float()
        st = (stride_tensor.unsqueeze(0) if stride_tensor.ndim == 2 else stride_tensor).float()
        decoded_xyxy = torch.cat([ap - lt * st, ap + rb * st], dim=-1)  # (B, N, 4) in lr_w, lr_h pixels
        probs = scores_f.sigmoid()  # (B, C, N)

    outputs: List[Dict[str, torch.Tensor]] = []
    for b in range(bs):
        cls_scores = probs[b]  # (C, N)
        if multi_label:
            cls_idx, box_idx = (cls_scores > conf_t).nonzero(as_tuple=True)
            scores = cls_scores[cls_idx, box_idx]
        else:
            scores, cls_idx = cls_scores.max(dim=0)
            mask = scores > conf_t
            box_idx = mask.nonzero(as_tuple=False).squeeze(1)
            scores = scores[mask]
            cls_idx = cls_idx[mask]

        if len(scores) == 0:
            outputs.append(
                {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                    "scores": torch.zeros((0,), dtype=torch.float32, device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                }
            )
            continue

        if len(scores) > max_nms:
            topk = scores.topk(max_nms).indices
            scores = scores[topk]
            cls_idx = cls_idx[topk]
            box_idx = box_idx[topk]

        xyxy = decoded_xyxy[b, box_idx].clone()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0.0, float(lr_w))
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0.0, float(lr_h))

        keep = torchvision.ops.batched_nms(xyxy, scores, cls_idx, iou_t)[:max_d]
        kept = xyxy[keep]
        cx = ((kept[:, 0] + kept[:, 2]) * 0.5) / float(lr_w)
        cy = ((kept[:, 1] + kept[:, 3]) * 0.5) / float(lr_h)
        bw = (kept[:, 2] - kept[:, 0]) / float(lr_w)
        bh = (kept[:, 3] - kept[:, 1]) / float(lr_h)
        boxes_cxcywh = torch.stack([cx, cy, bw, bh], dim=-1).clamp(0.0, 1.0)

        outputs.append(
            {
                "boxes": boxes_cxcywh.float(),
                "scores": scores[keep].float(),
                "labels": cls_idx[keep].long(),
            }
        )

    return outputs


# ==============================================================================
# 1. BenchBaselineYOLO11n (Clean YOLOv11n with optional on-GPU resize)
# ==============================================================================
@MODELS.register_module(name="BenchBaselineYOLO11n", force=True)
class BenchBaselineYOLO11n(VisDroneBenchYOLO11n):
    """Clean YOLOv11n baseline supporting optional on-GPU resize to `backbone_size`."""

    def __init__(self, backbone_size: int = 0, **kwargs: Any):
        super().__init__(**kwargs)
        self.backbone_size = int(backbone_size)

    def _maybe_resize(self, inputs: torch.Tensor) -> torch.Tensor:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            return F.interpolate(
                inputs,
                size=(self.backbone_size, self.backbone_size),
                mode="bilinear",
                align_corners=False,
            )
        return inputs

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        x = self._maybe_resize(self._prepare_inputs(inputs, is_train=False))
        return super().forward_train(x, targets=targets, **kwargs)

    @torch.no_grad()
    def forward_val(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, Any]:
        return super().forward_val(self._maybe_resize(self._prepare_inputs(inputs, is_train=False)), targets=targets, **kwargs)

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor, **kwargs: Any) -> List[Dict[str, torch.Tensor]]:
        # Normalized [cx, cy, w, h] coordinates are invariant to uniform resize
        return super().predict(self._maybe_resize(self._prepare_inputs(inputs, is_train=False)), **kwargs)


# ==============================================================================
# 2. BenchSlotYOLO11n / BenchSlotDeformHRYOLO11n (Post-Neck Slot + FiLM + ASA)
# ==============================================================================
@MODELS.register_module(name="BenchSlotYOLO11n", force=True)
@MODELS.register_module(name="BenchSlotDeformHRYOLO11n", force=True)
class BenchSlotDeformHRYOLO11n(VisDroneBenchYOLO11n):
    """YOLOv11n + Post-Neck Decoupled Slot Attention & FiLM Refinement (VisDrone_yolov11/model.py).

    Architecture:
      1. Ultralytics YOLO11n Backbone + PANet Neck -> [P3 (64), P4 (128), P5 (256)].
      2. PostNeckSlotFiLMRefiner (ASA Presence Gate + Multi-Prototype Slot Attention):
         - Modulates ONLY the classification branch (`head.cv3`) via Zero-Init FiLM (or Residual),
           preserving box regression boundaries (`head.cv2`) and pretrained weights at Epoch 0.
      3. Decoupled Slot-Guided Assignment (`assigner_prior_weight`) + FP32 NaN-safe Detection & Slot Losses.
    """

    def __init__(
        self,
        num_classes: int = 10,
        backbone_size: int = 0,
        # Post-Neck Slot Attention + FiLM + ASA Presence Gate
        slot_dim: int = 64,
        num_prototypes: Union[int, List[int], Tuple[int, ...]] = (2, 2, 2, 1, 2, 3, 3, 3, 2, 2),
        use_cosine_attn: bool = True,
        fusion_mode: str = "film",
        use_bg_slot_write: bool = False,
        use_logit_prior: bool = False,
        assigner_prior_weight: float = 0.25,
        use_slot_checkpoint: bool = False,
        slot_loss_weight: float = 0.3,
        bg_attn_weight: float = 0.3,
        fg_attn_weight: float = 0.7,
        suppress_weight: float = 0.05,
        cls_attn_weight: float = 0.8,
        ortho_weight: float = 0.1,
        slot_dropout: float = 0.1,
        use_asa_gate: bool = True,
        asa_gate_floor: float = 0.05,
        asa_logit_weight: float = 0.25,
        asa_topk: int = 16,
        presence_hidden_dim: int = 32,
        presence_dropout: float = 0.3,
        presence_loss_weight: float = 0.25,
        presence_label_smoothing: float = 0.05,
        sparse_thresh: float = 0.05,
        use_overlap_soft_target: bool = True,
        use_ellipse_mask: bool = True,
        ellipse_min_side: float = 3.0,
        use_class_freq_weight: bool = True,
        class_freq_max_weight: float = 2.0,
        **kwargs: Any,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        self.backbone_size = int(backbone_size)
        self.assigner_prior_weight = float(assigner_prior_weight)
        self.slot_loss_weight = float(slot_loss_weight)

        self.slot_guidance = PostNeckSlotFiLMRefiner(
            in_channels=(64, 128, 256),
            num_classes=num_classes,
            slot_dim=slot_dim,
            num_prototypes=num_prototypes,
            fusion_mode=fusion_mode,
            use_bg_slot_write=use_bg_slot_write,
            use_logit_prior=use_logit_prior,
            use_checkpoint=use_slot_checkpoint,
            slot_dropout=slot_dropout,
            use_asa_gate=use_asa_gate,
            asa_gate_floor=asa_gate_floor,
            asa_logit_weight=asa_logit_weight,
            asa_topk=asa_topk,
            presence_hidden_dim=presence_hidden_dim,
            presence_dropout=presence_dropout,
            sparse_thresh=sparse_thresh,
            use_cosine_attn=use_cosine_attn,
        )
        self.slot_criterion = SlotAuxiliaryLoss(
            num_classes=num_classes,
            bg_attn_weight=bg_attn_weight,
            fg_attn_weight=fg_attn_weight,
            suppress_weight=suppress_weight,
            cls_attn_weight=cls_attn_weight,
            ortho_weight=ortho_weight,
            presence_loss_weight=presence_loss_weight,
            presence_label_smoothing=presence_label_smoothing,
            use_overlap_soft_target=use_overlap_soft_target,
            use_ellipse_mask=use_ellipse_mask,
            ellipse_min_side=ellipse_min_side,
            use_class_freq_weight=use_class_freq_weight,
            class_freq_max_weight=class_freq_max_weight,
        )

    def _prepare_lr_input(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            x_lr = F.interpolate(
                inputs,
                size=(self.backbone_size, self.backbone_size),
                mode="bilinear",
                align_corners=False,
            )
            return x_lr, (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def forward_features_and_head(
        self,
        inputs: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any], Tuple[int, int]]:
        x_in, img_size = self._prepare_lr_input(inputs)
        _, p3, p4, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_in)
        feats = [p3, p4, p5]
        head = self.yolo_model.model[-1]

        # Post-Neck Decoupled Slot Attention + ASA Presence Gate + FiLM modulation (cls branch only)
        cls_feats, slot_info = self.slot_guidance(feats)

        bs = p3.shape[0]
        # Box regression uses original neck features (sharp boundaries)
        boxes_raw = torch.cat(
            [head.cv2[i](feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)],
            dim=-1,
        )
        # Classification uses slot-modulated features
        scores_raw = torch.cat(
            [head.cv3[i](cls_feats[i]).view(bs, self.num_classes, -1) for i in range(head.nl)],
            dim=-1,
        )
        if slot_info.get("logit_prior") is not None:
            scores_raw = scores_raw + slot_info["logit_prior"].to(dtype=scores_raw.dtype)

        return feats, boxes_raw, scores_raw, slot_info, img_size

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        from ultralytics.utils.tal import make_anchors

        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)
        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)

        bs = inputs.shape[0]
        device = inputs.device
        feats, boxes_raw, scores_raw, slot_info, img_size = self.forward_features_and_head(inputs)
        head = self.yolo_model.model[-1]
        aux_scale = self.nbs if self.nbs > 0 else float(bs)

        # Compute detection & slot losses strictly in float32 to eliminate FP16 AMP NaN/Inf
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pred_distri = torch.nan_to_num(
                boxes_raw.permute(0, 2, 1).contiguous().float(), nan=0.0, posinf=50.0, neginf=-50.0
            ).clamp(-50.0, 50.0)
            pred_scores = torch.nan_to_num(
                scores_raw.permute(0, 2, 1).contiguous().float(), nan=0.0, posinf=30.0, neginf=-30.0
            ).clamp(-30.0, 30.0)

            if self.assigner_prior_weight > 0.0 and "dots" in slot_info:
                dots_cls = slot_info["dots"][:, : self.num_classes, :].detach().float().transpose(1, 2)
                assign_scores = (pred_scores + self.assigner_prior_weight * dots_cls).clamp(-30.0, 30.0)
            else:
                assign_scores = pred_scores

            a_raw, s_raw = make_anchors(feats, head.stride, 0.5)
            ap_grid = a_raw.to(device=device, dtype=torch.float32)       # (N, 2)
            st_px = s_raw.to(device=device, dtype=torch.float32)         # (N, 1)
            ap_px = ap_grid * st_px                                      # (N, 2)
            pred_bboxes_grid = self.criterion.bbox_decode(ap_grid, pred_distri)

            gt_bboxes, gt_labels, mask_gt = _prepare_gt_xyxy(targets, img_size, device)
            gt_bboxes_t = gt_bboxes.float()
            mask_gt_t = mask_gt.float()

            _, target_bboxes, target_scores, fg_mask, _ = self.criterion.assigner(
                assign_scores.detach().sigmoid(),
                (pred_bboxes_grid.detach() * st_px),
                ap_px,
                gt_labels,
                gt_bboxes_t,
                mask_gt_t,
            )
            target_scores_f = target_scores.float()
            target_scores_sum = max(target_scores_f.sum(), 1.0)

            loss_cls = (
                F.binary_cross_entropy_with_logits(pred_scores, target_scores_f, reduction="sum") / target_scores_sum
            ) * self.cls_weight

            if fg_mask.sum():
                imgsz_t = torch.tensor(img_size, device=device, dtype=torch.float32)
                lb, ld = self.criterion.bbox_loss(
                    pred_distri,
                    pred_bboxes_grid,
                    ap_grid,
                    target_bboxes / st_px,
                    target_scores_f,
                    target_scores_sum,
                    fg_mask,
                    imgsz_t,
                    st_px,
                )
                loss_box = lb * self.box_weight
                loss_dfl = ld * self.dfl_weight
            else:
                loss_box = torch.zeros((), device=device, dtype=torch.float32)
                loss_dfl = torch.zeros((), device=device, dtype=torch.float32)

            total_loss = (loss_box + loss_cls + loss_dfl) * aux_scale
            out: Dict[str, torch.Tensor] = {
                "loss": total_loss,
                "loss_box": loss_box.detach(),
                "loss_cls": loss_cls.detach(),
                "loss_dfl": loss_dfl.detach(),
            }

            if targets is not None and self.slot_loss_weight > 0:
                sl = self.slot_criterion(
                    slots=slot_info["slots"],
                    attn_ori=slot_info["attn_ori"],
                    obj_queries=self.slot_guidance.slot_attention.obj_queries,
                    resolutions=slot_info["resolutions"],
                    gt_bboxes=gt_bboxes_t,
                    gt_labels=gt_labels,
                    mask_gt=mask_gt_t,
                    img_size=img_size,
                    dots=slot_info.get("dots"),
                    slots_sub=slot_info.get("slots_sub"),
                    presence_logits=slot_info.get("presence_logits"),
                )
                out["loss"] = out["loss"] + aux_scale * self.slot_loss_weight * sl["loss_slot"]
                out["loss_slot"] = sl["loss_slot"].detach()
                out["loss_bg_attn"] = sl["loss_bg_attn"].detach()
                out["loss_fg_attn"] = sl["loss_fg_attn"].detach()
                out["loss_suppress"] = sl["loss_suppress"].detach()
                out["loss_cls_attn"] = sl["loss_cls_attn"].detach()
                out["loss_ortho"] = sl["loss_ortho"].detach()
                out["loss_presence"] = sl["loss_presence"].detach()

        return out

    @torch.no_grad()
    def forward_val(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, Any]:
        preds = self.predict(inputs, conf_threshold=self.val_conf_threshold, multi_label=True, **kwargs)
        output: Dict[str, Any] = {"preds": preds}
        if targets is not None:
            was_training = self.training
            self.train()
            loss_out = self.forward_train(inputs, targets)
            if not was_training:
                self.eval()
            output.update(loss_out)
        return output

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        multi_label: bool = False,
        max_nms: int = 5000,
        **kwargs: Any,
    ) -> List[Dict[str, torch.Tensor]]:
        from ultralytics.utils.tal import make_anchors

        self.yolo_model.eval()
        inputs = self._prepare_inputs(inputs, is_train=False)
        c_th = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        n_th = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        m_det = self.max_det if max_det is None else int(max_det)

        feats, boxes_raw, scores_raw, _, (img_h, img_w) = self.forward_features_and_head(inputs)
        head = self.yolo_model.model[-1]
        a_raw, s_raw = make_anchors(feats, head.stride, 0.5)
        ap = (a_raw * s_raw).to(device=inputs.device, dtype=torch.float32)
        st = s_raw.to(device=inputs.device, dtype=torch.float32)

        return _decode_and_nms(
            boxes_raw, scores_raw, ap, st, head.dfl, img_h, img_w, c_th, n_th, m_det, multi_label, max_nms
        )


# ==============================================================================
# 3. BenchSlotDeformHRPaperYOLO11n (Condensed SlotDeformHRYOLO11 from VisDrone_slot_deform_hr)
# ==============================================================================
@MODELS.register_module(name="BenchSlotDeformHRPaperYOLO11n", force=True)
@MODELS.register_module(name="SlotDeformHRYOLO11n", force=True)
class BenchSlotDeformHRPaperYOLO11n(VisDroneBenchYOLO11n):
    """Condensed Paper Architecture (VisDrone_slot_deform_hr/model.py) on Ultralytics YOLOv11n:
    LR Backbone+Neck (960) -> CondensedSlotGuidanceModule -> DeformableHRPatchSampler
    (LayerScale + Stochastic Branch Drop + MicroPatchEncoder) -> Controlled P3 Fusion -> Head.
    """

    def __init__(
        self,
        num_classes: int = 10,
        backbone_size: int = 960,
        # Block 1: Minimal Semantic Slot Guidance
        slot_dim: int = 64,
        num_prototypes: Union[int, List[int], Tuple[int, ...]] = (2, 2, 2, 1, 2, 3, 3, 3, 2, 2),
        num_iters: int = 1,
        use_cosine_attn: bool = True,
        slot_dropout: float = 0.1,
        slot_loss_weight: float = 0.3,
        # Blocks 2 & 3: Deformable HR Micro-Patch Sampler & Controlled P3 Fusion
        num_patches: int = 192,
        patch_size: int = 32,
        base_patch_radius: float = 0.035,
        max_offset_cells: float = 1.5,
        class_focus_weights: Optional[List[float]] = None,
        use_uncertainty_routing: bool = True,
        uncertainty_floor: float = 0.2,
        spread_local_3x3: bool = True,
        patch_dropout: float = 0.1,
        branch_drop_prob: float = 0.2,
        layer_scale_init: float = 0.1,
        use_patch_cls_loss: bool = True,
        patch_loss_weight: float = 0.2,
        patch_cls_loss_weight: float = 0.3,
        **kwargs: Any,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        self.backbone_size = int(backbone_size)
        self.slot_loss_weight = float(slot_loss_weight)
        self.patch_loss_weight = float(patch_loss_weight)
        self.patch_cls_loss_weight = float(patch_cls_loss_weight)

        self.slot_guidance = CondensedSlotGuidanceModule(
            in_channels=(64, 128, 256),
            slot_dim=slot_dim,
            num_classes=num_classes,
            num_prototypes=num_prototypes,
            num_iters=num_iters,
            use_cosine_attn=use_cosine_attn,
            slot_dropout=slot_dropout,
        )
        self.slot_criterion = CondensedSlotGuidanceLoss(num_classes=num_classes)
        self.patch_sampler = DeformableHRPatchSampler(
            p3_channels=64,
            num_classes=num_classes,
            num_patches=num_patches,
            patch_size=patch_size,
            base_patch_radius=base_patch_radius,
            max_offset_cells=max_offset_cells,
            class_focus_weights=class_focus_weights,
            use_uncertainty_routing=use_uncertainty_routing,
            uncertainty_floor=uncertainty_floor,
            spread_local_3x3=spread_local_3x3,
            patch_dropout=patch_dropout,
            branch_drop_prob=branch_drop_prob,
            layer_scale_init=layer_scale_init,
            use_patch_cls_loss=use_patch_cls_loss,
        )

    def _prepare_lr_input(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            x_lr = F.interpolate(
                inputs,
                size=(self.backbone_size, self.backbone_size),
                mode="bilinear",
                align_corners=False,
            )
            return x_lr, (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def forward_features_and_head(
        self,
        inputs: torch.Tensor,
        use_patch: bool = True,
        guidance_mode: str = "slot",
        use_offset: bool = True,
        use_scale: bool = True,
        k_override: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any], Tuple[int, int]]:
        x_lr, lr_size = self._prepare_lr_input(inputs)
        _, p3, p4, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_lr)
        box_feats = [p3, p4, p5]
        cls_feats = [p3, p4, p5]
        head = self.yolo_model.model[-1]

        # 1. Minimal Semantic Slot Guidance (no FiLM write-back)
        slot_info = self.slot_guidance([p3, p4, p5])

        # 2. Deformable High-Res Micro-Patch Sampling & Controlled Fusion into P3
        if use_patch:
            conf_map = None
            if guidance_mode == "conf":
                with torch.no_grad():
                    conf_map = head.cv3[0](cls_feats[0]).sigmoid()
            p3_box_ref, p3_cls_ref, patch_info = self.patch_sampler(
                x_hr=inputs,
                p3_box=box_feats[0],
                p3_cls=cls_feats[0],
                attn_ori=slot_info["attn_ori"],
                conf_map=conf_map,
                guidance_mode=guidance_mode,
                use_offset=use_offset,
                use_scale=use_scale,
                k_override=k_override,
            )
            box_feats[0] = p3_box_ref
            cls_feats[0] = p3_cls_ref
            slot_info["patch_info"] = patch_info
            slot_info["p3_orig"] = p3
            slot_info["p3_box_ref"] = p3_box_ref
            slot_info["p3_cls_ref"] = p3_cls_ref

        bs = box_feats[0].shape[0]
        boxes_raw = torch.cat(
            [head.cv2[i](box_feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)],
            dim=-1,
        )
        scores_raw = torch.cat(
            [head.cv3[i](cls_feats[i]).view(bs, self.num_classes, -1) for i in range(head.nl)],
            dim=-1,
        )
        return box_feats, boxes_raw, scores_raw, slot_info, lr_size

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        from ultralytics.utils.tal import make_anchors

        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)
        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)

        bs = inputs.shape[0]
        device = inputs.device
        feats, boxes_raw, scores_raw, slot_info, lr_size = self.forward_features_and_head(inputs)
        head = self.yolo_model.model[-1]
        aux_scale = self.nbs if self.nbs > 0 else float(bs)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            pred_distri = torch.nan_to_num(
                boxes_raw.permute(0, 2, 1).contiguous().float(), nan=0.0, posinf=50.0, neginf=-50.0
            ).clamp(-50.0, 50.0)
            pred_scores = torch.nan_to_num(
                scores_raw.permute(0, 2, 1).contiguous().float(), nan=0.0, posinf=30.0, neginf=-30.0
            ).clamp(-30.0, 30.0)

            a_raw, s_raw = make_anchors(feats, head.stride, 0.5)
            ap_grid = a_raw.to(device=device, dtype=torch.float32)
            st_px = s_raw.to(device=device, dtype=torch.float32)
            ap_px = ap_grid * st_px
            pred_bboxes_grid = self.criterion.bbox_decode(ap_grid, pred_distri)

            gt_bboxes, gt_labels, mask_gt = _prepare_gt_xyxy(targets, lr_size, device)
            gt_bboxes_t = gt_bboxes.float()
            mask_gt_t = mask_gt.float()

            _, target_bboxes, target_scores, fg_mask, _ = self.criterion.assigner(
                pred_scores.detach().sigmoid(),
                (pred_bboxes_grid.detach() * st_px),
                ap_px,
                gt_labels,
                gt_bboxes_t,
                mask_gt_t,
            )
            target_scores_f = target_scores.float()
            target_scores_sum = max(target_scores_f.sum(), 1.0)

            loss_cls = (
                F.binary_cross_entropy_with_logits(pred_scores, target_scores_f, reduction="sum") / target_scores_sum
            ) * self.cls_weight

            if fg_mask.sum():
                imgsz_t = torch.tensor(lr_size, device=device, dtype=torch.float32)
                lb, ld = self.criterion.bbox_loss(
                    pred_distri,
                    pred_bboxes_grid,
                    ap_grid,
                    target_bboxes / st_px,
                    target_scores_f,
                    target_scores_sum,
                    fg_mask,
                    imgsz_t,
                    st_px,
                )
                loss_box = lb * self.box_weight
                loss_dfl = ld * self.dfl_weight
            else:
                loss_box = torch.zeros((), device=device, dtype=torch.float32)
                loss_dfl = torch.zeros((), device=device, dtype=torch.float32)

            total_loss = (loss_box + loss_cls + loss_dfl) * aux_scale
            out: Dict[str, torch.Tensor] = {
                "loss": total_loss,
                "loss_box": loss_box.detach(),
                "loss_cls": loss_cls.detach(),
                "loss_dfl": loss_dfl.detach(),
            }

            if targets is not None:
                if self.slot_loss_weight > 0:
                    sl = self.slot_criterion(slot_info, gt_bboxes_t, gt_labels, mask_gt_t, lr_size)
                    out["loss"] = out["loss"] + aux_scale * self.slot_loss_weight * sl["loss_slot"]
                    out["loss_slot"] = sl["loss_slot"].detach()
                    out["loss_slot_fgbg"] = sl["loss_slot_fgbg"].detach()
                    out["loss_slot_cls"] = sl["loss_slot_cls"].detach()
                    out["loss_slot_ortho"] = sl["loss_slot_ortho"].detach()

                if "patch_info" in slot_info and (self.patch_loss_weight > 0 or self.patch_cls_loss_weight > 0):
                    pl = self.patch_sampler.compute_patch_loss(
                        slot_info["patch_info"], gt_bboxes_t, gt_labels, mask_gt_t, lr_size
                    )
                    if self.patch_loss_weight > 0:
                        out["loss"] = out["loss"] + aux_scale * self.patch_loss_weight * pl["loss_patch"]
                        out["loss_patch"] = pl["loss_patch"].detach()
                        out["loss_patch_offset"] = pl["loss_patch_offset"].detach()
                        out["loss_patch_scale"] = pl["loss_patch_scale"].detach()
                    if self.patch_cls_loss_weight > 0 and "loss_patch_cls" in pl:
                        out["loss"] = out["loss"] + aux_scale * self.patch_cls_loss_weight * pl["loss_patch_cls"]
                        out["loss_patch_cls"] = pl["loss_patch_cls"].detach()

        return out

    @torch.no_grad()
    def forward_val(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, Any]:
        preds = self.predict(inputs, conf_threshold=self.val_conf_threshold, multi_label=True, **kwargs)
        output: Dict[str, Any] = {"preds": preds}
        if targets is not None:
            was_training = self.training
            self.train()
            loss_out = self.forward_train(inputs, targets)
            if not was_training:
                self.eval()
            output.update(loss_out)
        return output

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        multi_label: bool = False,
        max_nms: int = 5000,
        use_patch: bool = True,
        guidance_mode: str = "slot",
        use_offset: bool = True,
        use_scale: bool = True,
        k_override: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Dict[str, torch.Tensor]]:
        from ultralytics.utils.tal import make_anchors

        self.yolo_model.eval()
        inputs = self._prepare_inputs(inputs, is_train=False)
        c_th = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        n_th = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        m_det = self.max_det if max_det is None else int(max_det)

        feats, boxes_raw, scores_raw, _, (lr_h, lr_w) = self.forward_features_and_head(
            inputs,
            use_patch=use_patch,
            guidance_mode=guidance_mode,
            use_offset=use_offset,
            use_scale=use_scale,
            k_override=k_override,
        )
        head = self.yolo_model.model[-1]
        a_raw, s_raw = make_anchors(feats, head.stride, 0.5)
        ap = (a_raw * s_raw).to(device=inputs.device, dtype=torch.float32)
        st = s_raw.to(device=inputs.device, dtype=torch.float32)

        return _decode_and_nms(
            boxes_raw, scores_raw, ap, st, head.dfl, lr_h, lr_w, c_th, n_th, m_det, multi_label, max_nms
        )


# ==============================================================================
# 4. BenchQueryDetYOLO11n (Cascade Sparse Query-Guided P2 — QueryDet / CEASC)
# ==============================================================================
@MODELS.register_module(name="BenchQueryDetYOLO11n", force=True)
class BenchQueryDetYOLO11n(VisDroneBenchYOLO11n):
    """Sparse Query-Guided Stride-4 P2 Detector on Ultralytics YOLOv11n."""

    def __init__(
        self,
        num_classes: int = 10,
        backbone_size: int = 960,
        num_queries: int = 192,
        query_loss_weight: float = 0.5,
        small_area_thresh: float = 1024.0,
        **kwargs: Any,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        self.backbone_size = int(backbone_size)
        self.num_queries = max(1, int(num_queries))
        self.query_loss_weight = float(query_loss_weight)
        self.small_area_thresh = float(small_area_thresh)
        reg_max = self.yolo_model.model[-1].reg_max

        self.query_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.query_head[-1].bias, -3.0)

        self.p2_fuse = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.p2_cv2 = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 4 * reg_max),
        )
        self.p2_cv3 = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, num_classes),
        )
        nn.init.constant_(self.p2_cv2[-1].bias, 1.0)
        nn.init.constant_(self.p2_cv3[-1].bias, -6.0)

    def _maybe_resize(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            x = F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False)
            return x, (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def _forward_sparse_p2(self, x_lr: torch.Tensor):
        from ultralytics.utils.tal import make_anchors

        feat2, p3, p4, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_lr)
        feats = [p3, p4, p5]
        head = self.yolo_model.model[-1]
        bs, _, h3, w3 = p3.shape
        h2, w2 = int(feat2.shape[2]), int(feat2.shape[3])

        q_logits = self.query_head(p3)  # [B, 1, H3, W3]
        q_prob = q_logits.sigmoid()
        is_peak = (q_prob == F.max_pool2d(q_prob, kernel_size=3, stride=1, padding=1)) & (q_prob > 0.0)
        peak_score = torch.where(is_peak, q_prob, q_prob * 0.05).flatten(1)
        k_eff = min(self.num_queries, h3 * w3)
        _, top_p3_idx = torch.topk(peak_score, k=k_eff, dim=1, sorted=False)

        gy3 = top_p3_idx // w3
        gx3 = top_p3_idx % w3
        dy = torch.tensor([0, 0, 1, 1], device=x_lr.device).view(1, 1, 4)
        dx = torch.tensor([0, 1, 0, 1], device=x_lr.device).view(1, 1, 4)
        gy2 = (gy3.unsqueeze(-1) * 2 + dy).clamp(0, h2 - 1).reshape(bs, k_eff * 4)
        gx2 = (gx3.unsqueeze(-1) * 2 + dx).clamp(0, w2 - 1).reshape(bs, k_eff * 4)
        idx_p2 = gy2 * w2 + gx2

        f2_sel = torch.gather(feat2.flatten(2), 2, idx_p2.unsqueeze(1).expand(-1, 64, -1)).transpose(1, 2)
        p3_sel = torch.gather(p3.flatten(2), 2, top_p3_idx.unsqueeze(1).expand(-1, 64, -1)).transpose(1, 2)
        p3_sel = p3_sel.repeat_interleave(4, dim=1)

        sparse_feat = self.p2_fuse(torch.cat([f2_sel, p3_sel], dim=-1))
        p2_boxes_raw = self.p2_cv2(sparse_feat).transpose(1, 2)
        p2_scores_raw = self.p2_cv3(sparse_feat).transpose(1, 2)

        boxes_p345 = torch.cat([head.cv2[i](feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)], dim=-1)
        scores_p345 = torch.cat([head.cv3[i](feats[i]).view(bs, self.num_classes, -1) for i in range(head.nl)], dim=-1)

        boxes_raw = torch.cat([boxes_p345, p2_boxes_raw], dim=-1)
        scores_raw = torch.cat([scores_p345, p2_scores_raw], dim=-1)

        a_raw, s_raw = make_anchors(feats, head.stride, 0.5)
        ap_345 = (a_raw * s_raw).to(x_lr.device).unsqueeze(0).expand(bs, -1, -1)
        st_345 = s_raw.to(x_lr.device).unsqueeze(0).expand(bs, -1, -1)

        ap_p2 = torch.stack([(gx2.float() + 0.5) * 4.0, (gy2.float() + 0.5) * 4.0], dim=-1)
        st_p2 = torch.full((bs, k_eff * 4, 1), 4.0, device=x_lr.device, dtype=st_345.dtype)

        anchor_points = torch.cat([ap_345, ap_p2], dim=1)  # (B, N_total, 2)
        stride_tensor = torch.cat([st_345, st_p2], dim=1)  # (B, N_total, 1)
        return feats, boxes_raw, scores_raw, anchor_points, stride_tensor, q_logits

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        from ultralytics.utils.ops import xywh2xyxy

        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)

        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)
        x_lr, lr_size = self._maybe_resize(inputs)
        feats, boxes_raw, scores_raw, ap_px, st_px, q_logits = self._forward_sparse_p2(x_lr)

        bs = x_lr.shape[0]
        device = x_lr.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pred_distri = boxes_raw.permute(0, 2, 1).contiguous().float()
            pred_scores = scores_raw.permute(0, 2, 1).contiguous().float()
            ap_px_f = ap_px.float()
            st_px_f = st_px.float().clamp(min=1.0)
            ap_grid = ap_px_f / st_px_f
            pred_bboxes_grid = self.criterion.bbox_decode(ap_grid, pred_distri)

            gt_bboxes, gt_labels, mask_gt = _prepare_gt_xyxy(targets, lr_size, device)
            gt_bboxes = gt_bboxes.float()
            mask_gt = mask_gt.float()

            loss_box_acc = torch.zeros((), device=device, dtype=torch.float32)
            loss_cls_acc = torch.zeros((), device=device, dtype=torch.float32)
            loss_dfl_acc = torch.zeros((), device=device, dtype=torch.float32)
            imgsz_t = torch.tensor(lr_size, device=device, dtype=torch.float32)

            for b in range(bs):
                _, target_bboxes, target_scores, fg_mask, _ = self.criterion.assigner(
                    pred_scores[b : b + 1].detach().sigmoid(),
                    (pred_bboxes_grid[b : b + 1].detach() * st_px_f[b : b + 1]),
                    ap_px_f[b],
                    gt_labels[b : b + 1],
                    gt_bboxes[b : b + 1],
                    mask_gt[b : b + 1],
                )
                target_scores_sum = max(target_scores.sum(), 1)
                loss_cls_acc = loss_cls_acc + (
                    self.criterion.bce(pred_scores[b : b + 1], target_scores.float()).sum() / target_scores_sum
                )
                if fg_mask.sum():
                    lb, ld = self.criterion.bbox_loss(
                        pred_distri[b : b + 1],
                        pred_bboxes_grid[b : b + 1],
                        ap_grid[b],
                        target_bboxes / st_px_f[b : b + 1],
                        target_scores.float(),
                        target_scores_sum,
                        fg_mask,
                        imgsz_t,
                        st_px_f[b],
                    )
                    loss_box_acc = loss_box_acc + lb
                    loss_dfl_acc = loss_dfl_acc + ld

            loss_box = (loss_box_acc / max(bs, 1)) * self.box_weight
            loss_cls = (loss_cls_acc / max(bs, 1)) * self.cls_weight
            loss_dfl = (loss_dfl_acc / max(bs, 1)) * self.dfl_weight
            scale_factor = self.nbs if self.nbs > 0 else float(bs)
            total_loss = (loss_box + loss_cls + loss_dfl) * scale_factor

            out: Dict[str, torch.Tensor] = {
                "loss": total_loss,
                "loss_box": loss_box.detach(),
                "loss_cls": loss_cls.detach(),
                "loss_dfl": loss_dfl.detach(),
            }

        if targets is not None and self.query_loss_weight > 0:
            q_tgt = _build_p3_fg_mask(
                gt_bboxes.float(), mask_gt.float(), q_logits.shape[2], q_logits.shape[3], lr_size, max_area_px=self.small_area_thresh
            )
            pos_w = torch.tensor([4.0], device=device)
            loss_q = F.binary_cross_entropy_with_logits(q_logits.float(), q_tgt, pos_weight=pos_w)
            out["loss"] = out["loss"] + scale_factor * self.query_loss_weight * loss_q
            out["loss_query"] = loss_q.detach()

        return out

    @torch.no_grad()
    def forward_val(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, Any]:
        preds = self.predict(inputs, conf_threshold=self.val_conf_threshold, multi_label=True, **kwargs)
        output: Dict[str, Any] = {"preds": preds}
        if targets is not None:
            was_training = self.training
            self.train()
            output.update(self.forward_train(inputs, targets))
            if not was_training:
                self.eval()
        return output

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        multi_label: bool = False,
        max_nms: int = 5000,
        **kwargs: Any,
    ) -> List[Dict[str, torch.Tensor]]:
        self.yolo_model.eval()
        inputs = self._prepare_inputs(inputs, is_train=False)
        c_th = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        n_th = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        m_det = self.max_det if max_det is None else int(max_det)

        x_lr, (lr_h, lr_w) = self._maybe_resize(inputs)
        _, boxes_raw, scores_raw, ap_px, st_px, _ = self._forward_sparse_p2(x_lr)
        head = self.yolo_model.model[-1]
        return _decode_and_nms(
            boxes_raw, scores_raw, ap_px, st_px, head.dfl, lr_h, lr_w, c_th, n_th, m_det, multi_label, max_nms
        )


# ==============================================================================
# 4. BenchGFNetYOLO11n (GFNet: Glance and Focus Network — NeurIPS 2020)
# ==============================================================================
@MODELS.register_module(name="BenchGFNetYOLO11n", force=True)
class BenchGFNetYOLO11n(VisDroneBenchYOLO11n):
    """GFNet (Glance and Focus, Wang et al. NeurIPS 2020) adapted for High-Res Aerial Detection.

    Architecture:
      - Glance Stage: Runs shared YOLOv11n on low-res global image (`glance_size`, default 640)
        to obtain global detections + multi-scale Glance context (`P3`, `P5`).
      - Focus Stage (Recurrent Spatial Policy): A GRUCell policy takes Glance context and
        sequentially proposes `focus_steps` (default 4) non-redundant HR focus patch locations
        `(cx_t, cy_t)`. At each step, the policy samples local Glance features at `(cx_t, cy_t)`
        and updates its recurrent hidden state so the next step attends to a new uncovered region.
      - Inference: Runs Glance pass + batched HR Focus crops (`patch_size` cropped from HR 1280,
        resized to `focus_infer_size`), maps boxes back to HR coordinates, and merges via GPU NMS.
    """

    def __init__(
        self,
        glance_size: int = 640,
        focus_steps: int = 4,
        patch_size: int = 512,
        focus_infer_size: int = 640,
        policy_dim: int = 128,
        focus_cov_weight: float = 0.5,
        focus_div_weight: float = 0.3,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.glance_size = int(glance_size)
        self.focus_steps = max(1, int(focus_steps))
        self.patch_size = int(patch_size)
        self.focus_infer_size = int(focus_infer_size)
        self.policy_dim = int(policy_dim)
        self.focus_cov_weight = float(focus_cov_weight)
        self.focus_div_weight = float(focus_div_weight)

        # Global Glance context -> initial GRU hidden state h_0
        self.glance_ctx_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, policy_dim),
            nn.LayerNorm(policy_dim),
            nn.SiLU(inplace=True),
        )
        # Local Glance P3 glimpse encoder at predicted (cx_t, cy_t) -> GRU input
        self.glimpse_proj = nn.Sequential(
            nn.Linear(64 + 2, policy_dim),
            nn.LayerNorm(policy_dim),
            nn.SiLU(inplace=True),
        )
        # Recurrent Focus Policy (GFNet sequential non-redundant attention)
        self.focus_gru = nn.GRUCell(policy_dim, policy_dim)
        self.coord_head = nn.Sequential(
            nn.Linear(policy_dim, policy_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(policy_dim // 2, 2),
        )
        # Initialize bias near image quadrants for clean early exploration
        nn.init.zeros_(self.coord_head[-1].bias)

    def _resize_glance(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.glance_size > 0 and (h != self.glance_size or w != self.glance_size):
            x = F.interpolate(inputs, size=(self.glance_size, self.glance_size), mode="bilinear", align_corners=False)
            return x, (self.glance_size, self.glance_size)
        return inputs, (h, w)

    def _propose_focus_centers(self, p3: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
        """Sequentially predict `T = focus_steps` normalized centers (B, T, 2) in [0, 1]^2."""
        bs = p3.shape[0]
        h_state = self.glance_ctx_proj(p5)  # (B, D)
        centers: List[torch.Tensor] = []

        for _ in range(self.focus_steps):
            # Predict normalized center (cx, cy) in [0.1, 0.9] to keep patch inside image
            xy_norm = torch.sigmoid(self.coord_head(h_state)) * 0.8 + 0.1  # (B, 2)
            centers.append(xy_norm)

            # Sample local Glance P3 feature at predicted (cx, cy) via differentiable grid_sample
            grid = (xy_norm * 2.0 - 1.0).view(bs, 1, 1, 2)  # (B, 1, 1, 2) in [-1, 1]
            glimpse_feat = F.grid_sample(
                p3.float(), grid.float(), mode="bilinear", padding_mode="border", align_corners=False
            ).view(bs, 64)
            step_in = self.glimpse_proj(torch.cat([glimpse_feat.to(h_state.dtype), xy_norm.to(h_state.dtype)], dim=-1))
            h_state = self.focus_gru(step_in, h_state)

        return torch.stack(centers, dim=1)  # (B, T, 2)

    def _compute_focus_policy_loss(
        self,
        centers: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Train sequential focus centers to cover GT objects (weighted to small objects) without overlap."""
        device = centers.device
        bs, t_steps, _ = centers.shape

        # 1. Anti-redundancy diversity loss: repel focus patches that are closer than min_dist
        min_dist = 0.28
        diff = centers.unsqueeze(2) - centers.unsqueeze(1)  # (B, T, T, 2)
        dist_mat = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)  # (B, T, T)
        eye_mask = 1.0 - torch.eye(t_steps, device=device).unsqueeze(0)
        loss_div = (F.relu(min_dist - dist_mat) * eye_mask).sum() / max(1.0, float(bs * t_steps * max(1, t_steps - 1)))

        # 2. Coverage loss: each GT box should be close to at least one focus center (Chamfer-style, small-object weighted)
        cov_losses: List[torch.Tensor] = []
        if targets:
            for b in range(bs):
                boxes = targets[b].get("boxes")
                if boxes is None or len(boxes) == 0:
                    continue
                gb = boxes.to(device=device, dtype=torch.float32)  # (M, 4) normalized cx, cy, w, h
                gt_xy = gb[:, :2]  # (M, 2)
                # Upweight small objects (area < 0.002)
                areas = (gb[:, 2] * gb[:, 3]).clamp(min=1e-6)
                weights = (1.0 / areas.sqrt()).clamp(1.0, 5.0)
                weights = weights / weights.sum().clamp(min=1e-6)

                # Distance from each GT to nearest focus center + each focus center to nearest GT
                d_gt_to_c = torch.cdist(gt_xy.unsqueeze(0), centers[b : b + 1].float()).squeeze(0)  # (M, T)
                min_gt_d = d_gt_to_c.min(dim=1).values  # (M,)
                min_c_d = d_gt_to_c.min(dim=0).values.mean()  # scalar
                cov_losses.append((min_gt_d * weights).sum() + 0.5 * min_c_d)

        loss_cov = torch.stack(cov_losses).mean() if cov_losses else (0.0 * centers.sum())
        return loss_cov, loss_div

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)

        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)
        x_glance, _ = self._resize_glance(inputs)
        _, p3, p4, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_glance)
        feats = [p3, p4, p5]
        head = self.yolo_model.model[-1]
        bs = x_glance.shape[0]
        boxes_raw = torch.cat([head.cv2[i](feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)], dim=-1)
        scores_raw = torch.cat([head.cv3[i](feats[i]).view(bs, self.num_classes, -1) for i in range(head.nl)], dim=-1)

        batch = self._format_targets(targets, device=inputs.device)
        loss_vec, loss_items = self.criterion({"boxes": boxes_raw, "scores": scores_raw, "feats": feats}, batch)
        total_loss = self._scale_det_loss(loss_vec, bs)

        centers = self._propose_focus_centers(p3, p5)
        loss_cov, loss_div = self._compute_focus_policy_loss(centers, targets)
        aux_scale = self.nbs if self.nbs > 0 else float(bs)
        total_loss = total_loss + aux_scale * (self.focus_cov_weight * loss_cov + self.focus_div_weight * loss_div)

        return {
            "loss": total_loss,
            "loss_box": loss_items["box_loss"].detach(),
            "loss_cls": loss_items["cls_loss"].detach(),
            "loss_dfl": loss_items["dfl_loss"].detach(),
            "loss_focus_cov": loss_cov.detach(),
            "loss_focus_div": loss_div.detach(),
        }

    @torch.no_grad()
    def forward_val(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, Any]:
        preds = self.predict(inputs, conf_threshold=self.val_conf_threshold, multi_label=True, **kwargs)
        output: Dict[str, Any] = {"preds": preds}
        if targets is not None:
            was_training = self.training
            self.train()
            output.update(self.forward_train(inputs, targets))
            if not was_training:
                self.eval()
        return output

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        multi_label: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, torch.Tensor]]:
        c_th = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        n_th = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        m_det = self.max_det if max_det is None else int(max_det)

        inputs = self._prepare_inputs(inputs, is_train=False)
        bs, _, in_h, in_w = inputs.shape
        x_glance, _ = self._resize_glance(inputs)
        self.yolo_model.eval()

        # 1. Glance stage: features -> recurrent focus patch centers + global detections
        _, p3, _, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_glance)
        focus_centers = self._propose_focus_centers(p3, p5)  # (B, T, 2) normalized [0, 1]
        glance_dets = super().predict(
            x_glance, conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, multi_label=multi_label
        )

        cw = min(self.patch_size, in_w)
        ch = min(self.patch_size, in_h)
        results: List[Dict[str, torch.Tensor]] = []

        for b in range(bs):
            all_xyxy, all_scores, all_labels = [], [], []
            gd = glance_dets[b]
            if len(gd["boxes"]) > 0:
                bn = gd["boxes"]
                cx, cy, bw, bh = bn[:, 0] * in_w, bn[:, 1] * in_h, bn[:, 2] * in_w, bn[:, 3] * in_h
                all_xyxy.append(torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1))
                all_scores.append(gd["scores"])
                all_labels.append(gd["labels"])

            # 2. Focus stage: crop T sequential HR focus patches & run batched inference
            crops = []
            crop_coords: List[Tuple[int, int, int, int]] = []
            for t in range(self.focus_steps):
                fcx = int(round(float(focus_centers[b, t, 0].item()) * in_w))
                fcy = int(round(float(focus_centers[b, t, 1].item()) * in_h))
                x1 = max(0, min(in_w - cw, fcx - cw // 2))
                y1 = max(0, min(in_h - ch, fcy - ch // 2))
                x2, y2 = x1 + cw, y1 + ch
                crop_coords.append((x1, y1, x2, y2))
                crop = F.interpolate(
                    inputs[b : b + 1, :, y1:y2, x1:x2],
                    size=(self.focus_infer_size, self.focus_infer_size),
                    mode="bilinear",
                    align_corners=False,
                )
                crops.append(crop)

            focus_dets = super().predict(
                torch.cat(crops, dim=0), conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, multi_label=multi_label
            )
            for (x1, y1, x2, y2), fd in zip(crop_coords, focus_dets):
                if len(fd["boxes"]) == 0:
                    continue
                bn = fd["boxes"]
                tw, th = float(x2 - x1), float(y2 - y1)
                cx, cy, bw, bh = bn[:, 0] * tw + x1, bn[:, 1] * th + y1, bn[:, 2] * tw, bn[:, 3] * th
                all_xyxy.append(torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1))
                all_scores.append(fd["scores"])
                all_labels.append(fd["labels"])

            if not all_xyxy:
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32, device=inputs.device),
                        "scores": torch.zeros((0,), dtype=torch.float32, device=inputs.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=inputs.device),
                    }
                )
                continue

            cat_xyxy = torch.cat(all_xyxy, dim=0)
            cat_scores = torch.cat(all_scores, dim=0)
            cat_labels = torch.cat(all_labels, dim=0)
            cat_xyxy[:, [0, 2]] = cat_xyxy[:, [0, 2]].clamp(0.0, float(in_w))
            cat_xyxy[:, [1, 3]] = cat_xyxy[:, [1, 3]].clamp(0.0, float(in_h))
            keep = torchvision.ops.batched_nms(cat_xyxy, cat_scores, cat_labels, n_th)[:m_det]
            kept = cat_xyxy[keep]
            boxes_cxcywh = torch.stack(
                [
                    ((kept[:, 0] + kept[:, 2]) * 0.5) / float(in_w),
                    ((kept[:, 1] + kept[:, 3]) * 0.5) / float(in_h),
                    (kept[:, 2] - kept[:, 0]) / float(in_w),
                    (kept[:, 3] - kept[:, 1]) / float(in_h),
                ],
                dim=-1,
            ).clamp(0.0, 1.0)
            results.append({"boxes": boxes_cxcywh, "scores": cat_scores[keep], "labels": cat_labels[keep]})

        return results


# ==============================================================================
# 5. BenchClusterCropYOLO11n (Density-Guided 2-Stage Cluster Crop — DMNet/ClusDet)
# ==============================================================================
@MODELS.register_module(name="BenchClusterCropYOLO11n", force=True)
class BenchClusterCropYOLO11n(VisDroneBenchYOLO11n):
    """Density-Guided 2-Stage Foreground Cluster Cropping on Ultralytics YOLOv11n."""

    def __init__(
        self,
        backbone_size: int = 640,
        num_clusters: int = 4,
        cluster_crop_size: int = 512,
        cluster_infer_size: int = 640,
        density_loss_weight: float = 0.5,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.backbone_size = int(backbone_size)
        self.num_clusters = max(1, int(num_clusters))
        self.cluster_crop_size = int(cluster_crop_size)
        self.cluster_infer_size = int(cluster_infer_size)
        self.density_loss_weight = float(density_loss_weight)

        self.density_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.density_head[-1].bias, -2.5)

    def _maybe_resize(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            x = F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False)
            return x, (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs: Any) -> Dict[str, torch.Tensor]:
        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)

        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)
        x_lr, lr_size = self._maybe_resize(inputs)
        _, p3, p4, p5 = _run_ultralytics_backbone_neck(self.yolo_model, x_lr)
        feats = [p3, p4, p5]
        head = self.yolo_model.model[-1]
        bs = x_lr.shape[0]
        boxes_raw = torch.cat([head.cv2[i](feats[i]).view(bs, 4 * head.reg_max, -1) for i in range(head.nl)], dim=-1)
        scores_raw = torch.cat([head.cv3[i](feats[i]).view(bs, self.num_classes, -1) for i in range(head.nl)], dim=-1)

        batch = self._format_targets(targets, device=inputs.device)
        loss_vec, loss_items = self.criterion({"boxes": boxes_raw, "scores": scores_raw, "feats": feats}, batch)
        out: Dict[str, torch.Tensor] = {
            "loss": self._scale_det_loss(loss_vec, inputs.shape[0]),
            "loss_box": loss_items["box_loss"].detach(),
            "loss_cls": loss_items["cls_loss"].detach(),
            "loss_dfl": loss_items["dfl_loss"].detach(),
        }

        if targets is not None and self.density_loss_weight > 0:
            aux_scale = self.nbs if self.nbs > 0 else float(bs)
            d_logits = self.density_head(p3)
            gt_bboxes, _, mask_gt = _prepare_gt_xyxy(targets, lr_size, inputs.device)
            d_tgt = _build_p3_fg_mask(gt_bboxes, mask_gt, d_logits.shape[2], d_logits.shape[3], lr_size)
            loss_d = F.binary_cross_entropy_with_logits(d_logits.float(), d_tgt)
            out["loss"] = out["loss"] + aux_scale * self.density_loss_weight * loss_d
            out["loss_density"] = loss_d.detach()

        return out

    def _propose_clusters(self, density_map: torch.Tensor, in_h: int, in_w: int) -> List[Tuple[int, int, int, int]]:
        h3, w3 = int(density_map.shape[0]), int(density_map.shape[1])
        d_smooth = F.avg_pool2d(density_map[None, None], kernel_size=9, stride=1, padding=4)[0, 0].clone()
        cw = min(self.cluster_crop_size, in_w)
        ch = min(self.cluster_crop_size, in_h)
        supp_rx = max(2, int(round(0.45 * cw * w3 / float(in_w))))
        supp_ry = max(2, int(round(0.45 * ch * h3 / float(in_h))))

        clusters: List[Tuple[int, int, int, int]] = []
        for _ in range(self.num_clusters):
            flat_idx = int(torch.argmax(d_smooth).item())
            if float(d_smooth.view(-1)[flat_idx].item()) < 0.02:
                break
            py, px = flat_idx // w3, flat_idx % w3
            cx = int(round((px + 0.5) * in_w / float(w3)))
            cy = int(round((py + 0.5) * in_h / float(h3)))
            x1 = max(0, min(in_w - cw, cx - cw // 2))
            y1 = max(0, min(in_h - ch, cy - ch // 2))
            clusters.append((x1, y1, x1 + cw, y1 + ch))
            d_smooth[max(0, py - supp_ry) : min(h3, py + supp_ry + 1), max(0, px - supp_rx) : min(w3, px + supp_rx + 1)] = 0.0
        return clusters

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        multi_label: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, torch.Tensor]]:
        c_th = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        n_th = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        m_det = self.max_det if max_det is None else int(max_det)

        inputs = self._prepare_inputs(inputs, is_train=False)
        bs, _, in_h, in_w = inputs.shape
        x_lr, _ = self._maybe_resize(inputs)
        self.yolo_model.eval()
        _, p3, _, _ = _run_ultralytics_backbone_neck(self.yolo_model, x_lr)
        density_maps = self.density_head(p3).sigmoid()[:, 0]

        base_dets = super().predict(x_lr, conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, multi_label=multi_label)
        results: List[Dict[str, torch.Tensor]] = []

        for b in range(bs):
            all_xyxy, all_scores, all_labels = [], [], []
            bd = base_dets[b]
            if len(bd["boxes"]) > 0:
                bn = bd["boxes"]
                cx, cy, bw, bh = bn[:, 0] * in_w, bn[:, 1] * in_h, bn[:, 2] * in_w, bn[:, 3] * in_h
                all_xyxy.append(torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1))
                all_scores.append(bd["scores"])
                all_labels.append(bd["labels"])

            clusters = self._propose_clusters(density_maps[b], in_h, in_w)
            if clusters:
                crops = [
                    F.interpolate(
                        inputs[b : b + 1, :, y1:y2, x1:x2],
                        size=(self.cluster_infer_size, self.cluster_infer_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    for (x1, y1, x2, y2) in clusters
                ]
                crop_dets = super().predict(
                    torch.cat(crops, dim=0), conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, multi_label=multi_label
                )
                for (x1, y1, x2, y2), cd in zip(clusters, crop_dets):
                    if len(cd["boxes"]) == 0:
                        continue
                    bn = cd["boxes"]
                    tw, th = float(x2 - x1), float(y2 - y1)
                    cx, cy, bw, bh = bn[:, 0] * tw + x1, bn[:, 1] * th + y1, bn[:, 2] * tw, bn[:, 3] * th
                    all_xyxy.append(torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=-1))
                    all_scores.append(cd["scores"])
                    all_labels.append(cd["labels"])

            if not all_xyxy:
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32, device=inputs.device),
                        "scores": torch.zeros((0,), dtype=torch.float32, device=inputs.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=inputs.device),
                    }
                )
                continue

            cat_xyxy = torch.cat(all_xyxy, dim=0)
            cat_scores = torch.cat(all_scores, dim=0)
            cat_labels = torch.cat(all_labels, dim=0)
            cat_xyxy[:, [0, 2]] = cat_xyxy[:, [0, 2]].clamp(0.0, float(in_w))
            cat_xyxy[:, [1, 3]] = cat_xyxy[:, [1, 3]].clamp(0.0, float(in_h))
            keep = torchvision.ops.batched_nms(cat_xyxy, cat_scores, cat_labels, n_th)[:m_det]
            kept = cat_xyxy[keep]
            boxes_cxcywh = torch.stack(
                [
                    ((kept[:, 0] + kept[:, 2]) * 0.5) / float(in_w),
                    ((kept[:, 1] + kept[:, 3]) * 0.5) / float(in_h),
                    (kept[:, 2] - kept[:, 0]) / float(in_w),
                    (kept[:, 3] - kept[:, 1]) / float(in_h),
                ],
                dim=-1,
            ).clamp(0.0, 1.0)
            results.append({"boxes": boxes_cxcywh, "scores": cat_scores[keep], "labels": cat_labels[keep]})

        return results
