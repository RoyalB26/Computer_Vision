"""SOTA High-Resolution Aerial Detection Competitor Paradigms on the same YOLOv11n base.

Implemented cleanly for 100% apples-to-apples paper benchmarking against `SlotDeformHRYOLO11`:
  1. `QueryDetYOLO11`   — Cascade Sparse Query-Guided P2 (QueryDet CVPR'22 / CEASC CVPR'23 style).
  2. `P2DenseYOLO11`    — Dense Stride-4 P2 High-Res Head (TPH-YOLOv5 / Drone-YOLO upper bound).
  3. `ClusterCropYOLO11`— Density-Guided 2-Stage Cluster Cropping (DMNet / ClusDet / UFPMP style).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops

from BaseModel.core import MODELS
from yolo.head import make_anchors
from VisDrone_yolov11.model import VisDroneYOLO11
from .model import _gpu_normalize_and_aug


def _extract_backbone_with_p2(backbone: nn.Module, x: torch.Tensor):
    """Run YOLOv11Backbone and also return stride-4 `feat2` [B, 64, H/4, W/4]."""
    x = backbone.stage0(x)
    x = backbone.stage1(x)
    feat2 = backbone.stage2(x)     # [B, 64, H/4, W/4]
    x = backbone.stage3(feat2)
    feat4 = backbone.stage4(x)     # [B, 128, H/8, W/8]
    x = backbone.stage5(feat4)
    feat6 = backbone.stage6(x)     # [B, 128, H/16, W/16]
    x = backbone.stage7(feat6)
    x = backbone.stage8(x)
    x = backbone.stage9(x)
    feat10 = backbone.stage10(x)   # [B, 256, H/32, W/32]
    return feat2, feat4, feat6, feat10


def _build_p3_fg_mask(
    gt_bboxes: torch.Tensor,
    mask_gt: torch.Tensor,
    h3: int,
    w3: int,
    img_size: Tuple[int, int],
    max_area_px: Optional[float] = None,
) -> torch.Tensor:
    """Rasterize GT boxes (optionally filtered by area <= max_area_px) onto P3 binary mask [B, 1, H3, W3]."""
    device = gt_bboxes.device
    img_h, img_w = float(img_size[0]), float(img_size[1])
    valid = mask_gt.squeeze(-1).bool()  # [B, M]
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


# ==============================================================================
# 1. QueryDetYOLO11 (Cascade Sparse Query-Guided P2 — QueryDet / CEASC paradigm)
# ==============================================================================
@MODELS.register_module(name="QueryDetYOLO11", force=True)
class QueryDetYOLO11(VisDroneYOLO11):
    """Sparse Query-Guided Stride-4 P2 Detector on YOLOv11n.

    - Predicts a coarse small-object query map on P3.
    - Selects Top-K P3 query locations (with 3x3 Peak NMS) -> gathers ONLY their 2x2 P2 cells
      (4*K sparse stride-4 anchors instead of dense H/4 * W/4).
    - Runs lightweight sparse P2 fusion + box/cls heads solely on those 4*K sparse vectors.
    """

    def __init__(
        self,
        backbone_size: int = 960,
        num_queries: int = 192,
        query_loss_weight: float = 0.5,
        small_area_thresh: float = 32.0 * 32.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.backbone_size = int(backbone_size)
        self.num_queries = max(1, int(num_queries))
        self.query_loss_weight = float(query_loss_weight)
        self.small_area_thresh = float(small_area_thresh)

        # Coarse small-object query predictor on P3 (64ch)
        self.query_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.query_head[-1].bias, -3.0)

        # Sparse P2 fusion + detection head operating ONLY on 4*K gathered vectors (1x1 Conv / MLP)
        self.p2_fuse = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.p2_cv2 = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 4 * self.net.head.reg_max),
        )
        self.p2_cv3 = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, self.num_classes),
        )
        nn.init.constant_(self.p2_cv2[-1].bias, 1.0)
        nn.init.constant_(self.p2_cv3[-1].bias, -6.0)

    def _maybe_resize(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            return F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False), (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def _forward_sparse_p2(self, x_lr: torch.Tensor):
        feat2, feat4, feat6, feat10 = _extract_backbone_with_p2(self.net.backbone, x_lr)
        p3, p4, p5 = self.net.neck(feat4, feat6, feat10)
        feats = [p3, p4, p5]
        bs, _, h3, w3 = p3.shape
        h2, w2 = int(feat2.shape[2]), int(feat2.shape[3])

        # 1. Coarse query map on P3
        q_logits = self.query_head(p3)  # [B, 1, H3, W3]
        q_prob = q_logits.sigmoid()
        is_peak = (q_prob == F.max_pool2d(q_prob, kernel_size=3, stride=1, padding=1)) & (q_prob > 0.0)
        peak_score = torch.where(is_peak, q_prob, q_prob * 0.05).flatten(1)
        k_eff = min(self.num_queries, h3 * w3)
        _, top_p3_idx = torch.topk(peak_score, k=k_eff, dim=1, sorted=False)  # [B, K]

        # 2. Map each selected P3 cell (gy, gx) -> its 2x2 P2 cells (4*K sparse locations)
        gy3 = top_p3_idx // w3  # [B, K]
        gx3 = top_p3_idx % w3   # [B, K]
        dy = torch.tensor([0, 0, 1, 1], device=x_lr.device).view(1, 1, 4)
        dx = torch.tensor([0, 1, 0, 1], device=x_lr.device).view(1, 1, 4)
        gy2 = (gy3.unsqueeze(-1) * 2 + dy).clamp(0, h2 - 1).reshape(bs, k_eff * 4)  # [B, 4K]
        gx2 = (gx3.unsqueeze(-1) * 2 + dx).clamp(0, w2 - 1).reshape(bs, k_eff * 4)  # [B, 4K]
        idx_p2 = gy2 * w2 + gx2  # [B, 4K]

        # Gather feat2 (64ch) and corresponding p3 (64ch) ONLY at sparse indices
        f2_flat = feat2.flatten(2)  # [B, 64, H2*W2]
        p3_flat = p3.flatten(2)     # [B, 64, H3*W3]
        f2_sel = torch.gather(f2_flat, 2, idx_p2.unsqueeze(1).expand(-1, 64, -1)).transpose(1, 2)  # [B, 4K, 64]
        p3_sel = torch.gather(p3_flat, 2, top_p3_idx.unsqueeze(1).expand(-1, 64, -1)).transpose(1, 2)  # [B, K, 64]
        p3_sel = p3_sel.repeat_interleave(4, dim=1)  # [B, 4K, 64]

        sparse_feat = self.p2_fuse(torch.cat([f2_sel, p3_sel], dim=-1))  # [B, 4K, 64]
        p2_boxes_raw = self.p2_cv2(sparse_feat).transpose(1, 2)          # [B, 4*reg_max, 4K]
        p2_scores_raw = self.p2_cv3(sparse_feat).transpose(1, 2)         # [B, C, 4K]

        # Standard P3/P4/P5 head
        boxes_p345 = torch.cat(
            [self.net.head.cv2[i](feats[i]).view(bs, 4 * self.net.head.reg_max, -1) for i in range(self.net.head.nl)],
            dim=-1,
        )
        scores_p345 = torch.cat(
            [self.net.head.cv3[i](feats[i]).view(bs, self.num_classes, -1) for i in range(self.net.head.nl)],
            dim=-1,
        )

        boxes_raw = torch.cat([boxes_p345, p2_boxes_raw], dim=-1)
        scores_raw = torch.cat([scores_p345, p2_scores_raw], dim=-1)

        # Build anchor points & strides (P3/P4/P5 + sparse P2 at stride=4)
        a_raw, s_raw = make_anchors(feats, self.net.head.stride, 0.5)
        ap_345 = (a_raw * s_raw).to(x_lr.device).unsqueeze(0).expand(bs, -1, -1)
        st_345 = s_raw.to(x_lr.device).unsqueeze(0).expand(bs, -1, -1)

        ap_p2 = torch.stack([(gx2.float() + 0.5) * 4.0, (gy2.float() + 0.5) * 4.0], dim=-1)  # [B, 4K, 2]
        st_p2 = torch.full((bs, k_eff * 4, 1), 4.0, device=x_lr.device, dtype=st_345.dtype)

        anchor_points = torch.cat([ap_345, ap_p2], dim=1)
        stride_tensor = torch.cat([st_345, st_p2], dim=1)

        pred_dist = self.net.head.dfl(boxes_raw).transpose(1, 2)
        lt, rb = pred_dist.chunk(2, dim=-1)
        decoded_xyxy = torch.cat([anchor_points - lt * stride_tensor, anchor_points + rb * stride_tensor], dim=-1)
        return feats, boxes_raw, scores_raw, decoded_xyxy, anchor_points, stride_tensor, q_logits

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs) -> Dict[str, torch.Tensor]:
        x_lr, lr_size = self._maybe_resize(_gpu_normalize_and_aug(inputs, is_train=True))
        feats, boxes_raw, scores_raw, decoded_xyxy, ap, st, q_logits = self._forward_sparse_p2(x_lr)

        loss_dict = self.criterion(
            preds={"boxes": boxes_raw, "scores": scores_raw, "feats": feats},
            targets=targets,
            decoded_bboxes=decoded_xyxy,
            anchor_points=ap,
            stride_tensor=st,
            img_size=lr_size,
        )
        if targets is not None and self.query_loss_weight > 0:
            gt_bboxes, _, mask_gt = self.criterion._prepare_targets(targets, lr_size, inputs.device)
            q_tgt = _build_p3_fg_mask(gt_bboxes, mask_gt, q_logits.shape[2], q_logits.shape[3], lr_size, max_area_px=self.small_area_thresh)
            pos_w = torch.tensor([4.0], device=inputs.device)
            loss_q = F.binary_cross_entropy_with_logits(q_logits.float(), q_tgt, pos_weight=pos_w)
            loss_dict["loss"] = loss_dict["loss"] + self.query_loss_weight * loss_q
            loss_dict["loss_query"] = loss_q
        return loss_dict

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        c_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        n_th = nms_threshold if nms_threshold is not None else self.nms_threshold
        m_det = max_det if max_det is not None else self.max_det

        was_training = self.training
        self.eval()
        with torch.no_grad():
            x_hr = _gpu_normalize_and_aug(inputs, is_train=False)
            bs, _, in_h, in_w = x_hr.shape
            x_lr, (lr_h, lr_w) = self._maybe_resize(x_hr)
            _, _, scores_raw, decoded_boxes, _, _, _ = self._forward_sparse_p2(x_lr)
            probs = scores_raw.sigmoid().transpose(1, 2)
        if was_training:
            self.train()

        sx, sy = float(in_w) / float(lr_w), float(in_h) / float(lr_h)
        results = []
        for b in range(bs):
            max_scores, labels = probs[b].max(dim=-1)
            valid = max_scores >= c_th
            if not valid.any():
                results.append({"boxes": torch.empty((0, 4), device=inputs.device), "scores": torch.empty((0,), device=inputs.device), "labels": torch.empty((0,), dtype=torch.long, device=inputs.device)})
                continue
            cb, cs, cl = decoded_boxes[b][valid], max_scores[valid], labels[valid]
            if len(cs) > 1000:
                idx = torch.topk(cs, 1000).indices
                cb, cs, cl = cb[idx], cs[idx], cl[idx]
            cb[:, [0, 2]] = (cb[:, [0, 2]] * sx).clamp(0.0, float(in_w))
            cb[:, [1, 3]] = (cb[:, [1, 3]] * sy).clamp(0.0, float(in_h))
            keep = torchvision.ops.batched_nms(cb, cs, cl, n_th)[:m_det]
            fb = cb[keep]
            if output_format == "normalized":
                fb[:, [0, 2]] /= float(in_w)
                fb[:, [1, 3]] /= float(in_h)
            results.append({"boxes": fb, "scores": cs[keep], "labels": cl[keep]})
        return results


# ==============================================================================
# 2. P2DenseYOLO11 (Dense High-Res Stride-4 P2 Head — TPH-YOLOv5 / Drone-YOLO)
# ==============================================================================
@MODELS.register_module(name="P2DenseYOLO11", force=True)
class P2DenseYOLO11(VisDroneYOLO11):
    """Dense Stride-4 P2 + P3 + P4 + P5 YOLOv11n (Dense High-Res Upper Bound)."""

    def __init__(self, backbone_size: int = 960, **kwargs: Any):
        super().__init__(**kwargs)
        self.backbone_size = int(backbone_size)
        self.p2_fuse = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.p2_cv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 4 * self.net.head.reg_max, kernel_size=1),
        )
        self.p2_cv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, self.num_classes, kernel_size=1),
        )
        nn.init.constant_(self.p2_cv2[-1].bias, 1.0)
        nn.init.constant_(self.p2_cv3[-1].bias, -6.0)
        self.register_buffer("strides_p2345", torch.tensor([4.0, 8.0, 16.0, 32.0]), persistent=False)

    def _maybe_resize(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            return F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False), (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def _forward_p2345(self, x_lr: torch.Tensor):
        feat2, feat4, feat6, feat10 = _extract_backbone_with_p2(self.net.backbone, x_lr)
        p3, p4, p5 = self.net.neck(feat4, feat6, feat10)
        p3_up = F.interpolate(p3, size=feat2.shape[-2:], mode="nearest")
        p2 = self.p2_fuse(torch.cat([feat2, p3_up], dim=1))
        feats4 = [p2, p3, p4, p5]
        bs = p2.shape[0]

        b_list = [self.p2_cv2(p2).view(bs, 4 * self.net.head.reg_max, -1)] + [
            self.net.head.cv2[i](feats4[i + 1]).view(bs, 4 * self.net.head.reg_max, -1) for i in range(self.net.head.nl)
        ]
        s_list = [self.p2_cv3(p2).view(bs, self.num_classes, -1)] + [
            self.net.head.cv3[i](feats4[i + 1]).view(bs, self.num_classes, -1) for i in range(self.net.head.nl)
        ]
        boxes_raw = torch.cat(b_list, dim=-1)
        scores_raw = torch.cat(s_list, dim=-1)

        a_raw, s_raw = make_anchors(feats4, self.strides_p2345, 0.5)
        ap = (a_raw * s_raw).to(x_lr.device)
        st = s_raw.to(x_lr.device)
        pred_dist = self.net.head.dfl(boxes_raw).transpose(1, 2)
        lt, rb = pred_dist.chunk(2, dim=-1)
        decoded_xyxy = torch.cat([ap.unsqueeze(0) - lt * st.unsqueeze(0), ap.unsqueeze(0) + rb * st.unsqueeze(0)], dim=-1)
        return feats4, boxes_raw, scores_raw, decoded_xyxy, ap, st

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs) -> Dict[str, torch.Tensor]:
        x_lr, lr_size = self._maybe_resize(_gpu_normalize_and_aug(inputs, is_train=True))
        feats4, boxes_raw, scores_raw, decoded_xyxy, ap, st = self._forward_p2345(x_lr)
        return self.criterion(
            preds={"boxes": boxes_raw, "scores": scores_raw, "feats": feats4},
            targets=targets,
            decoded_bboxes=decoded_xyxy,
            anchor_points=ap,
            stride_tensor=st,
            img_size=lr_size,
        )

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        c_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        n_th = nms_threshold if nms_threshold is not None else self.nms_threshold
        m_det = max_det if max_det is not None else self.max_det

        was_training = self.training
        self.eval()
        with torch.no_grad():
            x_hr = _gpu_normalize_and_aug(inputs, is_train=False)
            bs, _, in_h, in_w = x_hr.shape
            x_lr, (lr_h, lr_w) = self._maybe_resize(x_hr)
            _, _, scores_raw, decoded_boxes, _, _ = self._forward_p2345(x_lr)
            probs = scores_raw.sigmoid().transpose(1, 2)
        if was_training:
            self.train()

        sx, sy = float(in_w) / float(lr_w), float(in_h) / float(lr_h)
        results = []
        for b in range(bs):
            max_scores, labels = probs[b].max(dim=-1)
            valid = max_scores >= c_th
            if not valid.any():
                results.append({"boxes": torch.empty((0, 4), device=inputs.device), "scores": torch.empty((0,), device=inputs.device), "labels": torch.empty((0,), dtype=torch.long, device=inputs.device)})
                continue
            cb, cs, cl = decoded_boxes[b][valid], max_scores[valid], labels[valid]
            if len(cs) > 1000:
                idx = torch.topk(cs, 1000).indices
                cb, cs, cl = cb[idx], cs[idx], cl[idx]
            cb[:, [0, 2]] = (cb[:, [0, 2]] * sx).clamp(0.0, float(in_w))
            cb[:, [1, 3]] = (cb[:, [1, 3]] * sy).clamp(0.0, float(in_h))
            keep = torchvision.ops.batched_nms(cb, cs, cl, n_th)[:m_det]
            fb = cb[keep]
            if output_format == "normalized":
                fb[:, [0, 2]] /= float(in_w)
                fb[:, [1, 3]] /= float(in_h)
            results.append({"boxes": fb, "scores": cs[keep], "labels": cl[keep]})
        return results


# ==============================================================================
# 3. ClusterCropYOLO11 (Density-Guided 2-Stage Cluster Cropping — DMNet/ClusDet)
# ==============================================================================
@MODELS.register_module(name="ClusterCropYOLO11", force=True)
class ClusterCropYOLO11(VisDroneYOLO11):
    """Density-Guided 2-Stage Foreground Cluster Cropping on YOLOv11n (DMNet/UFPMP paradigm).

    - Train: Standard YOLOv11n @ `backbone_size` + lightweight 1-ch foreground density head on P3.
    - Inference: Pass-1 on full LR image -> find Top-M peak density clusters on HR image ->
      crop M cluster tiles -> Pass-2 batched inference -> merge with Pass-1 via batched_nms.
    """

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
            return F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False), (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs) -> Dict[str, torch.Tensor]:
        x_lr, lr_size = self._maybe_resize(_gpu_normalize_and_aug(inputs, is_train=True))
        feat4, feat6, feat10 = self.net.backbone(x_lr)
        p3, p4, p5 = self.net.neck(feat4, feat6, feat10)
        feats = [p3, p4, p5]
        preds = self.net.head(feats)
        a_raw, s_raw = make_anchors(feats, self.net.head.stride, 0.5)
        ap = (a_raw * s_raw).to(x_lr.device)
        st = s_raw.to(x_lr.device)
        pred_dist = self.net.head.dfl(preds["boxes"]).transpose(1, 2)
        lt, rb = pred_dist.chunk(2, dim=-1)
        decoded_xyxy = torch.cat([ap.unsqueeze(0) - lt * st.unsqueeze(0), ap.unsqueeze(0) + rb * st.unsqueeze(0)], dim=-1)
        loss_dict = self.criterion(
            preds=preds,
            targets=targets,
            decoded_bboxes=decoded_xyxy,
            anchor_points=ap,
            stride_tensor=st,
            img_size=lr_size,
        )

        if targets is not None and self.density_loss_weight > 0:
            d_logits = self.density_head(p3)
            gt_bboxes, _, mask_gt = self.criterion._prepare_targets(targets, lr_size, inputs.device)
            d_tgt = _build_p3_fg_mask(gt_bboxes, mask_gt, d_logits.shape[2], d_logits.shape[3], lr_size)
            loss_d = F.binary_cross_entropy_with_logits(d_logits.float(), d_tgt)
            loss_dict["loss"] = loss_dict["loss"] + self.density_loss_weight * loss_d
            loss_dict["loss_density"] = loss_d
        return loss_dict

    def _propose_clusters(self, density_map: torch.Tensor, in_h: int, in_w: int) -> List[Tuple[int, int, int, int]]:
        """Extract Top-M non-overlapping foreground cluster crops from a 2D density map [H3, W3]."""
        h3, w3 = int(density_map.shape[0]), int(density_map.shape[1])
        # Smooth density map with average pooling to locate dense foreground clusters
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
            # Suppress neighborhood so next cluster covers a distinct foreground region
            d_smooth[max(0, py - supp_ry) : min(h3, py + supp_ry + 1), max(0, px - supp_rx) : min(w3, px + supp_rx + 1)] = 0.0
        return clusters

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        c_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        n_th = nms_threshold if nms_threshold is not None else self.nms_threshold
        m_det = max_det if max_det is not None else self.max_det

        x_hr = _gpu_normalize_and_aug(inputs, is_train=False)
        bs, _, in_h, in_w = x_hr.shape
        x_lr, (lr_h, lr_w) = self._maybe_resize(x_hr)

        # Pass-1: Full LR image detections + density map
        with torch.no_grad():
            feat4, feat6, feat10 = self.net.backbone(x_lr)
            p3, _, _ = self.net.neck(feat4, feat6, feat10)
            density_maps = self.density_head(p3).sigmoid()[:, 0]  # [B, H3, W3]

        base_dets = super().predict(x_lr, conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, output_format="xyxy")
        sx, sy = float(in_w) / float(lr_w), float(in_h) / float(lr_h)

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(bs):
            all_boxes, all_scores, all_labels = [], [], []
            bd = base_dets[b]
            if len(bd["boxes"]) > 0:
                boxes = bd["boxes"].clone()
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy
                all_boxes.append(boxes)
                all_scores.append(bd["scores"])
                all_labels.append(bd["labels"])

            # Pass-2: Batched inference on Top-M density-guided HR cluster crops
            clusters = self._propose_clusters(density_maps[b], in_h, in_w)
            if clusters:
                crops = []
                for x1, y1, x2, y2 in clusters:
                    crop = x_hr[b : b + 1, :, y1:y2, x1:x2]
                    crop = F.interpolate(crop, size=(self.cluster_infer_size, self.cluster_infer_size), mode="bilinear", align_corners=False)
                    crops.append(crop)
                crop_dets = super().predict(
                    torch.cat(crops, dim=0), conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, output_format="xyxy"
                )
                for (x1, y1, x2, y2), cd in zip(clusters, crop_dets):
                    if len(cd["boxes"]) == 0:
                        continue
                    boxes = cd["boxes"].clone()
                    boxes[:, [0, 2]] = boxes[:, [0, 2]] * (float(x2 - x1) / float(self.cluster_infer_size)) + float(x1)
                    boxes[:, [1, 3]] = boxes[:, [1, 3]] * (float(y2 - y1) / float(self.cluster_infer_size)) + float(y1)
                    all_boxes.append(boxes)
                    all_scores.append(cd["scores"])
                    all_labels.append(cd["labels"])

            if not all_boxes:
                results.append({"boxes": torch.empty((0, 4), device=inputs.device), "scores": torch.empty((0,), device=inputs.device), "labels": torch.empty((0,), dtype=torch.long, device=inputs.device)})
                continue

            cat_b = torch.cat(all_boxes, dim=0)
            cat_s = torch.cat(all_scores, dim=0)
            cat_l = torch.cat(all_labels, dim=0)
            cat_b[:, [0, 2]] = cat_b[:, [0, 2]].clamp(0.0, float(in_w))
            cat_b[:, [1, 3]] = cat_b[:, [1, 3]].clamp(0.0, float(in_h))
            keep = torchvision.ops.batched_nms(cat_b, cat_s, cat_l, n_th)[:m_det]
            fb = cat_b[keep]
            if output_format == "normalized":
                fb[:, [0, 2]] /= float(in_w)
                fb[:, [1, 3]] /= float(in_h)
            results.append({"boxes": fb, "scores": cat_s[keep], "labels": cat_l[keep]})
        return results
