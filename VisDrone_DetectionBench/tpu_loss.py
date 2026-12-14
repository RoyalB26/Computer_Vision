"""Static-shape, XLA/TPU-optimized losses for VisDrone_DetectionBench (Baseline & Proposed).

Key TPU/XLA optimizations:
  1. 100% static tensor shapes (fixed `max_gt`, zero boolean indexing like `x[mask]`).
  2. Zero `.item()` calls and zero data-dependent Python `if` branches (no CPU-TPU sync).
  3. Fully vectorized Task-Aligned Assigner + CIoU + DFL + BCE matching DetectionBench gains
     (`box=7.5`, `cls=0.5`, `dfl=1.5`).
  4. Static-shape masked `TPUSlotGuidanceLoss` and `TPUPatchGuidanceLoss` for Proposed.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def box_ciou_static(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise CIoU between xyxy boxes b1 and b2 of identical shape (..., 4)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = b1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = b2.unbind(-1)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    w1 = (b1_x2 - b1_x1).clamp(min=eps)
    h1 = (b1_y2 - b1_y1).clamp(min=eps)
    w2 = (b2_x2 - b2_x1).clamp(min=eps)
    h2 = (b2_y2 - b2_y1).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw * cw + ch * ch + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) * 0.25

    v = (4.0 / (math.pi ** 2)) * ((torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2)
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))
    return iou - (rho2 / c2 + v * alpha)


class TPUBenchTaskAlignedAssigner(nn.Module):
    """Fully vectorized, static-shape Task-Aligned Assigner for PyTorch/XLA (TPU)."""

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
    ):
        super().__init__()
        self.topk = int(topk)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape vectorized assignment.

        Args:
            pred_scores: (B, N, C) sigmoid probabilities
            pred_bboxes: (B, N, 4) decoded xyxy boxes in pixels
            anchor_points: (N, 2) anchor center coordinates in pixels
            gt_labels: (B, M, 1) int64
            gt_bboxes: (B, M, 4) padded GT xyxy boxes in pixels
            mask_gt: (B, M, 1) float32 (1.0 valid, 0.0 pad)
        """
        bs, n_anchors, _ = pred_scores.shape
        n_max_boxes = gt_bboxes.shape[1]
        device = pred_scores.device

        # 1. Anchors inside GT boxes: (B, M, N)
        lt = anchor_points[None, None, :, :] - gt_bboxes[:, :, None, :2]
        rb = gt_bboxes[:, :, None, 2:] - anchor_points[None, None, :, :]
        bbox_deltas = torch.cat((lt, rb), dim=-1)
        mask_in_gts = (bbox_deltas.amin(dim=-1) > 1e-9) & (mask_gt.squeeze(-1).unsqueeze(-1) > 0.5)

        # 2. Pairwise IoU (B, M, N)
        gt_exp = gt_bboxes.unsqueeze(2)  # (B, M, 1, 4)
        pd_exp = pred_bboxes.unsqueeze(1)  # (B, 1, N, 4)
        inter_w = (torch.minimum(gt_exp[..., 2], pd_exp[..., 2]) - torch.maximum(gt_exp[..., 0], pd_exp[..., 0])).clamp(min=0.0)
        inter_h = (torch.minimum(gt_exp[..., 3], pd_exp[..., 3]) - torch.maximum(gt_exp[..., 1], pd_exp[..., 1])).clamp(min=0.0)
        inter = inter_w * inter_h
        area_gt = ((gt_exp[..., 2] - gt_exp[..., 0]).clamp(min=0.0) * (gt_exp[..., 3] - gt_exp[..., 1]).clamp(min=0.0))
        area_pd = ((pd_exp[..., 2] - pd_exp[..., 0]).clamp(min=0.0) * (pd_exp[..., 3] - pd_exp[..., 1]).clamp(min=0.0))
        overlaps = inter / (area_gt + area_pd - inter + self.eps)

        # 3. Class score per (B, M, N) via gather (static shape, no fancy indexing)
        cls_idx = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)  # (B, M)
        ps_t = pred_scores.transpose(1, 2)  # (B, C, N)
        bbox_scores = torch.gather(ps_t, dim=1, index=cls_idx.unsqueeze(-1).expand(-1, -1, n_anchors))  # (B, M, N)

        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        align_metric = align_metric * mask_in_gts.float()

        # 4. Top-K candidates per GT
        k = min(self.topk, n_anchors)
        topk_metrics, topk_idxs = torch.topk(align_metric, k=k, dim=-1, largest=True)
        topk_mask = (topk_metrics.amax(dim=-1, keepdim=True) > self.eps).expand_as(topk_idxs)
        is_in_topk = torch.zeros((bs, n_max_boxes, n_anchors), dtype=torch.float32, device=device)
        is_in_topk.scatter_add_(2, topk_idxs, topk_mask.float())
        mask_pos = (is_in_topk > 0.5) & mask_in_gts

        # 5. Resolve conflicts: if an anchor matches >1 GT, pick highest IoU GT
        fg_mask_bool = mask_pos.any(dim=1)  # (B, N)
        overlaps_pos = overlaps * mask_pos.float()
        target_gt_idx = overlaps_pos.argmax(dim=1)  # (B, N)

        # 6. Gather target boxes & soft alignment target scores
        idx_box = target_gt_idx.unsqueeze(-1).expand(-1, -1, 4)
        target_bboxes = torch.gather(gt_bboxes, dim=1, index=idx_box)  # (B, N, 4)

        target_labels = torch.gather(cls_idx, dim=1, index=target_gt_idx)  # (B, N)
        target_one_hot = F.one_hot(target_labels, num_classes=self.num_classes).float()  # (B, N, C)

        align_pos = align_metric * mask_pos.float()
        max_align_per_gt = align_pos.amax(dim=-1, keepdim=True)  # (B, M, 1)
        max_iou_per_gt = overlaps_pos.amax(dim=-1, keepdim=True)  # (B, M, 1)
        norm_align = align_pos * max_iou_per_gt / (max_align_per_gt + self.eps)
        norm_align_per_anchor = norm_align.amax(dim=1, keepdim=False)  # (B, N)

        fg_mask = fg_mask_bool.float()
        target_scores = target_one_hot * norm_align_per_anchor.unsqueeze(-1) * fg_mask.unsqueeze(-1)
        return target_bboxes, target_scores, fg_mask


class TPUBenchDetectionLoss(nn.Module):
    """Static-shape CIoU + DFL + BCE detection loss matching Ultralytics v8DetectionLoss."""

    def __init__(
        self,
        num_classes: int = 10,
        reg_max: int = 16,
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.dfl_weight = float(dfl_weight)
        self.assigner = TPUBenchTaskAlignedAssigner(topk=10, num_classes=num_classes)
        self.register_buffer("proj", torch.arange(reg_max, dtype=torch.float32), persistent=False)

    def _df_loss_static(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Static-shape Distribution Focal Loss on (B, N, 4, reg_max) and target (B, N, 4)."""
        t = target.clamp(0.0, float(self.reg_max - 1) - 0.01)
        tl = t.long()
        tr = tl + 1
        wl = tr.float() - t
        wr = 1.0 - wl

        log_p = F.log_softmax(pred_dist, dim=-1)  # (B, N, 4, reg_max)
        nll_l = -torch.gather(log_p, dim=-1, index=tl.unsqueeze(-1)).squeeze(-1)
        nll_r = -torch.gather(log_p, dim=-1, index=tr.unsqueeze(-1)).squeeze(-1)
        return (nll_l * wl + nll_r * wr).mean(dim=-1)  # (B, N)

    def forward(
        self,
        boxes_raw: torch.Tensor,
        scores_raw: torch.Tensor,
        anchor_points: torch.Tensor,
        stride_tensor: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute static-shape detection losses.

        Args:
            boxes_raw: (B, 4*reg_max, N)
            scores_raw: (B, C, N)
            anchor_points: (N, 2) pixel coordinates
            stride_tensor: (N, 1) stride per anchor
            gt_bboxes: (B, M, 4) pixel xyxy
            gt_labels: (B, M, 1) int64
            mask_gt: (B, M, 1) float32
        """
        bs = boxes_raw.shape[0]
        pred_distri = boxes_raw.permute(0, 2, 1).float()  # (B, N, 4*reg_max)
        pred_scores = scores_raw.permute(0, 2, 1).float()  # (B, N, C)
        n_anchors = pred_distri.shape[1]

        # Decode DFL distribution -> xyxy pixels
        dist_4 = pred_distri.view(bs, n_anchors, 4, self.reg_max)
        proj = self.proj.to(device=dist_4.device, dtype=dist_4.dtype)
        pred_ltrb = dist_4.softmax(dim=-1).matmul(proj)  # (B, N, 4) in stride units
        lt, rb = pred_ltrb.chunk(2, dim=-1)
        ap = anchor_points.unsqueeze(0).float()
        st = stride_tensor.unsqueeze(0).float()
        pred_bboxes_px = torch.cat((ap - lt * st, ap + rb * st), dim=-1)

        # Static-shape assignment
        target_bboxes_px, target_scores, fg_mask = self.assigner(
            pred_scores.detach().sigmoid(),
            pred_bboxes_px.detach(),
            anchor_points.float(),
            gt_labels,
            gt_bboxes.float(),
            mask_gt.float(),
        )

        target_scores_sum = target_scores.sum().clamp(min=1.0)

        # 1. Classification BCE loss
        loss_cls = F.binary_cross_entropy_with_logits(pred_scores, target_scores, reduction="sum") / target_scores_sum

        # 2. Masked CIoU Box Loss (zero boolean indexing!)
        weight = target_scores.sum(dim=-1) * fg_mask  # (B, N)
        ciou = box_ciou_static(pred_bboxes_px / st, target_bboxes_px / st)  # (B, N)
        loss_box = ((1.0 - ciou) * weight).sum() / target_scores_sum

        # 3. Masked DFL Loss (zero boolean indexing!)
        target_lt = (ap - target_bboxes_px[..., :2]) / st
        target_rb = (target_bboxes_px[..., 2:] - ap) / st
        target_ltrb = torch.cat((target_lt, target_rb), dim=-1)
        dfl_per_anchor = self._df_loss_static(dist_4, target_ltrb)  # (B, N)
        loss_dfl = (dfl_per_anchor * weight).sum() / target_scores_sum

        total_loss = (
            self.box_weight * loss_box
            + self.cls_weight * loss_cls
            + self.dfl_weight * loss_dfl
        ) * float(bs)

        return {
            "loss": total_loss,
            "loss_box": (self.box_weight * loss_box).detach(),
            "loss_cls": (self.cls_weight * loss_cls).detach(),
            "loss_dfl": (self.dfl_weight * loss_dfl).detach(),
        }


class TPUSlotGuidanceLoss(nn.Module):
    """100% static-shape masked SlotGuidanceLoss (zero boolean indexing, zero bincount)."""

    def __init__(
        self,
        num_classes: int = 10,
        fg_weight: float = 0.7,
        bg_weight: float = 0.3,
        cls_weight: float = 0.8,
        ortho_weight: float = 0.1,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.fg_weight = float(fg_weight)
        self.bg_weight = float(bg_weight)
        self.cls_weight = float(cls_weight)
        self.ortho_weight = float(ortho_weight)

    def _build_gt_masks_static(
        self,
        resolutions: List[Tuple[int, int]],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = gt_bboxes.device
        img_h, img_w = float(img_size[0]), float(img_size[1])
        valid = mask_gt.squeeze(-1) > 0.5  # (B, M)
        lbls = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)  # (B, M)

        fg_list: List[torch.Tensor] = []
        cls_list: List[torch.Tensor] = []
        for h, w in resolutions:
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (img_h / float(h))
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (img_w / float(w))
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            gx_f = gx.reshape(1, 1, -1)
            gy_f = gy.reshape(1, 1, -1)

            x1, y1, x2, y2 = gt_bboxes[:, :, 0:1], gt_bboxes[:, :, 1:2], gt_bboxes[:, :, 2:3], gt_bboxes[:, :, 3:4]
            areas = (x2 - x1).clamp(min=1.0) * (y2 - y1).clamp(min=1.0)
            in_box = valid.unsqueeze(-1) & (gx_f >= x1) & (gx_f <= x2) & (gy_f >= y1) & (gy_f <= y2)
            cost = torch.where(in_box, areas.expand_as(in_box), torch.full_like(in_box, 1e12, dtype=torch.float32))
            min_area, min_idx = cost.min(dim=1)
            is_fg = (min_area < 1e11).float()
            cls_t = torch.gather(lbls, dim=1, index=min_idx)
            cls_t = torch.where(min_area < 1e11, cls_t, torch.full_like(cls_t, self.num_classes))
            fg_list.append(is_fg)
            cls_list.append(cls_t)

        return torch.cat(fg_list, dim=1), torch.cat(cls_list, dim=1)

    def forward(
        self,
        slot_info: Dict[str, Any],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        dots = slot_info["dots"].float()            # (B, C+1, N)
        attn_ori = slot_info["attn_ori"].float()    # (B, C+1, N)
        obj_queries = slot_info["obj_queries"].float()
        device = dots.device

        fg_mask, cls_target = self._build_gt_masks_static(
            slot_info["resolutions"], gt_bboxes.float(), gt_labels, mask_gt.float(), img_size
        )
        bg_mask = 1.0 - fg_mask

        p_bg = attn_ori[:, -1, :].clamp(1e-6, 1.0 - 1e-6)
        p_fg = (1.0 - p_bg).clamp(1e-6, 1.0 - 1e-6)

        loss_fg = (-torch.log(p_fg) * fg_mask).sum() / fg_mask.sum().clamp(min=1.0)
        loss_bg = (-torch.log(p_bg) * bg_mask).sum() / bg_mask.sum().clamp(min=1.0)
        loss_fgbg = self.fg_weight * loss_fg + self.bg_weight * loss_bg

        ce_all = F.cross_entropy(dots, cls_target, reduction="none")  # (B, N)
        loss_cls = (ce_all * fg_mask).sum() / fg_mask.sum().clamp(min=1.0)

        q_norm = F.normalize(obj_queries[0], dim=-1)
        gram = q_norm @ q_norm.t()
        eye = torch.eye(gram.shape[0], device=device)
        loss_ortho = ((gram - eye) ** 2).mean()

        loss_slot = loss_fgbg + self.cls_weight * loss_cls + self.ortho_weight * loss_ortho
        return {
            "loss_slot": loss_slot,
            "loss_slot_fgbg": loss_fgbg.detach(),
            "loss_slot_cls": loss_cls.detach(),
            "loss_slot_ortho": loss_ortho.detach(),
        }


class TPUPatchGuidanceLoss(nn.Module):
    """100% static-shape masked patch offset/scale/cls loss for DeformableHRPatchSampler."""

    def __init__(self, num_classes: int = 10, reach_cells: float = 2.5, scale_padding: float = 1.35):
        super().__init__()
        self.num_classes = int(num_classes)
        self.reach_cells = float(reach_cells)
        self.scale_padding = float(scale_padding)

    def forward(
        self,
        sampler: nn.Module,
        patch_info: Dict[str, Any],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        ref_xy = patch_info["ref_xy"].float()
        centers_xy = patch_info["centers_xy"].float()
        radii_xy = patch_info["radii_xy"].float()
        h3, w3 = patch_info["grid_hw"]
        bs = ref_xy.shape[0]

        img_h, img_w = float(img_size[0]), float(img_size[1])
        valid = mask_gt.squeeze(-1) > 0.5
        lbls = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)

        gb = gt_bboxes.float()
        gt_cx_n = (0.5 * (gb[:, :, 0] + gb[:, :, 2]) / max(img_w, 1.0)).clamp(0.0, 1.0)
        gt_cy_n = (0.5 * (gb[:, :, 1] + gb[:, :, 3]) / max(img_h, 1.0)).clamp(0.0, 1.0)
        gt_w_n = ((gb[:, :, 2] - gb[:, :, 0]) / max(img_w, 1.0)).clamp(min=1e-4, max=1.0)
        gt_h_n = ((gb[:, :, 3] - gb[:, :, 1]) / max(img_h, 1.0)).clamp(min=1e-4, max=1.0)

        gt_xy = torch.stack([gt_cx_n * 2.0 - 1.0, gt_cy_n * 2.0 - 1.0], dim=-1)
        gt_wh = torch.stack([gt_w_n, gt_h_n], dim=-1)

        dx_c = (ref_xy[:, :, None, 0] - gt_xy[:, None, :, 0]) * (w3 * 0.5)
        dy_c = (ref_xy[:, :, None, 1] - gt_xy[:, None, :, 1]) * (h3 * 0.5)
        dist_cells = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-8)

        cw_flat = sampler.class_weights.view(self.num_classes)
        gt_sqrt_w = torch.sqrt(cw_flat[lbls].clamp(min=0.1))
        is_small_gt = (gt_w_n * gt_h_n) < ((32.0 / 1280.0) ** 2)
        small_boost = torch.where(is_small_gt, torch.full_like(gt_sqrt_w, 1.3), torch.ones_like(gt_sqrt_w))
        d_eff = dist_cells / (gt_sqrt_w * small_boost).clamp(min=0.1)[:, None, :]

        in_reach = valid[:, None, :] & (dist_cells <= self.reach_cells)
        best_d, best_m = d_eff.masked_fill(~in_reach, 1e9).min(dim=-1)
        matched_f = (best_d < 1e8).float()  # (B, K)

        m_idx2 = best_m.unsqueeze(-1).expand(-1, -1, 2)
        tgt_xy = torch.gather(gt_xy, dim=1, index=m_idx2)
        tgt_wh = torch.gather(gt_wh, dim=1, index=m_idx2)
        tgt_w = torch.gather(gt_sqrt_w, dim=1, index=best_m)

        max_dx = (2.0 * sampler.max_offset_cells) / float(w3)
        max_dy = (2.0 * sampler.max_offset_cells) / float(h3)
        tgt_dx = (tgt_xy[..., 0] - ref_xy[..., 0]).clamp(-max_dx, max_dx)
        tgt_dy = (tgt_xy[..., 1] - ref_xy[..., 1]).clamp(-max_dy, max_dy)
        pred_dx = centers_xy[..., 0] - ref_xy[..., 0]
        pred_dy = centers_xy[..., 1] - ref_xy[..., 1]

        err_off_x = F.smooth_l1_loss(pred_dx * (w3 * 0.5), tgt_dx * (w3 * 0.5), reduction="none", beta=0.5)
        err_off_y = F.smooth_l1_loss(pred_dy * (h3 * 0.5), tgt_dy * (h3 * 0.5), reduction="none", beta=0.5)
        per_pt_off = 0.5 * (err_off_x + err_off_y)

        pred_sc = radii_xy / max(sampler.base_patch_radius, 1e-6)
        tgt_sc = (tgt_wh * self.scale_padding / max(sampler.base_patch_radius, 1e-6)).clamp(0.6, 1.4)
        per_pt_sc = F.smooth_l1_loss(pred_sc, tgt_sc, reduction="none", beta=0.25).mean(dim=-1)

        w_m = tgt_w * matched_f
        w_sum = w_m.sum().clamp(min=1e-6)
        loss_off = (per_pt_off * w_m).sum() / w_sum
        loss_sc = (per_pt_sc * w_m).sum() / w_sum
        loss_patch = loss_off + 0.5 * loss_sc

        out = {
            "loss_patch": loss_patch,
            "loss_patch_offset": loss_off.detach(),
            "loss_patch_scale": loss_sc.detach(),
        }
        if "patch_cls_logits" in patch_info:
            p_logits = patch_info["patch_cls_logits"].float()
            tgt_cls = torch.gather(lbls, dim=1, index=best_m)
            ce_pt = F.cross_entropy(p_logits.reshape(-1, self.num_classes), tgt_cls.reshape(-1), reduction="none").view(bs, -1)
            out["loss_patch_cls"] = (ce_pt * w_m).sum() / w_sum
        return out
