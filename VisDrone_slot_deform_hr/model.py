"""Three paper-benchmark models registered in BaseModel MODELS:

1. `SlotDeformHRYOLO11`: Proposed condensed model (LR Backbone+Neck -> Semantic Slot Guidance
   -> Deformable HR Micro-Patch Sampling -> Controlled P3 Fusion -> Head).
2. `BaselineYOLO11`: Clean YOLOv11 baseline (no Slot, no Patch; supports optional resize to `backbone_size`).
3. `SAHIYOLO11`: Standard YOLOv11 with built-in SAHI Sliced High-Res Inference (overlapping tiles + full pass + NMS).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torchvision.ops

from BaseModel.core import MODELS
from yolo.head import dist2bbox, make_anchors
from VisDrone_yolov11.model import VisDroneYOLO11
from .slot_guidance import SlotGuidanceLoss, SlotGuidanceModule
from .deformable_sampler import DeformableHRPatchSampler


def _gpu_normalize_and_aug(inputs: torch.Tensor, is_train: bool) -> torch.Tensor:
    """Convert uint8 CHW batch to float32 [0, 1] on GPU + ultra-fast batched photometric jitter."""
    x = inputs.float().div_(255.0) if inputs.dtype == torch.uint8 else inputs
    if is_train and x.shape[0] > 0:
        bs = x.shape[0]
        # Per-image brightness/contrast & channel gain jitter on GPU (<0.2ms)
        gain = torch.empty((bs, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.85, 1.15)
        bias = torch.empty((bs, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.06, 0.06)
        x = (x * gain + bias).clamp_(0.0, 1.0)
    return x


@MODELS.register_module(name="BaselineYOLO11", force=True)
class BaselineYOLO11(VisDroneYOLO11):
    """Clean YOLOv11 baseline supporting optional on-GPU resize to `backbone_size`."""

    def __init__(self, backbone_size: int = 0, **kwargs: Any):
        super().__init__(**kwargs)
        self.backbone_size = int(backbone_size)

    def _maybe_resize(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = int(inputs.shape[2]), int(inputs.shape[3])
        if self.backbone_size > 0 and (h != self.backbone_size or w != self.backbone_size):
            x = F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False)
            return x, (self.backbone_size, self.backbone_size)
        return inputs, (h, w)

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs):
        x, _ = self._maybe_resize(_gpu_normalize_and_aug(inputs, is_train=True))
        return super().forward_train(x, targets=targets, **kwargs)

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs):
        return super().forward_train(_gpu_normalize_and_aug(inputs, is_train=True), targets=targets, **kwargs)

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        inputs = _gpu_normalize_and_aug(inputs, is_train=False)
        inputs = _gpu_normalize_and_aug(inputs, is_train=False)
        in_h, in_w = int(inputs.shape[2]), int(inputs.shape[3])
        x, (lr_h, lr_w) = self._maybe_resize(inputs)
        dets = super().predict(
            x,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            max_det=max_det,
            output_format="xyxy",
            **kwargs,
        )
        sx, sy = float(in_w) / float(lr_w), float(in_h) / float(lr_h)
        for d in dets:
            if len(d["boxes"]) > 0:
                d["boxes"][:, [0, 2]] = (d["boxes"][:, [0, 2]] * sx).clamp(0.0, float(in_w))
                d["boxes"][:, [1, 3]] = (d["boxes"][:, [1, 3]] * sy).clamp(0.0, float(in_h))
                if output_format == "normalized":
                    d["boxes"][:, [0, 2]] /= float(in_w)
                    d["boxes"][:, [1, 3]] /= float(in_h)
        return dets


@MODELS.register_module(name="SAHIYOLO11", force=True)
class SAHIYOLO11(VisDroneYOLO11):
    """YOLOv11 with built-in SAHI (Slicing Aided Hyper Inference) for High-Res comparison."""

    def __init__(
        self,
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_height_ratio: float = 0.2,
        overlap_width_ratio: float = 0.2,
        perform_standard_pred: bool = True,
        postprocess_iou_threshold: float = 0.5,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.slice_height = int(slice_height)
        self.slice_width = int(slice_width)
        self.overlap_height_ratio = float(overlap_height_ratio)
        self.overlap_width_ratio = float(overlap_width_ratio)
        self.perform_standard_pred = bool(perform_standard_pred)
        self.postprocess_iou_threshold = float(postprocess_iou_threshold)

    def _compute_slices(self, img_h: int, img_w: int) -> List[Tuple[int, int, int, int]]:
        sh = min(self.slice_height, img_h)
        sw = min(self.slice_width, img_w)
        step_y = max(1, int(sh * (1.0 - self.overlap_height_ratio)))
        step_x = max(1, int(sw * (1.0 - self.overlap_width_ratio)))

        ys = list(range(0, max(1, img_h - sh + 1), step_y))
        if not ys or ys[-1] + sh < img_h:
            ys.append(max(0, img_h - sh))
        xs = list(range(0, max(1, img_w - sw + 1), step_x))
        if not xs or xs[-1] + sw < img_w:
            xs.append(max(0, img_w - sw))

        return [(x, y, min(x + sw, img_w), min(y + sh, img_h)) for y in ys for x in xs]

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs):
        return super().forward_train(_gpu_normalize_and_aug(inputs, is_train=True), targets=targets, **kwargs)

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        **kwargs,
    ) -> List[Dict[str, torch.Tensor]]:
        inputs = _gpu_normalize_and_aug(inputs, is_train=False)
        c_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        n_th = nms_threshold if nms_threshold is not None else self.postprocess_iou_threshold
        m_det = max_det if max_det is not None else self.max_det

        bs, _, in_h, in_w = inputs.shape
        slices = self._compute_slices(in_h, in_w)
        results: List[Dict[str, torch.Tensor]] = []

        for b in range(bs):
            img_b = inputs[b : b + 1]
            all_boxes: List[torch.Tensor] = []
            all_scores: List[torch.Tensor] = []
            all_labels: List[torch.Tensor] = []

            # 1. Batched tile inference across all overlapping slices
            tile_tensors = []
            for x1, y1, x2, y2 in slices:
                crop = img_b[:, :, y1:y2, x1:x2]
                if crop.shape[2] != self.slice_height or crop.shape[3] != self.slice_width:
                    crop = F.interpolate(crop, size=(self.slice_height, self.slice_width), mode="bilinear", align_corners=False)
                tile_tensors.append(crop)

            tile_batch = torch.cat(tile_tensors, dim=0)
            tile_dets = super().predict(
                tile_batch, conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, output_format="xyxy"
            )
            for (x1, y1, x2, y2), td in zip(slices, tile_dets):
                if len(td["boxes"]) == 0:
                    continue
                boxes = td["boxes"].clone()
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * (float(x2 - x1) / float(self.slice_width)) + float(x1)
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * (float(y2 - y1) / float(self.slice_height)) + float(y1)
                all_boxes.append(boxes)
                all_scores.append(td["scores"])
                all_labels.append(td["labels"])

            # 2. Optional full-image pass resized to slice size (catches large objects split by tiles)
            if self.perform_standard_pred:
                full_lr = F.interpolate(img_b, size=(self.slice_height, self.slice_width), mode="bilinear", align_corners=False)
                fd = super().predict(
                    full_lr, conf_threshold=c_th, nms_threshold=n_th, max_det=m_det, output_format="xyxy"
                )[0]
                if len(fd["boxes"]) > 0:
                    boxes = fd["boxes"].clone()
                    boxes[:, [0, 2]] *= float(in_w) / float(self.slice_width)
                    boxes[:, [1, 3]] *= float(in_h) / float(self.slice_height)
                    all_boxes.append(boxes)
                    all_scores.append(fd["scores"])
                    all_labels.append(fd["labels"])

            if not all_boxes:
                results.append({
                    "boxes": torch.empty((0, 4), device=inputs.device),
                    "scores": torch.empty((0,), device=inputs.device),
                    "labels": torch.empty((0,), dtype=torch.long, device=inputs.device),
                })
                continue

            cat_boxes = torch.cat(all_boxes, dim=0)
            cat_scores = torch.cat(all_scores, dim=0)
            cat_labels = torch.cat(all_labels, dim=0)
            cat_boxes[:, [0, 2]] = cat_boxes[:, [0, 2]].clamp(0.0, float(in_w))
            cat_boxes[:, [1, 3]] = cat_boxes[:, [1, 3]].clamp(0.0, float(in_h))

            keep = torchvision.ops.batched_nms(cat_boxes, cat_scores, cat_labels, n_th)[:m_det]
            fb = cat_boxes[keep]
            if output_format == "normalized":
                fb[:, [0, 2]] /= float(in_w)
                fb[:, [1, 3]] /= float(in_h)
            results.append({"boxes": fb, "scores": cat_scores[keep], "labels": cat_labels[keep]})

        return results


@MODELS.register_module(name="SlotDeformHRYOLO11", force=True)
class SlotDeformHRYOLO11(VisDroneYOLO11):
    """Condensed Paper Architecture: Slot-Guided Deformable High-Res Micro-Patch Sampling."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: Optional[Union[str, Path]] = None,
        backbone_size: int = 960,
        # Slot Guidance hyperparameters
        slot_dim: int = 64,
        num_prototypes: Union[int, List[int], Tuple[int, ...]] = (2, 2, 2, 1, 2, 3, 3, 3, 2, 2),
        num_iters: int = 1,
        use_cosine_attn: bool = True,
        slot_dropout: float = 0.1,
        slot_loss_weight: float = 0.3,
        # Deformable HR Sampler hyperparameters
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
        super().__init__(num_classes=num_classes, pretrained=pretrained, **kwargs)
        self.backbone_size = int(backbone_size)
        self.slot_loss_weight = float(slot_loss_weight)
        self.patch_loss_weight = float(patch_loss_weight)
        self.patch_cls_loss_weight = float(patch_cls_loss_weight)

        self.slot_guidance = SlotGuidanceModule(
            in_channels=(64, 128, 256),
            slot_dim=slot_dim,
            num_classes=num_classes,
            num_prototypes=num_prototypes,
            num_iters=num_iters,
            use_cosine_attn=use_cosine_attn,
            slot_dropout=slot_dropout,
        )
        self.slot_criterion = SlotGuidanceLoss(num_classes=num_classes)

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
            x_lr = F.interpolate(inputs, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False)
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
        feat4, feat6, feat10 = self.net.backbone(x_lr)
        p3, p4, p5 = self.net.neck(feat4, feat6, feat10)
        box_feats = [p3, p4, p5]
        cls_feats = [p3, p4, p5]

        # 1. Semantic Slot Guidance
        slot_info = self.slot_guidance([p3, p4, p5])

        # 2. Deformable High-Res Micro-Patch Sampling & Controlled Fusion into P3
        if use_patch:
            conf_map = None
            if guidance_mode == "conf":
                with torch.no_grad():
                    conf_map = self.net.head.cv3[0](cls_feats[0]).sigmoid()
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
            [self.net.head.cv2[i](box_feats[i]).view(bs, 4 * self.net.head.reg_max, -1) for i in range(self.net.head.nl)],
            dim=-1,
        )
        scores_raw = torch.cat(
            [self.net.head.cv3[i](cls_feats[i]).view(bs, self.num_classes, -1) for i in range(self.net.head.nl)],
            dim=-1,
        )
        return box_feats, boxes_raw, scores_raw, slot_info, lr_size

    def _decode_boxes(self, feats: List[torch.Tensor], boxes_raw: torch.Tensor):
        a_raw, s_raw = make_anchors(feats, self.net.head.stride, 0.5)
        anchors_p = (a_raw * s_raw).to(boxes_raw.device)
        strides_p = s_raw.to(boxes_raw.device)
        pred_dist = self.net.head.dfl(boxes_raw).transpose(1, 2)
        lt, rb = pred_dist.chunk(2, dim=-1)
        ap = anchors_p.unsqueeze(0)
        st = strides_p.unsqueeze(0)
        decoded_xyxy = torch.cat([ap - lt * st, ap + rb * st], dim=-1)
        return decoded_xyxy, anchors_p, strides_p

    def forward_train(self, inputs: torch.Tensor, targets=None, **kwargs) -> Dict[str, torch.Tensor]:
        inputs = _gpu_normalize_and_aug(inputs, is_train=True)
        feats, boxes_raw, scores_raw, slot_info, lr_size = self.forward_features_and_head(inputs)
        decoded_xyxy, anchor_points, stride_tensor = self._decode_boxes(feats, boxes_raw)

        loss_dict = self.criterion(
            preds={"boxes": boxes_raw, "scores": scores_raw, "feats": feats},
            targets=targets,
            decoded_bboxes=decoded_xyxy,
            anchor_points=anchor_points,
            stride_tensor=stride_tensor,
            img_size=lr_size,
        )

        if targets is not None:
            gt_bboxes, gt_labels, mask_gt = self.criterion._prepare_targets(targets, lr_size, inputs.device)
            if self.slot_loss_weight > 0:
                sl = self.slot_criterion(slot_info, gt_bboxes, gt_labels, mask_gt, lr_size)
                loss_dict["loss"] = loss_dict["loss"] + self.slot_loss_weight * sl["loss_slot"]
                loss_dict.update(sl)
            if "patch_info" in slot_info and (self.patch_loss_weight > 0 or self.patch_cls_loss_weight > 0):
                pl = self.patch_sampler.compute_patch_loss(slot_info["patch_info"], gt_bboxes, gt_labels, mask_gt, lr_size)
                if self.patch_loss_weight > 0:
                    loss_dict["loss"] = loss_dict["loss"] + self.patch_loss_weight * pl["loss_patch"]
                if self.patch_cls_loss_weight > 0 and "loss_patch_cls" in pl:
                    loss_dict["loss"] = loss_dict["loss"] + self.patch_cls_loss_weight * pl["loss_patch_cls"]
                loss_dict.update(pl)
        return loss_dict

    def predict(
        self,
        inputs: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        output_format: str = "xyxy",
        use_patch: bool = True,
        guidance_mode: str = "slot",
        use_offset: bool = True,
        use_scale: bool = True,
        k_override: Optional[int] = None,
        return_aux: bool = False,
        **kwargs,
    ):
        c_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        n_th = nms_threshold if nms_threshold is not None else self.nms_threshold
        m_det = max_det if max_det is not None else self.max_det

        was_training = self.training
        self.eval()
        with torch.no_grad():
            inputs = _gpu_normalize_and_aug(inputs, is_train=False)
            bs, _, in_h, in_w = inputs.shape
            feats, boxes_raw, scores_raw, slot_info, (lr_h, lr_w) = self.forward_features_and_head(
                inputs,
                use_patch=use_patch,
                guidance_mode=guidance_mode,
                use_offset=use_offset,
                use_scale=use_scale,
                k_override=k_override,
            )
            decoded_boxes, _, _ = self._decode_boxes(feats, boxes_raw)
            probs = scores_raw.sigmoid().transpose(1, 2)
        if was_training:
            self.train()

        sx, sy = float(in_w) / float(lr_w), float(in_h) / float(lr_h)
        results = []
        for b in range(bs):
            max_scores, labels = probs[b].max(dim=-1)
            valid = max_scores >= c_th
            if not valid.any():
                results.append({
                    "boxes": torch.empty((0, 4), device=inputs.device),
                    "scores": torch.empty((0,), device=inputs.device),
                    "labels": torch.empty((0,), dtype=torch.long, device=inputs.device),
                })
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

        if return_aux:
            return results, slot_info
        return results
