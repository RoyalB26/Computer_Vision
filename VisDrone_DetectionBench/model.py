"""YOLOv11n model wrapper for VisDrone_DetectionBench, inheriting BaseModel.model.BaseModel."""
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from BaseModel.core import MODELS
from BaseModel.model import BaseModel
from .gpu_aug import GPUBatchAugmentor


def _resolve_hf_weights(repo_id: str, filename: str = "best.pt") -> str:
    """Download weights from Hugging Face Hub and return local cached path."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


def _load_matching_state_dict(target_model: nn.Module, src_state: Dict[str, torch.Tensor]) -> int:
    """Copy parameters whose names and tensor shapes match, slicing class heads if 11->10."""
    dst_state = target_model.state_dict()
    matched = {}
    for k, v in src_state.items():
        if k not in dst_state:
            continue
        dst_shape = dst_state[k].shape
        if dst_shape == v.shape:
            matched[k] = v
        elif v.ndim >= 1 and dst_shape[1:] == v.shape[1:] and v.shape[0] > dst_shape[0]:
            # e.g., VisDrone-11 (with 'others' at index 10) -> VisDrone-10
            matched[k] = v[: dst_shape[0]].clone()
    target_model.load_state_dict(matched, strict=False)
    return len(matched)


@MODELS.register_module(name="VisDroneBenchYOLO11n", force=True)
class VisDroneBenchYOLO11n(BaseModel):
    """Ultralytics YOLOv11n wrapped for BaseModel training, validation, and inference.

    Supports loading:
      - HuggingFace VisDrone checkpoint: ``pretrained="hf:dronefreak/visdrone-yolo11n"``
      - Standard COCO pretrained weights: ``pretrained="yolo11n.pt"`` (transfers backbone/neck/DFL)
      - Local ``.pt`` checkpoint path
      - ``pretrained=None`` for random initialization

    Args:
        num_classes: Number of detection classes (10 for VisDrone).
        pretrained: Weight source (``"hf:dronefreak/visdrone-yolo11n"``, ``"yolo11n.pt"``, local path, or None).
        hf_filename: Filename inside HF repo when using ``hf:...`` (default: ``"best.pt"``).
        model_cfg: Ultralytics YAML architecture config (default: ``"yolo11n.yaml"``).
        box_weight: Box regression loss gain (DetectionBench/Ultralytics default: 7.5).
        cls_weight: Classification loss gain (DetectionBench/Ultralytics default: 0.5).
        dfl_weight: Distribution Focal Loss gain (DetectionBench/Ultralytics default: 1.5).
        conf_threshold: Confidence threshold for NMS during prediction.
        nms_threshold: IoU threshold for NMS during prediction.
        max_det: Maximum detections per image after NMS.
    """

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: Optional[str] = "yolo11n.pt",
        hf_filename: str = "best.pt",
        model_cfg: str = "yolo11n.yaml",
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
        conf_threshold: float = 0.25,
        val_conf_threshold: float = 0.001,
        nms_threshold: float = 0.7,
        max_det: int = 500,
        nbs: float = 64.0,
        gpu_augment: bool = False,
        gpu_mosaic_prob: float = 1.0,
        gpu_scale: float = 0.3,
        gpu_translate: float = 0.1,
        gpu_hflip_prob: float = 0.5,
        gpu_erasing: float = 0.4,
    ):
        super().__init__()
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils.loss import v8DetectionLoss

        self.num_classes = int(num_classes)
        self.pretrained = pretrained
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.dfl_weight = float(dfl_weight)
        self.conf_threshold = float(conf_threshold)
        self.val_conf_threshold = float(val_conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.max_det = int(max_det)
        self.nbs = float(nbs)
        self.gpu_augmentor: Optional[GPUBatchAugmentor] = (
            GPUBatchAugmentor(
                mosaic_prob=gpu_mosaic_prob,
                scale=gpu_scale,
                translate=gpu_translate,
                hflip_prob=gpu_hflip_prob,
                erasing=gpu_erasing,
                photometric=True,
            )
            if gpu_augment
            else None
        )

        # Build target nc=num_classes DetectionModel
        self.yolo_model = DetectionModel(model_cfg, nc=self.num_classes, verbose=False)
        self._has_pretrained_weights = False

        if pretrained:
            weights_path = pretrained
            if isinstance(pretrained, str) and pretrained.startswith("hf:"):
                repo_id = pretrained[len("hf:") :]
                weights_path = _resolve_hf_weights(repo_id, filename=hf_filename)

            if os.path.isfile(weights_path) or not pretrained.startswith("hf:"):
                src_yolo = YOLO(weights_path)
                src_model = src_yolo.model
                if getattr(src_model, "nc", None) == self.num_classes:
                    self.yolo_model.load_state_dict(src_model.state_dict(), strict=True)
                else:
                    _load_matching_state_dict(self.yolo_model, src_model.state_dict())
                self._has_pretrained_weights = True

        # Ensure all parameters are trainable when fine-tuning
        for p in self.yolo_model.parameters():
            p.requires_grad = True

        # Attach loss hyperparameters expected by v8DetectionLoss
        self.yolo_model.args = SimpleNamespace(
            box=self.box_weight,
            cls=self.cls_weight,
            dfl=self.dfl_weight,
        )
        self.criterion = v8DetectionLoss(self.yolo_model)

    def init_weights(self) -> None:
        """Preserve pretrained weights if loaded; otherwise initialize from scratch."""
        if self._has_pretrained_weights:
            return
        super().init_weights()

    @staticmethod
    def _format_targets(
        targets: Optional[List[Dict[str, Any]]],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Convert BaseModel list-of-dicts targets to Ultralytics v8DetectionLoss batch dict."""
        if not targets:
            return {
                "batch_idx": torch.zeros((0,), dtype=torch.float32, device=device),
                "cls": torch.zeros((0, 1), dtype=torch.float32, device=device),
                "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            }

        batch_idx_list: List[torch.Tensor] = []
        cls_list: List[torch.Tensor] = []
        box_list: List[torch.Tensor] = []

        for i, tgt in enumerate(targets):
            boxes = tgt.get("boxes")
            labels = tgt.get("labels")
            if boxes is None or labels is None or len(boxes) == 0:
                continue
            n = len(boxes)
            batch_idx_list.append(torch.full((n,), float(i), dtype=torch.float32, device=device))
            cls_list.append(labels.to(device=device, dtype=torch.float32).view(-1, 1))
            box_list.append(boxes.to(device=device, dtype=torch.float32).view(-1, 4))

        if not batch_idx_list:
            return {
                "batch_idx": torch.zeros((0,), dtype=torch.float32, device=device),
                "cls": torch.zeros((0, 1), dtype=torch.float32, device=device),
                "bboxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
            }

        return {
            "batch_idx": torch.cat(batch_idx_list, dim=0),
            "cls": torch.cat(cls_list, dim=0),
            "bboxes": torch.cat(box_list, dim=0),
        }

    def _sync_criterion_device(self, device: torch.device) -> None:
        """Ensure v8DetectionLoss non-module tensors (proj, device) match input device."""
        if getattr(self.criterion, "device", None) != device:
            self.criterion.device = device
        if hasattr(self.criterion, "proj") and self.criterion.proj.device != device:
            self.criterion.proj = self.criterion.proj.to(device)

    def _prepare_inputs(self, inputs: torch.Tensor, is_train: bool = False) -> torch.Tensor:
        """Convert uint8 HWC/CHW batch to float32 [0, 1] CHW on GPU + fast batched photometric jitter."""
        x = GPUBatchAugmentor.to_float_chw(inputs)
        if is_train and self.gpu_augmentor is None and x.shape[0] > 0:
            bs = x.shape[0]
            gain = torch.empty((bs, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.85, 1.15)
            bias = torch.empty((bs, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.06, 0.06)
            x = (x * gain + bias).clamp_(0.0, 1.0)
        return x

    def _prepare_batch(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]],
        is_train: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        """Run GPU-side batched Mosaic4/Affine/Flip/Erasing/Photometric when `gpu_augment=True`."""
        if is_train and self.gpu_augmentor is not None:
            return self.gpu_augmentor(inputs, targets, is_train=True)
        return self._prepare_inputs(inputs, is_train=is_train), targets

    def _scale_det_loss(self, loss_vec: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Normalize v8DetectionLoss (which multiplies by batch_size) to nominal batch size `nbs` (64).

        Ensures identical gradient scale to Ultralytics SGD(lr=0.01, nbs=64) after BaseTrainer divides by accumulate.
        """
        if self.nbs > 0:
            return (loss_vec.sum() / float(max(1, batch_size))) * self.nbs
        return loss_vec.sum()

    def forward_train(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Compute YOLOv11n detection loss (box + cls + dfl)."""
        self.yolo_model.train()
        self._sync_criterion_device(inputs.device)
        inputs, targets = self._prepare_batch(inputs, targets, is_train=True)
        preds = self.yolo_model(inputs)
        batch = self._format_targets(targets, device=inputs.device)

        loss_vec, loss_items = self.criterion(preds, batch)
        total_loss = self._scale_det_loss(loss_vec, inputs.shape[0])

        return {
            "loss": total_loss,
            "loss_box": loss_items["box_loss"].detach(),
            "loss_cls": loss_items["cls_loss"].detach(),
            "loss_dfl": loss_items["dfl_loss"].detach(),
        }

    @torch.no_grad()
    def forward_val(
        self,
        inputs: torch.Tensor,
        targets: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compute predictions (conf=val_conf_threshold, multi_label=True) and validation losses."""
        inputs = self._prepare_inputs(inputs, is_train=False)
        preds = self.predict(
            inputs,
            conf_threshold=self.val_conf_threshold,
            multi_label=True,
            **kwargs,
        )
        output: Dict[str, Any] = {"preds": preds}

        if targets is not None:
            was_training = self.yolo_model.training
            self.yolo_model.train()
            self._sync_criterion_device(inputs.device)
            raw_preds = self.yolo_model(inputs)
            batch = self._format_targets(targets, device=inputs.device)
            loss_vec, loss_items = self.criterion(raw_preds, batch)
            if not was_training:
                self.yolo_model.eval()

            output["loss"] = self._scale_det_loss(loss_vec, inputs.shape[0])
            output["loss_box"] = loss_items["box_loss"].detach()
            output["loss_cls"] = loss_items["cls_loss"].detach()
            output["loss_dfl"] = loss_items["dfl_loss"].detach()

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
        """Run inference + fast GPU batched_nms and return normalized [cx, cy, w, h] detections per image."""
        import torchvision

        self.yolo_model.eval()
        inputs = self._prepare_inputs(inputs, is_train=False)
        conf_t = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou_t = self.nms_threshold if nms_threshold is None else float(nms_threshold)
        max_d = self.max_det if max_det is None else int(max_det)

        raw_out = self.yolo_model(inputs)
        preds = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out  # (B, 4 + nc, N)

        _, _, img_h, img_w = inputs.shape
        outputs: List[Dict[str, torch.Tensor]] = []

        for b_idx in range(preds.shape[0]):
            pred = preds[b_idx]  # (4 + nc, N)
            boxes_raw = pred[:4]  # (4, N) in pixel cx, cy, w, h
            cls_scores = pred[4:]  # (nc, N)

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
                        "boxes": torch.zeros((0, 4), dtype=torch.float32, device=inputs.device),
                        "scores": torch.zeros((0,), dtype=torch.float32, device=inputs.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=inputs.device),
                    }
                )
                continue

            if len(scores) > max_nms:
                topk = scores.topk(max_nms).indices
                scores = scores[topk]
                cls_idx = cls_idx[topk]
                box_idx = box_idx[topk]

            sel_boxes = boxes_raw[:, box_idx].T  # (K, 4) cx, cy, w, h
            half_w = sel_boxes[:, 2] * 0.5
            half_h = sel_boxes[:, 3] * 0.5
            xyxy = torch.stack(
                [
                    sel_boxes[:, 0] - half_w,
                    sel_boxes[:, 1] - half_h,
                    sel_boxes[:, 0] + half_w,
                    sel_boxes[:, 1] + half_h,
                ],
                dim=-1,
            )

            keep = torchvision.ops.batched_nms(xyxy, scores, cls_idx, iou_t)[:max_d]
            kept_boxes = sel_boxes[keep]
            boxes_cxcywh = torch.stack(
                [
                    kept_boxes[:, 0] / float(img_w),
                    kept_boxes[:, 1] / float(img_h),
                    kept_boxes[:, 2] / float(img_w),
                    kept_boxes[:, 3] / float(img_h),
                ],
                dim=-1,
            ).clamp(0.0, 1.0)

            outputs.append(
                {
                    "boxes": boxes_cxcywh.float(),
                    "scores": scores[keep].float(),
                    "labels": cls_idx[keep].long(),
                }
            )

        return outputs
