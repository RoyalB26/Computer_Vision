"""Fast vectorized DetectionBench/COCO mAP metric for BaseModel training & validation."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from BaseModel.core.registrar import METRICS
from BaseModel.utils.metrics.base_metric import BaseMetric


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    half_w = boxes[:, 2] * 0.5
    half_h = boxes[:, 3] * 0.5
    return torch.stack(
        [boxes[:, 0] - half_w, boxes[:, 1] - half_h, boxes[:, 0] + half_w, boxes[:, 1] + half_h],
        dim=-1,
    )


def _match_predictions(
    pred_boxes_xyxy: torch.Tensor,
    pred_cls: torch.Tensor,
    gt_boxes_xyxy: torch.Tensor,
    gt_cls: torch.Tensor,
    iouv: torch.Tensor,
) -> np.ndarray:
    """Vectorized Ultralytics-style prediction matching across 10 IoU thresholds [0.50:0.95]."""
    from ultralytics.utils.metrics import box_iou

    correct = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct

    iou = box_iou(gt_boxes_xyxy, pred_boxes_xyxy)
    correct_class = gt_cls[:, None] == pred_cls[None, :]
    iou = (iou * correct_class).cpu().numpy()

    for i, threshold in enumerate(iouv.tolist()):
        matches = np.nonzero(iou >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


@METRICS.register_module(name="FastDetectionMAP", force=True)
class FastDetectionMAP(BaseMetric):
    """Vectorized COCO/Ultralytics mAP metric (runs in <0.5s even at conf=0.001, max_det=500).

    Returns keys compatible with BaseModel CheckpointHook & EarlyStoppingHook:
      - `mAP_50`, `mAP_75`, `mAP_50_95`, `precision`, `recall`, `f1`
    """

    def __init__(self, num_classes: int = 10):
        self.num_classes = int(num_classes)
        self.iouv = torch.linspace(0.5, 0.95, 10)
        self.reset()

    def reset(self) -> None:
        self._stats: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def update(self, preds: Any, targets: Any) -> None:
        if not isinstance(preds, (list, tuple)) or not isinstance(targets, (list, tuple)):
            return

        batch_size = min(len(preds), len(targets))
        for i in range(batch_size):
            p = preds[i]
            t = targets[i]

            p_boxes = p.get("boxes", torch.empty((0, 4))).detach().cpu().float()
            p_scores = p.get("scores", torch.empty((0,))).detach().cpu().float()
            p_labels = p.get("labels", torch.empty((0,), dtype=torch.long)).detach().cpu().long()

            g_boxes = t.get("boxes", torch.empty((0, 4))).detach().cpu().float()
            g_labels = t.get("labels", torch.empty((0,), dtype=torch.long)).detach().cpu().long()

            tp = _match_predictions(
                _cxcywh_to_xyxy(p_boxes),
                p_labels,
                _cxcywh_to_xyxy(g_boxes),
                g_labels,
                self.iouv,
            )
            self._stats.append((tp, p_scores.numpy(), p_labels.numpy(), g_labels.numpy()))

    def compute(self) -> Dict[str, float]:
        from ultralytics.utils.metrics import ap_per_class

        if not self._stats:
            return {"mAP_50": 0.0, "mAP_75": 0.0, "mAP_50_95": 0.0}

        tp_all = np.concatenate([s[0] for s in self._stats], axis=0)
        conf_all = np.concatenate([s[1] for s in self._stats], axis=0)
        pcls_all = np.concatenate([s[2] for s in self._stats], axis=0)
        tcls_all = np.concatenate([s[3] for s in self._stats], axis=0)

        if len(tcls_all) == 0 or len(pcls_all) == 0:
            return {"mAP_50": 0.0, "mAP_75": 0.0, "mAP_50_95": 0.0}

        names = {i: str(i) for i in range(self.num_classes)}
        _, _, p, r, f1, ap, *_ = ap_per_class(
            tp_all, conf_all, pcls_all, tcls_all, plot=False, names=names
        )

        map50 = float(ap[:, 0].mean()) if len(ap) else 0.0
        map75 = float(ap[:, 5].mean()) if len(ap) else 0.0
        map50_95 = float(ap.mean()) if len(ap) else 0.0

        return {
            "mAP_50": round(map50, 4),
            "mAP_75": round(map75, 4),
            "mAP_50_95": round(map50_95, 4),
            "precision": round(float(p.mean()) if len(p) else 0.0, 4),
            "recall": round(float(r.mean()) if len(r) else 0.0, 4),
            "f1": round(float(f1.mean()) if len(f1) else 0.0, 4),
        }
