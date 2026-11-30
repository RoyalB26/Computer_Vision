#!/usr/bin/env python3
"""Step 1 Diagnostic: Matched-Box Confusion Matrix + Inference Logit Adjustment Sweep.

1. Computes a 10x10 Confusion Matrix on GT boxes that were ALREADY localized (IoU >= 0.50)
   to see whether `wrong_cls` errors are mostly within-group (e.g. pedestrian<->people,
   car<->van, tricycle<->awning-tricycle) or cross-group.
2. Sweeps inference-time Logit Adjustment (`logit_c - tau * log(prior_c)`) across
   tau in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25] to test if class-frequency bias is a major
   bottleneck without retraining.

Example:
  python VisDrone_deformable_slot/diag_step1_cls_bottleneck.py \
    --config VisDrone_deformable_slot/config_kaggle.yaml \
    --weights D:/Downloads/Picture/visdrone_deformable_slot_kaggle/best.pth \
    --out-dir VisDrone_deformable_slot/output_val_kaggle_8x8_resfpn
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml

from BaseModel.core import DATASETS, MODELS
import VisDrone_deformable_slot.dataset  # noqa: F401
import VisDrone_deformable_slot.model  # noqa: F401
from VisDrone_deformable_slot.val_deformable_components import (
    _box_iou_matrix_np,
    _preds_to_np6,
    load_deformable_model,
)
from VisDrone_yolov11.dataset import VISDRONE_CLASSES
from VisDrone_yolov11.val_glance_focus import _gt_cxcywh_to_xyxy_np
from yolo.val_coco_components import compute_coco_map

# 5 semantic groups in VisDrone
GROUPS = {
    0: "person", 1: "person",
    2: "2-wheel", 9: "2-wheel",
    6: "3-wheel", 7: "3-wheel",
    3: "4w-small", 4: "4w-small",
    5: "4w-large", 8: "4w-large",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Matched Confusion Matrix & Logit Adjustment")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="VisDrone_deformable_slot/output_step1_diag")
    parser.add_argument("--max-images", type=int, default=0, help="0 = full val set")
    parser.add_argument("--conf-thres", type=float, default=0.001)
    parser.add_argument("--iou-thres", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Override local LMDB path if Kaggle path doesn't exist
    val_ds_cfg = dict(cfg["data"]["val"]["dataset"])
    if not os.path.exists(val_ds_cfg.get("data_root", "")):
        local_val = "D:/apps/Datasets/VisDrone/val_data.lmdb"
        if os.path.exists(local_val):
            val_ds_cfg["data_root"] = local_val

    dataset = DATASETS.build(val_ds_cfg)
    model = load_deformable_model(cfg, args.weights, device)

    n_imgs = len(dataset) if args.max_images <= 0 else min(args.max_images, len(dataset))
    preds_full: List[np.ndarray] = []
    gts_all: List[np.ndarray] = []

    t0 = time.perf_counter()
    print(f"[Step1] Running inference on {n_imgs} images...")
    with torch.no_grad():
        for idx in range(n_imgs):
            sample = dataset.get_data_info(idx)
            orig_img = sample["image"]
            target = sample["target"]
            hr_h, hr_w = 1280, 1280
            hr_img = TF.resize(orig_img, [hr_h, hr_w])
            img = TF.to_tensor(hr_img).unsqueeze(0).to(device)
            gt_arr = _gt_cxcywh_to_xyxy_np(
                target.get("boxes", torch.empty((0, 4))),
                target.get("labels", torch.empty((0,), dtype=torch.long)),
                hr_w,
                hr_h,
                is_cxcywh=bool(target.get("_is_cxcywh", True)),
            )
            det = model.predict(
                img,
                conf_threshold=args.conf_thres,
                nms_threshold=args.iou_thres,
                max_det=args.max_det,
            )[0]
            preds_full.append(_preds_to_np6(det))
            gts_all.append(gt_arr)

    print(f"[Step1] Inference done in {time.perf_counter() - t0:.1f}s.")

    # ------------------------------------------------------------------
    # 1. Matched-Box Confusion Matrix (IoU >= 0.50, conf >= 0.001)
    # ------------------------------------------------------------------
    conf_mat = np.zeros((10, 10), dtype=np.int64)
    gt_counts = np.zeros(10, dtype=np.int64)
    unmatched_counts = np.zeros(10, dtype=np.int64)

    for pred, gt in zip(preds_full, gts_all):
        if len(gt) == 0:
            continue
        g_boxes = gt[:, 1:5]
        g_cls = gt[:, 0].astype(np.int64)
        for c in g_cls:
            if 0 <= c < 10:
                gt_counts[c] += 1

        if len(pred) == 0:
            for c in g_cls:
                if 0 <= c < 10:
                    unmatched_counts[c] += 1
            continue

        iou = _box_iou_matrix_np(g_boxes, pred[:, :4])  # (M, N)
        p_conf = pred[:, 4]
        p_cls = pred[:, 5].astype(np.int64)

        for gi, c in enumerate(g_cls):
            if not (0 <= c < 10):
                continue
            valid = iou[gi] >= 0.50
            if not np.any(valid):
                unmatched_counts[c] += 1
                continue
            # Pick matched prediction with highest confidence
            cand_idx = np.where(valid)[0]
            best_j = cand_idx[int(np.argmax(p_conf[cand_idx]))]
            pc = int(p_cls[best_j])
            if 0 <= pc < 10:
                conf_mat[c, pc] += 1

    print("\n" + "=" * 78)
    print("1. MATCHED-BOX CONFUSION MATRIX (IoU >= 0.50, highest-conf match)")
    print("=" * 78)
    cm_rows: List[Dict[str, Any]] = []
    tot_matched = int(conf_mat.sum())
    tot_correct = int(np.trace(conf_mat))
    tot_within_grp_err = 0
    tot_cross_grp_err = 0

    for c in range(10):
        matched_c = int(conf_mat[c].sum())
        correct_c = int(conf_mat[c, c])
        wrong_c = matched_c - correct_c
        within_err = sum(
            int(conf_mat[c, j]) for j in range(10) if j != c and GROUPS[j] == GROUPS[c]
        )
        cross_err = wrong_c - within_err
        tot_within_grp_err += within_err
        tot_cross_grp_err += cross_err

        # Top-2 confused classes
        others = [(j, int(conf_mat[c, j])) for j in range(10) if j != c and conf_mat[c, j] > 0]
        others.sort(key=lambda x: -x[1])
        top_str = ", ".join(
            f"{VISDRONE_CLASSES[j]} ({100.0 * cnt / max(matched_c, 1):.1f}%)"
            for j, cnt in others[:2]
        )
        acc_c = 100.0 * correct_c / max(matched_c, 1)
        print(
            f"  {VISDRONE_CLASSES[c]:<16} | GT={gt_counts[c]:>5} | Matched={matched_c:>5} | "
            f"Acc={acc_c:>5.1f}% | WithinGrpErr={within_err:>4} | CrossGrpErr={cross_err:>4} | Top: {top_str}"
        )
        row = {
            "gt_class": VISDRONE_CLASSES[c],
            "gt_count": int(gt_counts[c]),
            "matched": matched_c,
            "correct": correct_c,
            "acc_pct": round(acc_c, 2),
            "within_group_err": within_err,
            "cross_group_err": cross_err,
            "top_confused": top_str,
        }
        for j in range(10):
            row[f"pred_{VISDRONE_CLASSES[j]}"] = int(conf_mat[c, j])
        cm_rows.append(row)

    tot_wrong = tot_matched - tot_correct
    print("-" * 78)
    print(
        f"  TOTAL Matched={tot_matched} | Correct={tot_correct} ({100.0*tot_correct/max(tot_matched,1):.1f}%) | "
        f"Wrong={tot_wrong} -> Within-Group={tot_within_grp_err} ({100.0*tot_within_grp_err/max(tot_wrong,1):.1f}%), "
        f"Cross-Group={tot_cross_grp_err} ({100.0*tot_cross_grp_err/max(tot_wrong,1):.1f}%)"
    )

    cm_path = os.path.join(args.out_dir, "step1_confusion_matrix.csv")
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cm_rows[0].keys()))
        w.writeheader()
        w.writerows(cm_rows)

    # ------------------------------------------------------------------
    # 2. Inference-Time Logit Adjustment Sweep
    # ------------------------------------------------------------------
    priors = np.maximum(gt_counts.astype(np.float64), 1.0)
    priors = priors / priors.sum()
    log_priors = np.log(priors)  # negative values; rarer class -> more negative

    taus = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    la_rows: List[Dict[str, Any]] = []

    print("\n" + "=" * 78)
    print("2. INFERENCE LOGIT ADJUSTMENT SWEEP: logit_adj = logit(p) - tau * log(prior_c)")
    print("=" * 78)
    for tau in taus:
        preds_adj: List[np.ndarray] = []
        for pred in preds_full:
            if len(pred) == 0:
                preds_adj.append(pred)
                continue
            p = np.clip(pred[:, 4], 1e-6, 1.0 - 1e-6)
            logits = np.log(p / (1.0 - p))
            cls_idx = np.clip(pred[:, 5].astype(np.int64), 0, 9)
            adj_logits = logits - tau * log_priors[cls_idx]
            p_adj = 1.0 / (1.0 + np.exp(-adj_logits))
            keep = p_adj >= args.conf_thres
            out = pred[keep].copy()
            out[:, 4] = p_adj[keep].astype(np.float32)
            preds_adj.append(out)

        m, _ = compute_coco_map(preds_adj, gts_all)
        m_tiny, _ = compute_coco_map(preds_adj, gts_all, area_range=(0.0, 16.0 ** 2))
        m_small, _ = compute_coco_map(preds_adj, gts_all, area_range=(0.0, 32.0 ** 2))
        print(
            f"  tau={tau:>4.2f} | mAP50={m['mAP50']:.4f} | mAP50:95={m['mAP50_95']:.4f} | "
            f"Tiny={m_tiny['mAP50']:.4f} | Small={m_small['mAP50']:.4f}"
        )
        la_rows.append({
            "tau": tau,
            "mAP50": round(float(m["mAP50"]), 5),
            "mAP50_95": round(float(m["mAP50_95"]), 5),
            "mAP50_tiny": round(float(m_tiny["mAP50"]), 5),
            "mAP50_small": round(float(m_small["mAP50"]), 5),
        })

    la_path = os.path.join(args.out_dir, "step1_logit_adjustment.csv")
    with open(la_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(la_rows[0].keys()))
        w.writeheader()
        w.writerows(la_rows)

    print(f"\n[+] Saved: {cm_path}")
    print(f"[+] Saved: {la_path}")


if __name__ == "__main__":
    main()
