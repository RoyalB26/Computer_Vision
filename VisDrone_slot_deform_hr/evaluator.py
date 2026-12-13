#!/usr/bin/env python3
"""Ablation-Focused 3-Checkpoint Evaluator for VisDrone_slot_deform_hr.

Inherits `BaseComponentEvaluator` from `BaseModel.core` and registers in `EVALUATORS`.
Accepts up to 3 checkpoints for fair paper benchmarking & ablation studies:
  1. Proposed condensed model (`SlotDeformHRYOLO11`)
  2. Baseline model (`BaselineYOLO11`)
  3. SAHI sliced-inference model (`SAHIYOLO11`)

Generates 5 paper-ready CSV tables + `ablation_report.md` + `summary.json`:
  - Table 1: Main 3-Model Comparison (mAP, Tiny/Small/Med/Large, Class-Agnostic, Params, Latency/FPS)
  - Table 2: Guidance Mechanism Ablation (Patch-OFF vs Uniform vs Random vs Conf vs Slot variants)
  - Table 3: Deformable Sampling Ablation (Fixed vs Offset-only vs Scale-only vs Full Deformable)
  - Table 4: Patch Budget K Trade-off Sweep (K in {64, 128, 192, 256})
  - Table 5: Per-Class AP50 Comparison across the 3 checkpoints

CLI Example:
  python VisDrone_slot_deform_hr/evaluator.py \
    --proposed-config VisDrone_slot_deform_hr/config_proposed.yaml \
    --proposed-ckpt work_dirs/visdrone_slot_deform_hr_proposed/best.pth \
    --baseline-config VisDrone_slot_deform_hr/config_baseline.yaml \
    --baseline-ckpt work_dirs/visdrone_slot_deform_hr_baseline/best.pth \
    --sahi-config VisDrone_slot_deform_hr/config_sahi.yaml \
    --sahi-ckpt work_dirs/visdrone_slot_deform_hr_sahi/best.pth \
    --out-dir work_dirs/ablation_paper_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torchvision.transforms.functional as TF

from BaseModel.core import DATASETS, EVALUATORS, MODELS, BaseComponentEvaluator
from BaseModel.utils import Config, get_device, get_logger
from VisDrone_yolov11.dataset import VISDRONE_CLASSES
from VisDrone_yolov11.val_glance_focus import _gt_cxcywh_to_xyxy_np
from yolo.val_coco_components import compute_coco_map


def _preds_to_np6(det: Dict[str, torch.Tensor]) -> np.ndarray:
    if len(det["boxes"]) == 0:
        return np.empty((0, 6), dtype=np.float32)
    b = det["boxes"].float().cpu().numpy()
    s = det["scores"].float().cpu().numpy()[:, None]
    l = det["labels"].long().cpu().numpy().astype(np.float32)[:, None]
    return np.concatenate([b, s, l], axis=1).astype(np.float32)


def _load_model_from_cfg_ckpt(
    cfg_path: str,
    ckpt_path: Optional[str],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    cfg = Config.fromfile(cfg_path)
    m_cfg = cfg.model.to_dict() if hasattr(cfg.model, "to_dict") else dict(cfg.model)
    if ckpt_path and os.path.isfile(ckpt_path):
        m_cfg["pretrained"] = None
    model = MODELS.build(m_cfg)

    if ckpt_path:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
        if hasattr(sd, "state_dict"):
            sd = sd.state_dict()
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        print(f"[Load] {os.path.basename(ckpt_path)} -> {model.__class__.__name__} (missing={len(missing)}, unexpected={len(unexpected)})")

    return model.to(device).eval(), (cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg))


def _compute_patch_stats(
    patch_info: Dict[str, Any],
    gt_arr: np.ndarray,
    img_w: int,
    img_h: int,
    base_radius: float,
) -> Dict[str, float]:
    ref_xy = patch_info["ref_xy"][0].float().cpu().numpy()
    cen_xy = patch_info["centers_xy"][0].float().cpu().numpy()
    rad_xy = patch_info["radii_xy"][0].float().cpu().numpy()
    h3, w3 = patch_info["grid_hw"]
    k_pts = len(cen_xy)

    dx_c = (cen_xy[:, 0] - ref_xy[:, 0]) * (w3 * 0.5)
    dy_c = (cen_xy[:, 1] - ref_xy[:, 1]) * (h3 * 0.5)
    shift_c = np.sqrt(dx_c ** 2 + dy_c ** 2)
    scale_fac = rad_xy / max(base_radius, 1e-6)

    px_cx = (cen_xy[:, 0] + 1.0) * 0.5 * img_w
    px_cy = (cen_xy[:, 1] + 1.0) * 0.5 * img_h
    px_rx = rad_xy[:, 0] * 0.5 * img_w
    px_ry = rad_xy[:, 1] * 0.5 * img_h
    p_x1, p_y1 = px_cx - px_rx, px_cy - px_ry
    p_x2, p_y2 = px_cx + px_rx, px_cy + px_ry

    out = {
        "offset_mean_cells": float(shift_c.mean()) if k_pts else 0.0,
        "scale_mean_factor": float(scale_fac.mean()) if k_pts else 1.0,
        "fg_hits": 0.0,
        "patch_tot": float(k_pts),
        "tiny_cov": 0.0,
        "tiny_tot": 0.0,
        "small_cov": 0.0,
        "small_tot": 0.0,
    }
    if len(gt_arr) == 0 or k_pts == 0:
        return out

    gx1, gy1, gx2, gy2 = gt_arr[:, 1], gt_arr[:, 2], gt_arr[:, 3], gt_arr[:, 4]
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    g_area = np.maximum(0.0, gx2 - gx1) * np.maximum(0.0, gy2 - gy1)

    in_gt = (
        (px_cx[:, None] >= gx1[None, :]) & (px_cx[:, None] <= gx2[None, :])
        & (px_cy[:, None] >= gy1[None, :]) & (px_cy[:, None] <= gy2[None, :])
    )
    out["fg_hits"] = float(in_gt.any(axis=1).sum())

    gt_in_p = (
        (gcx[None, :] >= p_x1[:, None]) & (gcx[None, :] <= p_x2[:, None])
        & (gcy[None, :] >= p_y1[:, None]) & (gcy[None, :] <= p_y2[:, None])
    ).any(axis=0)

    m_tiny = g_area < (16.0 ** 2)
    m_small = g_area < (32.0 ** 2)
    out["tiny_tot"] = float(m_tiny.sum())
    out["tiny_cov"] = float((m_tiny & gt_in_p).sum())
    out["small_tot"] = float(m_small.sum())
    out["small_cov"] = float((m_small & gt_in_p).sum())
    return out


def _compute_prf_c25(preds_all: List[np.ndarray], gts_all: List[np.ndarray], iou_th: float = 0.50) -> Dict[str, float]:
    tp, fp, fn = 0, 0, 0
    for pred, gt in zip(preds_all, gts_all):
        p25 = pred[pred[:, 4] >= 0.25] if len(pred) else np.empty((0, 6), dtype=np.float32)
        if len(gt) == 0:
            fp += len(p25)
            continue
        if len(p25) == 0:
            fn += len(gt)
            continue
        # Greedy match by confidence per class
        order = np.argsort(-p25[:, 4])
        p25 = p25[order]
        matched_gt = np.zeros(len(gt), dtype=bool)
        for pb in p25:
            same = (gt[:, 0] == pb[5]) & (~matched_gt)
            if not np.any(same):
                fp += 1
                continue
            cand = np.where(same)[0]
            gb = gt[cand, 1:5]
            ix1 = np.maximum(pb[0], gb[:, 0])
            iy1 = np.maximum(pb[1], gb[:, 1])
            ix2 = np.minimum(pb[2], gb[:, 2])
            iy2 = np.minimum(pb[3], gb[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            a_p = max(0.0, pb[2] - pb[0]) * max(0.0, pb[3] - pb[1])
            a_g = np.maximum(0.0, gb[:, 2] - gb[:, 0]) * np.maximum(0.0, gb[:, 3] - gb[:, 1])
            ious = inter / np.maximum(a_p + a_g - inter, 1e-7)
            best_i = int(np.argmax(ious))
            if ious[best_i] >= iou_th:
                matched_gt[cand[best_i]] = True
                tp += 1
            else:
                fp += 1
        fn += int((~matched_gt).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-7)
    return {"precision_c25": round(prec, 5), "recall_c25": round(rec, 5), "f1_c25": round(f1, 5)}


def _evaluate_predictions(
    preds_all: List[np.ndarray],
    gts_all: List[np.ndarray],
    compute_agnostic: bool = True,
) -> Tuple[Dict[str, float], Dict[int, float]]:
    m_all, per_cls = compute_coco_map(preds_all, gts_all)
    m_tiny, _ = compute_coco_map(preds_all, gts_all, area_range=(0.0, 16.0 ** 2))
    m_small, _ = compute_coco_map(preds_all, gts_all, area_range=(0.0, 32.0 ** 2))
    m_med, _ = compute_coco_map(preds_all, gts_all, area_range=(32.0 ** 2, 96.0 ** 2))
    m_large, _ = compute_coco_map(preds_all, gts_all, area_range=(96.0 ** 2, 1e9))
    prf = _compute_prf_c25(preds_all, gts_all)

    out: Dict[str, float] = {
        "mAP50": round(float(m_all["mAP50"]), 5),
        "mAP50_95": round(float(m_all["mAP50_95"]), 5),
        "mAP50_tiny": round(float(m_tiny["mAP50"]), 5),
        "mAP50_small": round(float(m_small["mAP50"]), 5),
        "mAP50_medium": round(float(m_med["mAP50"]), 5),
        "mAP50_large": round(float(m_large["mAP50"]), 5),
        **prf,
    }

    if compute_agnostic:
        preds_agn = [np.column_stack([p[:, :5], np.zeros(len(p), dtype=np.float32)]) if len(p) else p for p in preds_all]
        gts_agn = [np.column_stack([np.zeros(len(g), dtype=np.float32), g[:, 1:5]]) if len(g) else g for g in gts_all]
        m_agn, _ = compute_coco_map(preds_agn, gts_agn)
        out["class_agnostic_mAP50"] = round(float(m_agn["mAP50"]), 5)

    ap50_per_cls: Dict[int, float] = {}
    if isinstance(per_cls, list):
        for idx, item in enumerate(per_cls):
            cid = int(item.get("class_id", idx))
            val = item.get("ap50", item.get("AP50", 0.0))
            ap50_per_cls[cid] = round(float(val), 5)
    elif isinstance(per_cls, dict):
        ap50_per_cls = {int(k): round(float(v), 5) for k, v in per_cls.items()}
    return out, ap50_per_cls


@EVALUATORS.register_module(name="SlotDeformHRAblationEvaluator", force=True)
class SlotDeformHRAblationEvaluator(BaseComponentEvaluator):
    """3-Checkpoint Paper Ablation Evaluator registered in BaseModel EVALUATORS."""

    def __init__(
        self,
        model: Optional[torch.nn.Module],
        dataset: Any,
        device: torch.device,
        output_dir: str = "work_dirs/ablation_paper_eval",
        max_samples: Optional[int] = None,
        run_ablations: bool = True,
        cfg: Optional[Dict[str, Any]] = None,
        baseline_model: Optional[torch.nn.Module] = None,
        sahi_model: Optional[torch.nn.Module] = None,
        extra_models: Optional[Dict[str, torch.nn.Module]] = None,
        hr_size: Tuple[int, int] = (1280, 1280),
        conf_thres: float = 0.001,
        iou_thres: float = 0.50,
        max_det: int = 300,
        k_sweep: Tuple[int, ...] = (64, 128, 192, 256),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            dataset=dataset,
            device=device,
            output_dir=output_dir,
            max_samples=max_samples,
            run_ablations=run_ablations,
            cfg=cfg,
            **kwargs,
        )
        self.baseline_model = baseline_model
        self.sahi_model = sahi_model
        self.extra_models: Dict[str, torch.nn.Module] = dict(extra_models or {})
        self.hr_size = (int(hr_size[0]), int(hr_size[1]))
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)
        self.k_sweep = tuple(int(k) for k in k_sweep)
        self.logger = get_logger("SlotDeformHR.AblationEval")
        self._cached_samples: List[Tuple[torch.Tensor, np.ndarray]] = []

    def setup(self) -> None:
        self._cached_samples = []

    def evaluate_sample(self, idx: int, sample: Any) -> None:
        pass

    def _preload_samples(self) -> List[Tuple[torch.Tensor, np.ndarray]]:
        if self._cached_samples:
            return self._cached_samples
        total = len(self.dataset)
        n = total if self.max_samples is None or self.max_samples <= 0 else min(total, self.max_samples)
        hr_h, hr_w = self.hr_size
        samples: List[Tuple[torch.Tensor, np.ndarray]] = []
        for idx in range(n):
            info = self.dataset.get_data_info(idx)
            orig_img = info["image"]
            target = info["target"]
            hr_img = TF.resize(orig_img, [hr_h, hr_w])
            x_hr = TF.to_tensor(hr_img).unsqueeze(0)  # keep on CPU until inference
            gt_arr = _gt_cxcywh_to_xyxy_np(
                target.get("boxes", torch.empty((0, 4))),
                target.get("labels", torch.empty((0,), dtype=torch.long)),
                hr_w,
                hr_h,
                is_cxcywh=bool(target.get("_is_cxcywh", True)),
            )
            samples.append((x_hr, gt_arr))
        self._cached_samples = samples
        return samples

    def _run_model_pass(
        self,
        mdl: torch.nn.Module,
        samples: List[Tuple[torch.Tensor, np.ndarray]],
        predict_kwargs: Optional[Dict[str, Any]] = None,
        collect_patch_stats: bool = False,
        compute_agnostic: bool = True,
    ) -> Tuple[Dict[str, float], Dict[int, float]]:
        predict_kwargs = dict(predict_kwargs or {})
        preds_all: List[np.ndarray] = []
        gts_all: List[np.ndarray] = []
        latencies: List[float] = []
        p_acc = {"fg_hits": 0.0, "patch_tot": 0.0, "tiny_cov": 0.0, "tiny_tot": 0.0, "small_cov": 0.0, "small_tot": 0.0}
        offsets: List[float] = []
        scales: List[float] = []
        base_rad = float(getattr(getattr(mdl, "patch_sampler", None), "base_patch_radius", 0.035))
        hr_h, hr_w = self.hr_size

        mdl.eval()
        with torch.no_grad():
            for idx, (x_cpu, gt_arr) in enumerate(samples):
                x = x_cpu.to(self.device)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                if collect_patch_stats:
                    dets, aux = mdl.predict(
                        x,
                        conf_threshold=self.conf_thres,
                        nms_threshold=self.iou_thres,
                        max_det=self.max_det,
                        return_aux=True,
                        **predict_kwargs,
                    )
                    det = dets[0]
                    if "patch_info" in aux:
                        ps = _compute_patch_stats(aux["patch_info"], gt_arr, hr_w, hr_h, base_rad)
                        for k in p_acc:
                            p_acc[k] += ps[k]
                        offsets.append(ps["offset_mean_cells"])
                        scales.append(ps["scale_mean_factor"])
                else:
                    det = mdl.predict(
                        x,
                        conf_threshold=self.conf_thres,
                        nms_threshold=self.iou_thres,
                        max_det=self.max_det,
                        **predict_kwargs,
                    )[0]
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if idx >= 2 or len(samples) <= 5:  # skip 2 warmup frames
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                preds_all.append(_preds_to_np6(det))
                gts_all.append(gt_arr)

        metrics, per_cls = _evaluate_predictions(preds_all, gts_all, compute_agnostic=compute_agnostic)
        mean_lat = float(np.mean(latencies)) if latencies else 0.0
        metrics["params_M"] = round(sum(p.numel() for p in mdl.parameters()) / 1e6, 3)
        metrics["latency_ms"] = round(mean_lat, 2)
        metrics["FPS"] = round(1000.0 / max(mean_lat, 1e-6), 2) if mean_lat > 0 else 0.0

        if collect_patch_stats:
            metrics["patch_fg_hit_rate_pct"] = round(100.0 * p_acc["fg_hits"] / max(p_acc["patch_tot"], 1.0), 2)
            metrics["tiny_gt_cov_pct"] = round(100.0 * p_acc["tiny_cov"] / max(p_acc["tiny_tot"], 1.0), 2)
            metrics["small_gt_cov_pct"] = round(100.0 * p_acc["small_cov"] / max(p_acc["small_tot"], 1.0), 2)
            metrics["offset_mean_cells"] = round(float(np.mean(offsets)) if offsets else 0.0, 3)
            metrics["scale_mean_factor"] = round(float(np.mean(scales)) if scales else 1.0, 3)

        return metrics, per_cls

    def run_ablations(self) -> Dict[str, Any]:
        samples = self._preload_samples()
        self.logger.info(f"Running Paper Ablation Evaluation on {len(samples)} images ({self.hr_size[0]}x{self.hr_size[1]})...")

        # Table 1: Main 3-Model Comparison
        table1: List[Dict[str, Any]] = []
        per_cls_map: Dict[str, Dict[int, float]] = {}

        if self.baseline_model is not None:
            self.logger.info("[Table 1] Evaluating Baseline checkpoint...")
            m, pc = self._run_model_pass(self.baseline_model, samples)
            table1.append({"model": "Baseline (YOLOv11n)", **m})
            per_cls_map["Baseline"] = pc

        if self.sahi_model is not None:
            self.logger.info("[Table 1] Evaluating SAHI checkpoint...")
            m, pc = self._run_model_pass(self.sahi_model, samples)
            table1.append({"model": "SAHI (Sliced YOLOv11n)", **m})
            per_cls_map["SAHI"] = pc

        for tag, emdl in self.extra_models.items():
            self.logger.info(f"[Table 1] Evaluating {tag} checkpoint...")
            m, pc = self._run_model_pass(emdl, samples)
            table1.append({"model": tag, **m})
            per_cls_map[tag] = pc

        if self.model is not None:
            self.logger.info("[Table 1] Evaluating Proposed (Slot-Guided Deformable HR) checkpoint...")
            m, pc = self._run_model_pass(self.model, samples, collect_patch_stats=True)
            table1.append({"model": "Proposed (Slot-Deform-HR)", **m})
            per_cls_map["Proposed"] = pc

        # Tables 2, 3, 4: Ablations on the Proposed model
        table2: List[Dict[str, Any]] = []
        table3: List[Dict[str, Any]] = []
        table4: List[Dict[str, Any]] = []

        if self.model is not None and self.run_ablations_flag and hasattr(self.model, "patch_sampler"):
            # Table 2: Guidance Mechanism Ablation
            guidance_variants = [
                ("Patch-OFF (No HR Sampling)", {"use_patch": False}, False),
                ("Uniform Grid Sampling", {"use_patch": True, "guidance_mode": "uniform"}, True),
                ("Random Sampling", {"use_patch": True, "guidance_mode": "random"}, True),
                ("Confidence-Guided (cv3 Pass-1)", {"use_patch": True, "guidance_mode": "conf"}, True),
                ("Slot (Uniform Class Weights)", {"use_patch": True, "guidance_mode": "slot_uniform_cls"}, True),
                ("Slot (No Uncertainty)", {"use_patch": True, "guidance_mode": "slot_no_unc"}, True),
                ("Slot (Full Proposed)", {"use_patch": True, "guidance_mode": "slot"}, True),
            ]
            for name, kw, col_ps in guidance_variants:
                self.logger.info(f"[Table 2 - Guidance] {name}...")
                m, _ = self._run_model_pass(self.model, samples, predict_kwargs=kw, collect_patch_stats=col_ps, compute_agnostic=False)
                table2.append({"variant": name, **m})

            # Table 3: Deformable Component Ablation (Offset & Scale)
            deform_variants = [
                ("Fixed Grid (Offset=OFF, Scale=OFF)", {"use_offset": False, "use_scale": False}),
                ("Offset Only (Offset=ON, Scale=OFF)", {"use_offset": True, "use_scale": False}),
                ("Scale Only (Offset=OFF, Scale=ON)", {"use_offset": False, "use_scale": True}),
                ("Full Deformable (Offset=ON, Scale=ON)", {"use_offset": True, "use_scale": True}),
            ]
            for name, kw in deform_variants:
                self.logger.info(f"[Table 3 - Deformable] {name}...")
                m, _ = self._run_model_pass(self.model, samples, predict_kwargs=kw, collect_patch_stats=True, compute_agnostic=False)
                table3.append({"variant": name, **m})

            # Table 4: Patch Budget K Trade-off Sweep
            for k_val in self.k_sweep:
                self.logger.info(f"[Table 4 - Budget K] K={k_val}...")
                m, _ = self._run_model_pass(
                    self.model, samples, predict_kwargs={"k_override": k_val}, collect_patch_stats=True, compute_agnostic=False
                )
                table4.append({"K": k_val, **m})

        # Table 5: Per-Class AP50 side-by-side
        table5: List[Dict[str, Any]] = []
        ordered_tags = [t for t in ("Baseline", "SAHI", *self.extra_models.keys(), "Proposed") if t in per_cls_map]
        for cid, cname in enumerate(VISDRONE_CLASSES):
            row: Dict[str, Any] = {"class_id": cid, "class_name": cname}
            for tag in ordered_tags:
                row[f"AP50_{tag}"] = per_cls_map[tag].get(cid, 0.0)
            table5.append(row)

        return {
            "num_images": len(samples),
            "table1_main_comparison": table1,
            "table2_guidance_ablation": table2,
            "table3_deformable_ablation": table3,
            "table4_budget_k_ablation": table4,
            "table5_per_class_ap50": table5,
        }

    def summarize_metrics(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        return ablation_results

    def run(self) -> Dict[str, Any]:
        os.makedirs(self.output_dir, exist_ok=True)
        self.setup()
        results = self.run_ablations()
        summary = self.summarize_metrics(results)
        self.render_reports(summary)
        return summary

    def render_reports(self, summary: Dict[str, Any]) -> None:
        super().render_reports(summary)

        def _write_csv(fname: str, rows: List[Dict[str, Any]]) -> None:
            if not rows:
                return
            keys: List[str] = []
            for r in rows:
                for k in r.keys():
                    if k not in keys:
                        keys.append(k)
            with open(os.path.join(self.output_dir, fname), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)

        _write_csv("table1_main_comparison.csv", summary.get("table1_main_comparison", []))
        _write_csv("table2_guidance_ablation.csv", summary.get("table2_guidance_ablation", []))
        _write_csv("table3_deformable_ablation.csv", summary.get("table3_deformable_ablation", []))
        _write_csv("table4_budget_k_ablation.csv", summary.get("table4_budget_k_ablation", []))
        _write_csv("table5_per_class_ap50.csv", summary.get("table5_per_class_ap50", []))

        def _md_table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
            if not rows:
                return "_No data._\n"
            cols = [c for c in cols if any(c in r for r in rows)]
            lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            for r in rows:
                lines.append("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
            return "\n".join(lines) + "\n"

        md = [f"# Paper Ablation Report ({summary.get('num_images', 0)} Validation Images)\n"]
        md.append("## Table 1. Main Comparison (Proposed vs Baseline vs SAHI)\n")
        md.append(_md_table(
            summary.get("table1_main_comparison", []),
            ["model", "mAP50", "mAP50_95", "mAP50_tiny", "mAP50_small", "class_agnostic_mAP50", "params_M", "latency_ms", "FPS"],
        ))
        md.append("\n## Table 2. Guidance Mechanism Ablation\n")
        md.append(_md_table(
            summary.get("table2_guidance_ablation", []),
            ["variant", "mAP50", "mAP50_95", "mAP50_tiny", "mAP50_small", "patch_fg_hit_rate_pct", "tiny_gt_cov_pct", "latency_ms"],
        ))
        md.append("\n## Table 3. Deformable Sampling Component Ablation\n")
        md.append(_md_table(
            summary.get("table3_deformable_ablation", []),
            ["variant", "mAP50", "mAP50_tiny", "mAP50_small", "patch_fg_hit_rate_pct", "offset_mean_cells", "scale_mean_factor"],
        ))
        md.append("\n## Table 4. Patch Budget (K) Trade-off\n")
        md.append(_md_table(
            summary.get("table4_budget_k_ablation", []),
            ["K", "mAP50", "mAP50_tiny", "mAP50_small", "tiny_gt_cov_pct", "latency_ms", "FPS"],
        ))
        md.append("\n## Table 5. Per-Class AP50 Comparison\n")
        t5_rows = summary.get("table5_per_class_ap50", [])
        t5_cols = ["class_name"] + [k for k in (t5_rows[0].keys() if t5_rows else []) if k.startswith("AP50_")]
        md.append(_md_table(t5_rows, t5_cols))

        report_path = os.path.join(self.output_dir, "ablation_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        self.logger.info(f"Saved ablation report & CSV tables to: {os.path.abspath(self.output_dir)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-Checkpoint Paper Ablation Evaluator")
    p.add_argument("--proposed-config", type=str, default=None)
    p.add_argument("--proposed-ckpt", type=str, default=None)
    p.add_argument("--baseline-config", type=str, default=None)
    p.add_argument("--baseline-ckpt", type=str, default=None)
    p.add_argument("--sahi-config", type=str, default=None)
    p.add_argument("--sahi-ckpt", type=str, default=None)
    p.add_argument("--querydet-config", type=str, default=None)
    p.add_argument("--querydet-ckpt", type=str, default=None)
    p.add_argument("--p2dense-config", type=str, default=None)
    p.add_argument("--p2dense-ckpt", type=str, default=None)
    p.add_argument("--cluster-config", type=str, default=None)
    p.add_argument("--cluster-ckpt", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="work_dirs/ablation_paper_eval")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-images", type=int, default=0, help="0 = full validation set")
    p.add_argument("--no-ablations", action="store_true", help="Skip Tables 2-4 internal ablations")
    p.add_argument("--k-sweep", type=int, nargs="+", default=[64, 128, 192, 256])
    return p.parse_args()


def main() -> None:
    import VisDrone_slot_deform_hr.model  # noqa: F401
    import VisDrone_slot_deform_hr.competitors  # noqa: F401
    import VisDrone_deformable_slot.dataset  # noqa: F401

    args = parse_args()
    device = get_device(args.device)

    proposed_mdl, ref_cfg = (None, None)
    baseline_mdl, sahi_mdl = None, None
    extra_models: Dict[str, torch.nn.Module] = {}

    if args.proposed_config:
        proposed_mdl, ref_cfg = _load_model_from_cfg_ckpt(args.proposed_config, args.proposed_ckpt, device)
    if args.baseline_config:
        baseline_mdl, b_cfg = _load_model_from_cfg_ckpt(args.baseline_config, args.baseline_ckpt, device)
        ref_cfg = ref_cfg or b_cfg
    if args.sahi_config:
        sahi_mdl, s_cfg = _load_model_from_cfg_ckpt(args.sahi_config, args.sahi_ckpt, device)
        ref_cfg = ref_cfg or s_cfg
    for tag, cfg_p, ckpt_p in [
        ("QueryDet", args.querydet_config, args.querydet_ckpt),
        ("P2Dense", args.p2dense_config, args.p2dense_ckpt),
        ("ClusterCrop", args.cluster_config, args.cluster_ckpt),
    ]:
        if cfg_p:
            emdl, e_cfg = _load_model_from_cfg_ckpt(cfg_p, ckpt_p, device)
            extra_models[tag] = emdl
            ref_cfg = ref_cfg or e_cfg

    if ref_cfg is None:
        raise ValueError("Provide at least one config (--proposed-config, --baseline-config, or --sahi-config).")

    val_ds_cfg = dict(ref_cfg["data"]["val"]["dataset"])
    val_ds = DATASETS.build(val_ds_cfg)

    evaluator = SlotDeformHRAblationEvaluator(
        model=proposed_mdl,
        baseline_model=baseline_mdl,
        sahi_model=sahi_mdl,
        extra_models=extra_models,
        dataset=val_ds,
        device=device,
        output_dir=args.out_dir,
        max_samples=args.max_images if args.max_images > 0 else None,
        run_ablations=not args.no_ablations,
        cfg=ref_cfg,
        k_sweep=tuple(args.k_sweep),
    )
    evaluator.run()


if __name__ == "__main__":
    main()
