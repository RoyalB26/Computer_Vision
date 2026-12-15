"""Component Evaluator for VisDrone_DetectionBench (inherits BaseComponentEvaluator).

Kế thừa trực tiếp `BaseComponentEvaluator` từ `BaseModel.core.evaluator`:
  - `setup()`            : khởi tạo bộ tích lũy metric / trạng thái
  - `register_probes()`  : gắn forward hooks kiểm tra từng module (bạn tự bổ sung thêm)
  - `evaluate_sample()`  : suy luận từng mẫu dữ liệu và ghi nhận kết quả
  - `run_ablations()`    : chạy ablation / counterfactual không cần retrain (bạn tự bổ sung thêm)
  - `summarize_metrics()`: tổng hợp mAP@50, mAP@75, mAP@50-95, Precision, Recall, F1, per-class AP
  - `render_reports()`   : lưu `summary.json` và in bảng kết quả

Usage:
    conda run -n Study python VisDrone_DetectionBench/evaluator.py
    conda run -n Study python VisDrone_DetectionBench/evaluator.py --split test
    conda run -n Study python VisDrone_DetectionBench/evaluator.py --split val --max-samples 50
    conda run -n Study python VisDrone_DetectionBench/evaluator.py --config <cfg.yaml> --checkpoint <best.pth>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure workspace root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from tqdm.auto import tqdm

from BaseModel.core.evaluator import BaseComponentEvaluator
from BaseModel.dataset import build_dataset
from BaseModel.model import build_model
from BaseModel.utils import Config, get_device, load_checkpoint
import VisDrone_DetectionBench  # noqa: F401 - register models & datasets
from VisDrone_DetectionBench.dataset import VISDRONE_CLASSES
from VisDrone_DetectionBench.infer import cxcywh_to_xyxy, match_predictions


# ==============================================================================
# 1. KHAI BÁO BAN ĐẦU — Chỉnh sửa theo ý bạn
# ==============================================================================

DEFAULT_CONFIG = "VisDrone_DetectionBench/configs/baseline_local.yaml"
DEFAULT_CHECKPOINT = (
    r"D:\Downloads\Picture\work_dirs\kaggle\working\Computer_Vision"
    r"\work_dirs\visdrone_bench_baseline_kaggle\best.pth"
)
DEFAULT_SPLIT = "val"          # "val" | "test"
DEFAULT_OUTPUT_DIR = "work_dirs/eval_components/baseline_kaggle"
DEFAULT_DEVICE = "cuda"
DEFAULT_MAX_SAMPLES: Optional[int] = None   # Đặt số nguyên (vd: 50) để test nhanh

# Ngưỡng đánh giá chuẩn DetectionBench
EVAL_PARAMS: Dict[str, Any] = {
    "conf_threshold": 0.001,
    "nms_threshold": 0.7,
    "max_det": 500,
    "multi_label": True,
}


# ==============================================================================
# 2. EVALUATOR KẾ THỪA BaseComponentEvaluator
# ==============================================================================

class VisDroneBenchEvaluator(BaseComponentEvaluator):
    """Template evaluator cho các mô hình trong VisDrone_DetectionBench."""

    def setup(self) -> None:
        self.conf_threshold = float(self.extra_kwargs.get("conf_threshold", EVAL_PARAMS["conf_threshold"]))
        self.nms_threshold = float(self.extra_kwargs.get("nms_threshold", EVAL_PARAMS["nms_threshold"]))
        self.max_det = int(self.extra_kwargs.get("max_det", EVAL_PARAMS["max_det"]))
        self.multi_label = bool(self.extra_kwargs.get("multi_label", EVAL_PARAMS["multi_label"]))

        self.iouv = torch.linspace(0.5, 0.95, 10)
        self.stats: List[Any] = []
        self._handles: List[Any] = []
        self._t0 = time.perf_counter()
        self._pbar = tqdm(
            total=len(self.dataset) if self.max_samples is None else min(len(self.dataset), self.max_samples),
            desc="Evaluating",
            dynamic_ncols=True,
            mininterval=0.5,
            leave=True,
            file=sys.stdout,
        )

    def register_probes(self) -> None:
        """Gắn forward hooks vào các module con nếu bạn muốn phân tích nội bộ."""
        # Ví dụ:
        # def _hook(module, inp, out): ...
        # self._handles.append(self.model.yolo_model.register_forward_hook(_hook))
        pass

    def cleanup_probes(self) -> None:
        for h in getattr(self, "_handles", []):
            h.remove()
        self._handles = []
        if getattr(self, "_pbar", None) is not None:
            self._pbar.close()

    @torch.no_grad()
    def evaluate_sample(self, idx: int, sample: Dict[str, Any]) -> None:
        img = sample["image"].unsqueeze(0).to(self.device)
        target = sample["target"]
        gt_boxes = target["boxes"].float().cpu()
        gt_labels = target["labels"].long().cpu()

        pred = self.model.predict(
            img,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
            max_det=self.max_det,
            multi_label=self.multi_label,
        )[0]

        pred_boxes = pred["boxes"].detach().cpu()
        pred_scores = pred["scores"].detach().cpu()
        pred_labels = pred["labels"].detach().cpu()

        tp = match_predictions(
            cxcywh_to_xyxy(pred_boxes),
            pred_labels,
            cxcywh_to_xyxy(gt_boxes),
            gt_labels,
            self.iouv,
        )
        self.stats.append((tp, pred_scores.numpy(), pred_labels.numpy(), gt_labels.numpy()))
        self._pbar.update(1)

    def run_ablations(self) -> Dict[str, Any]:
        """Điền các phép thử ablation / counterfactual của riêng bạn tại đây."""
        return {}

    def summarize_metrics(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        from ultralytics.utils.metrics import ap_per_class

        elapsed = max(time.perf_counter() - self._t0, 1e-6)
        n_samples = len(self.stats)

        tp_all = np.concatenate([s[0] for s in self.stats], axis=0) if self.stats else np.zeros((0, 10), dtype=bool)
        conf_all = np.concatenate([s[1] for s in self.stats], axis=0) if self.stats else np.zeros((0,), dtype=np.float32)
        pcls_all = np.concatenate([s[2] for s in self.stats], axis=0) if self.stats else np.zeros((0,), dtype=np.int64)
        tcls_all = np.concatenate([s[3] for s in self.stats], axis=0) if self.stats else np.zeros((0,), dtype=np.int64)

        names = {i: name for i, name in enumerate(VISDRONE_CLASSES)}
        _, _, p, r, f1, ap, ap_class, *_ = ap_per_class(
            tp_all, conf_all, pcls_all, tcls_all, plot=False, names=names
        )

        per_class: Dict[str, Dict[str, float]] = {}
        for idx_c, cls_id in enumerate(ap_class):
            cname = VISDRONE_CLASSES[int(cls_id)]
            per_class[cname] = {
                "AP@50": float(ap[idx_c, 0]),
                "AP@50-95": float(ap[idx_c].mean()),
            }

        return {
            "samples": n_samples,
            "mAP@50": float(ap[:, 0].mean()) if len(ap) else 0.0,
            "mAP@75": float(ap[:, 5].mean()) if len(ap) else 0.0,
            "mAP@50-95": float(ap.mean()) if len(ap) else 0.0,
            "Precision": float(p.mean()) if len(p) else 0.0,
            "Recall": float(r.mean()) if len(r) else 0.0,
            "F1": float(f1.mean()) if len(f1) else 0.0,
            "FPS": float(n_samples / elapsed),
            "per_class": per_class,
            "ablations": ablation_results,
        }

    def render_reports(self, summary: Dict[str, Any]) -> None:
        super().render_reports(summary)
        print(
            f"\n=== Evaluation Summary ({summary['samples']} imgs, {summary['FPS']:.2f} FPS) ===\n"
            f"  mAP@50     : {summary['mAP@50']:.4f} ({summary['mAP@50'] * 100:.2f}%)\n"
            f"  mAP@75     : {summary['mAP@75']:.4f} ({summary['mAP@75'] * 100:.2f}%)\n"
            f"  mAP@50-95  : {summary['mAP@50-95']:.4f} ({summary['mAP@50-95'] * 100:.2f}%)\n"
            f"  Precision  : {summary['Precision']:.4f} ({summary['Precision'] * 100:.2f}%)\n"
            f"  Recall     : {summary['Recall']:.4f} ({summary['Recall'] * 100:.2f}%)\n"
            f"  F1         : {summary['F1']:.4f} ({summary['F1'] * 100:.2f}%)"
        )
        if summary["per_class"]:
            print("  Per-class AP:")
            for cname, vals in summary["per_class"].items():
                print(f"    {cname:16s}: AP@50={vals['AP@50']:.4f} | AP@50-95={vals['AP@50-95']:.4f}")
        print(f"\n[Evaluator] Report saved to: {os.path.join(self.output_dir, 'summary.json')}")


# ==============================================================================
# 3. ENTRYPOINT
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisDrone_DetectionBench Evaluator (BaseComponentEvaluator)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Path to model YAML config")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to .pth checkpoint")
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT, choices=["val", "test"], help="Dataset split")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory to save reports")
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES, help="Limit samples for quick test")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="cuda | cpu")
    parser.add_argument("--no-ablations", action="store_true", help="Skip run_ablations()")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.fromfile(args.config)
    device = get_device(args.device)

    # 1. Build model & load checkpoint
    model_cfg = dict(cfg.model)
    model_cfg["pretrained"] = None
    model = build_model(model_cfg)
    load_checkpoint(args.checkpoint, model=model, device=device)
    model.to(device).eval()

    # 2. Build dataset from config split (val / test)
    ds_cfg = dict(cfg.data[args.split].dataset)
    dataset = build_dataset(ds_cfg)

    # 3. Run BaseComponentEvaluator lifecycle
    evaluator = VisDroneBenchEvaluator(
        model=model,
        dataset=dataset,
        device=device,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        run_ablations=not args.no_ablations,
        cfg=cfg.to_dict(),
        **EVAL_PARAMS,
    )
    evaluator.run()


if __name__ == "__main__":
    main()
