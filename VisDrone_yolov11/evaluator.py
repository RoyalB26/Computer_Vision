"""Centralized VisDrone YOLOv11 evaluator registered in BaseModel EVALUATORS."""
from __future__ import annotations

from typing import Any, Dict, Optional

from BaseModel.core import EVALUATORS, BaseComponentEvaluator


@EVALUATORS.register_module()
class VisDroneYOLOv11Evaluator(BaseComponentEvaluator):
    """Component-by-component evaluator for VisDroneYOLO11 and VisDroneYOLO11Slot."""

    def __init__(
        self,
        model,
        dataset,
        device,
        output_dir: str = "work_dirs/visdrone_yolov11/eval_components",
        max_samples: Optional[int] = None,
        run_ablations: bool = True,
        cfg: Optional[Dict[str, Any]] = None,
        imgsz: int = 960,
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
        self.imgsz = imgsz

    def evaluate_sample(self, idx: int, sample: Any) -> None:
        pass

    def summarize_metrics(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        return ablation_results

    def run(self) -> Dict[str, Any]:
        from VisDrone_yolov11.val_visdrone_components import run_visdrone_evaluation

        return run_visdrone_evaluation(
            model=self.model,
            dataset=self.dataset,
            device=self.device,
            cfg=self.cfg,
            output_dir=self.output_dir,
            max_images=self.max_samples,
            imgsz=self.imgsz,
        )
