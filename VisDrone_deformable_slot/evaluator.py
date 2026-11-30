"""Centralized VisDrone Deformable Slot evaluator registered in BaseModel EVALUATORS."""
from __future__ import annotations

from typing import Any, Dict, Optional

from BaseModel.core import EVALUATORS, BaseComponentEvaluator


@EVALUATORS.register_module()
class VisDroneDeformableSlotEvaluator(BaseComponentEvaluator):
    """Component-by-component evaluator for VisDroneYOLO11DeformableSlot."""

    def __init__(
        self,
        model,
        dataset,
        device,
        output_dir: str = "work_dirs/visdrone_deformable_slot/eval_components",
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
        return {}
        # from VisDrone_deformable_slot.val_deformable_components import run_deformable_evaluation

        # return run_deformable_evaluation(
        #     model=self.model,
        #     dataset=self.dataset,
        #     device=self.device,
        #     cfg=self.cfg,
        #     output_dir=self.output_dir,
        #     max_images=self.max_samples,
        #     imgsz=self.imgsz,
        #     run_ablations=self.run_ablations_flag,
        # )
