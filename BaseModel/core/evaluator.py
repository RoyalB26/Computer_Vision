"""Base class for component-by-component validation & diagnostics evaluators."""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch


class BaseComponentEvaluator(ABC):
    """Template-method base class for centralized component-level evaluation.

    Subclasses implement task-specific probing, per-sample evaluation,
    optional counterfactual/ablation runs, metric summarization, and report rendering.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        dataset: Any,
        device: torch.device,
        output_dir: str = "work_dirs/eval_components",
        max_samples: Optional[int] = None,
        run_ablations: bool = True,
        cfg: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.device = device
        self.output_dir = output_dir
        self.max_samples = max_samples
        self.run_ablations_flag = run_ablations
        self.cfg = cfg or {}
        self.extra_kwargs = kwargs

    def run(self) -> Dict[str, Any]:
        """Execute the full component-evaluation lifecycle."""
        os.makedirs(self.output_dir, exist_ok=True)
        self.model.eval()
        self.setup()
        self.register_probes()

        try:
            total = len(self.dataset)
            num_samples = total if self.max_samples is None else min(total, self.max_samples)
            for idx in range(num_samples):
                sample = self.dataset[idx]
                self.evaluate_sample(idx, sample)

            ablation_results = self.run_ablations() if self.run_ablations_flag else {}
            summary = self.summarize_metrics(ablation_results)
            self.render_reports(summary)
            return summary
        finally:
            self.cleanup_probes()

    def setup(self) -> None:
        """Initialize accumulators or state before iterating over the dataset."""
        pass

    def register_probes(self) -> None:
        """Attach forward hooks or probes to inspect intermediate model components."""
        pass

    def cleanup_probes(self) -> None:
        """Remove any registered hooks after evaluation finishes."""
        pass

    @abstractmethod
    def evaluate_sample(self, idx: int, sample: Any) -> None:
        """Run inference on a single dataset sample and accumulate diagnostics."""

    def run_ablations(self) -> Dict[str, Any]:
        """Run optional zero-retrain counterfactual or module-off ablations."""
        return {}

    @abstractmethod
    def summarize_metrics(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compute final end-to-end and component-level metrics."""

    def render_reports(self, summary: Dict[str, Any]) -> None:
        """Save summary JSON by default; subclasses can also generate charts/HTML."""
        summary_path = os.path.join(self.output_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
