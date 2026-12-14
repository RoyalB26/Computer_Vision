"""DetectionBench / Ultralytics-aligned training hooks for BaseTrainer:
  1. DetectionBenchWarmupCloseMosaicHook:
       - Linear LR warmup for `warmup_epochs` (default: 3)
       - Disables 4-image Mosaic in the final `close_mosaic_epochs` (default: 10)
  2. ModelEMAHook:
       - Ultralytics-style Exponential Moving Average (EMA) of model weights
       - Automatically swaps EMA weights in for validation & best.pth checkpoint saving
"""
from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from BaseModel.core.hooks.base_hook import BaseHook
from BaseModel.core.registrar import HOOKS

if TYPE_CHECKING:
    from BaseModel.core.trainer import BaseTrainer


@HOOKS.register_module(name="DetectionBenchWarmupCloseMosaicHook", force=True)
class DetectionBenchWarmupCloseMosaicHook(BaseHook):
    """Linear LR warmup + Close Mosaic in final epochs (matches Ultralytics/DetectionBench)."""

    def __init__(
        self,
        warmup_epochs: int = 3,
        start_factor: float = 0.1,
        close_mosaic_epochs: int = 10,
    ):
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.start_factor = float(start_factor)
        self.close_mosaic_epochs = max(0, int(close_mosaic_epochs))
        self._base_lrs: List[float] = []
        self._mosaic_closed = False

    def before_train(self, trainer: "BaseTrainer") -> None:
        # Use initial_lr / lr_scheduler.base_lrs so --resume mid-warmup preserves the true base LR (e.g. 0.01)
        sched_base = getattr(trainer.lr_scheduler, "base_lrs", None) if trainer.lr_scheduler is not None else None
        if sched_base and len(sched_base) == len(trainer.optimizer.param_groups):
            self._base_lrs = [float(lr) for lr in sched_base]
        else:
            self._base_lrs = [float(pg.get("initial_lr", pg["lr"])) for pg in trainer.optimizer.param_groups]
        self._mosaic_closed = False

    def before_epoch(self, trainer: "BaseTrainer") -> None:
        # 1. Close Mosaic (both CPU dataset and GPU augmentor) in final `close_mosaic_epochs`
        if self.close_mosaic_epochs > 0 and not self._mosaic_closed:
            remaining = trainer.max_epochs - trainer.epoch
            if remaining <= self.close_mosaic_epochs:
                ds = getattr(trainer.train_loader, "dataset", None)
                if ds is not None and hasattr(ds, "mosaic_prob"):
                    ds.mosaic_prob = 0.0
                raw_model = trainer.unwrap_model()
                gpu_aug = getattr(raw_model, "gpu_augmentor", None)
                if gpu_aug is not None and hasattr(gpu_aug, "mosaic_prob"):
                    gpu_aug.mosaic_prob = 0.0
                self._mosaic_closed = True
                if trainer.logger:
                    trainer.logger.info(
                        f"[CloseMosaic] Disabled Mosaic at epoch {trainer.epoch + 1}/{trainer.max_epochs}."
                    )

    def before_train_iter(self, trainer: "BaseTrainer", batch_idx: int, data_batch: Any) -> None:
        if self.warmup_epochs <= 0 or trainer.epoch >= self.warmup_epochs:
            return
        total_warmup_iters = max(1, self.warmup_epochs * len(trainer.train_loader))
        cur_iter = trainer.epoch * len(trainer.train_loader) + batch_idx
        alpha = min(1.0, float(cur_iter + 1) / float(total_warmup_iters))
        factor = self.start_factor + (1.0 - self.start_factor) * alpha
        for pg, base_lr in zip(trainer.optimizer.param_groups, self._base_lrs):
            pg["lr"] = base_lr * factor


@HOOKS.register_module(name="ModelEMAHook", force=True)
class ModelEMAHook(BaseHook):
    """Ultralytics-style Model EMA (Exponential Moving Average) for stable YOLO training.

    Maintains a shadow EMA copy of model parameters & buffers. Swaps EMA weights into
    the model during validation so metrics and `best.pth` reflect the EMA model, then
    restores raw training weights immediately after validation.
    """

    def __init__(self, decay: float = 0.9999, tau: float = 2000.0):
        self.decay = float(decay)
        self.tau = float(tau)
        self.updates = 0
        self.ema_state: Optional[Dict[str, torch.Tensor]] = None
        self._backup_state: Optional[Dict[str, torch.Tensor]] = None

    def _current_decay(self) -> float:
        return self.decay * (1.0 - math.exp(-float(self.updates) / self.tau))

    def before_train(self, trainer: "BaseTrainer") -> None:
        raw_model = trainer.unwrap_model()
        self.ema_state = {
            k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
            for k, v in raw_model.state_dict().items()
        }
        self.updates = 0

    def after_train_iter(self, trainer: "BaseTrainer", batch_idx: int, outputs: Dict[str, Any]) -> None:
        if self.ema_state is None:
            return
        # Only update EMA on optimizer step boundaries
        is_last = (batch_idx + 1) == len(trainer.train_loader)
        if ((batch_idx + 1) % trainer.accumulate != 0) and not is_last:
            return

        self.updates += 1
        d = self._current_decay()
        raw_model = trainer.unwrap_model()
        with torch.no_grad():
            for k, v in raw_model.state_dict().items():
                if k not in self.ema_state:
                    continue
                if v.is_floating_point():
                    self.ema_state[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                else:
                    self.ema_state[k].copy_(v.detach())

    def before_val(self, trainer: "BaseTrainer") -> None:
        if self.ema_state is None:
            return
        raw_model = trainer.unwrap_model()
        self._backup_state = copy.deepcopy(raw_model.state_dict())
        load_dict = {
            k: self.ema_state[k].to(device=v.device, dtype=v.dtype)
            for k, v in raw_model.state_dict().items()
            if k in self.ema_state
        }
        raw_model.load_state_dict(load_dict, strict=False)

    def after_val(self, trainer: "BaseTrainer", val_metrics: Dict[str, float]) -> None:
        # Note: CheckpointHook runs after_val; restore raw weights in after_epoch so best.pth saves EMA weights!
        pass

    def after_epoch(self, trainer: "BaseTrainer") -> None:
        if self._backup_state is not None:
            raw_model = trainer.unwrap_model()
            raw_model.load_state_dict(self._backup_state, strict=False)
            self._backup_state = None
