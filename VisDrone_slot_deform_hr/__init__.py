"""Condensed Slot-Guided Deformable High-Res Micro-Patch Sampling for Aerial Detection."""
from .slot_guidance import SlotGuidanceModule, SlotGuidanceLoss
from .deformable_sampler import DeformableHRPatchSampler, MicroPatchEncoder
from .model import SlotDeformHRYOLO11, BaselineYOLO11, SAHIYOLO11
from .competitors import QueryDetYOLO11, P2DenseYOLO11, ClusterCropYOLO11
from .evaluator import SlotDeformHRAblationEvaluator

__all__ = [
    "SlotGuidanceModule",
    "SlotGuidanceLoss",
    "MicroPatchEncoder",
    "DeformableHRPatchSampler",
    "SlotDeformHRYOLO11",
    "BaselineYOLO11",
    "SAHIYOLO11",
    "QueryDetYOLO11",
    "P2DenseYOLO11",
    "ClusterCropYOLO11",
    "SlotDeformHRAblationEvaluator",
]
