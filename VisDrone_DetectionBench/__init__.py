"""VisDrone DetectionBench Package.

Standardized YOLOv11n and High-Res Aerial Detection architectures
on VisDrone LMDB datasets, aligned with dronefreak/visdrone-yolo11n and dronefreak/DetectionBench,
built on top of BaseModel.
"""

from .dataset import VISDRONE_CLASSES, VisDroneBenchLMDBDataset
from .model import VisDroneBenchYOLO11n
from .metrics import FastDetectionMAP
from .hooks import DetectionBenchWarmupCloseMosaicHook, ModelEMAHook
from .slot_guidance import (
    CondensedSlotGuidanceLoss,
    CondensedSlotGuidanceModule,
    LightweightSlotAttention,
    PositionEmbeddingSine,
    PostNeckSlotFiLMRefiner,
    SlotAuxiliaryLoss,
    SlotGuidanceLoss,
    SlotGuidanceModule,
)
from .deformable_sampler import DeformableHRPatchSampler, MicroPatchEncoder
from .architectures import (
    BenchBaselineYOLO11n,
    BenchSlotDeformHRYOLO11n,
    BenchSlotDeformHRPaperYOLO11n,
    BenchQueryDetYOLO11n,
    BenchGFNetYOLO11n,
    BenchClusterCropYOLO11n,
)

__all__ = [
    "VISDRONE_CLASSES",
    "VisDroneBenchLMDBDataset",
    "VisDroneBenchYOLO11n",
    "FastDetectionMAP",
    "DetectionBenchWarmupCloseMosaicHook",
    "ModelEMAHook",
    "PositionEmbeddingSine",
    "LightweightSlotAttention",
    "PostNeckSlotFiLMRefiner",
    "SlotAuxiliaryLoss",
    "SlotGuidanceModule",
    "SlotGuidanceLoss",
    "CondensedSlotGuidanceModule",
    "CondensedSlotGuidanceLoss",
    "MicroPatchEncoder",
    "DeformableHRPatchSampler",
    "BenchBaselineYOLO11n",
    "BenchSlotDeformHRYOLO11n",
    "BenchSlotDeformHRPaperYOLO11n",
    "BenchQueryDetYOLO11n",
    "BenchGFNetYOLO11n",
    "BenchClusterCropYOLO11n",
]
