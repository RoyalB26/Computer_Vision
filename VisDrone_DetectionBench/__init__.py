"""VisDrone DetectionBench Package.

Standardized YOLOv11n training and inference on VisDrone LMDB datasets,
aligned with dronefreak/visdrone-yolo11n and dronefreak/DetectionBench,
built on top of BaseModel.
"""

from .dataset import VISDRONE_CLASSES, VisDroneBenchLMDBDataset
from .model import VisDroneBenchYOLO11n

__all__ = [
    "VISDRONE_CLASSES",
    "VisDroneBenchLMDBDataset",
    "VisDroneBenchYOLO11n",
]
