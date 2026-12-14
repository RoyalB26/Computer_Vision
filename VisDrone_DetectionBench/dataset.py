"""LMDB Dataset loader for VisDrone_DetectionBench, inheriting BaseModel.dataset.BaseDataset."""
import io
import os
import pickle
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from BaseModel.core import DATASETS
from BaseModel.dataset import BaseDataset, open_lmdb


VISDRONE_CLASSES: List[str] = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motorcycle",
]


@DATASETS.register_module(name="VisDroneBenchLMDBDataset", force=True)
class VisDroneBenchLMDBDataset(BaseDataset):
    """LMDB-backed VisDrone dataset compatible with BaseModel and YOLOv11n.

    Reads pickled samples from LMDB databases with schema:
        {
            "image": bytes (JPEG/PNG),
            "boxes": np.ndarray (N, 4) normalized [cx, cy, w, h] in [0, 1],
            "labels": np.ndarray (N,) int class IDs in [0, 9],
            "size": (W, H),
            "filename": str,
        }

    Args:
        data_root: Path to LMDB directory (e.g. D:/apps/Datasets/VisDrone/train_data.lmdb).
        img_size: Target square/rectangular size (H, W) or int. Default (1280, 1280) per DetectionBench.
        pipeline: Optional BaseModel transform pipeline.
        augment: Whether to apply lightweight training augmentations (horizontal flip).
        hflip_prob: Horizontal flip probability when augment=True.
        test_mode: Whether dataset is in test/eval mode.
    """

    def __init__(
        self,
        data_root: str,
        img_size: Union[int, Tuple[int, int]] = 1280,
        pipeline: Optional[Union[List[Dict[str, Any]], Callable]] = None,
        augment: bool = False,
        hflip_prob: float = 0.5,
        test_mode: bool = False,
        **kwargs: Any,
    ):
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = (int(img_size[0]), int(img_size[1]))

        self.augment = bool(augment) and (not test_mode)
        self.hflip_prob = float(hflip_prob)
        self.env = None
        self.txn = None
        super().__init__(data_root=data_root, pipeline=pipeline, test_mode=test_mode)

    def _init_db(self) -> None:
        if self.env is None or self.txn is None:
            self.env, self.txn = open_lmdb(self.data_root, readonly=True, lock=False)

    def load_annotations(self) -> List[Dict[str, Any]]:
        """Enumerate all LMDB keys without decoding images into RAM."""
        if not os.path.exists(self.data_root):
            raise FileNotFoundError(f"VisDrone LMDB path not found: {self.data_root}")
        self._init_db()
        keys: List[Dict[str, Any]] = []
        with self.env.begin(write=False) as txn:
            cursor = txn.cursor()
            for key_bytes in cursor.iternext(keys=True, values=False):
                # Skip LMDB metadata keys such as b"__len__" or b"__keys__"
                if key_bytes.startswith(b"__"):
                    continue
                keys.append({"lmdb_key": key_bytes})
        return keys

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        """Lazy-load and decode a single LMDB sample."""
        self._init_db()
        key_bytes = self.data_infos[idx]["lmdb_key"]
        raw = self.txn.get(key_bytes)
        if raw is None:
            # Refresh read transaction if stale
            self.txn = self.env.begin(write=False)
            raw = self.txn.get(key_bytes)
        sample = pickle.loads(raw)

        img_bytes = sample["image"]
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_w, orig_h = image.size

        boxes = np.asarray(sample.get("boxes", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
        labels = np.asarray(sample.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64)

        if boxes.ndim == 1:
            boxes = boxes.reshape(-1, 4)

        return {
            "image": image,
            "boxes": boxes,
            "labels": labels,
            "orig_size": (orig_w, orig_h),
            "filename": sample.get("filename", f"{idx}.jpg"),
        }

    def prepare_data(self, idx: int) -> Optional[Dict[str, Any]]:
        """Decode sample, resize to target img_size, apply optional flip, and format tensors."""
        info = self.get_data_info(idx)
        image: Image.Image = info["image"]
        boxes: np.ndarray = info["boxes"]
        labels: np.ndarray = info["labels"]

        target_h, target_w = self.img_size
        if image.size != (target_w, target_h):
            image = image.resize((target_w, target_h), Image.BILINEAR)

        # Convert PIL -> float32 tensor in [0, 1], shape (3, H, W)
        img_np = np.asarray(image, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1)))

        boxes_t = torch.from_numpy(boxes.copy()).float() if len(boxes) > 0 else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.from_numpy(labels.copy()).long() if len(labels) > 0 else torch.zeros((0,), dtype=torch.long)

        # Filter invalid boxes
        if len(boxes_t) > 0:
            valid = (boxes_t[:, 2] > 0.0) & (boxes_t[:, 3] > 0.0) & (labels_t >= 0) & (labels_t < len(VISDRONE_CLASSES))
            boxes_t = boxes_t[valid].clamp(0.0, 1.0)
            labels_t = labels_t[valid]

        # Lightweight augmentation: random horizontal flip (cx -> 1 - cx)
        if self.augment and random.random() < self.hflip_prob:
            img_tensor = torch.flip(img_tensor, dims=[2])
            if len(boxes_t) > 0:
                boxes_t[:, 0] = 1.0 - boxes_t[:, 0]

        return {
            "image": img_tensor,
            "target": {
                "boxes": boxes_t,
                "labels": labels_t,
                "orig_size": info["orig_size"],
                "filename": info["filename"],
            },
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stack images into (B, 3, H, W) and keep variable-length target dicts as a list."""
        images = torch.stack([b["image"] for b in batch], dim=0)
        targets = [b["target"] for b in batch]
        return {"image": images, "target": targets}
