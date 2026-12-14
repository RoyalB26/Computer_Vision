"""LMDB Dataset loader for VisDrone_DetectionBench, inheriting BaseModel.dataset.BaseDataset.

Supports optional Kaggle/Colab anti-bottleneck optimizations:
  - `ram_mode`: None | "auto" | "jpeg" | "uint8" (shared-memory in-RAM cache, 0 disk I/O & 0 resize during training)
  - `return_uint8`: True returns uint8 CHW tensors (4x less PCIe/shared-mem traffic; float32/255 happens on GPU)
  - OpenCV decoding with `cv2.setNumThreads(1)` to avoid CPU thread contention across DataLoader workers
"""
import io
import os
import pickle
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch

from BaseModel.core import DATASETS
from BaseModel.dataset import BaseDataset, open_lmdb

try:
    import cv2
except ImportError:
    cv2 = None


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
        img_size: Target size (H, W) or int. Default (1280, 1280) per DetectionBench.
        pipeline: Optional BaseModel transform pipeline.
        augment: Whether to apply lightweight training augmentations (horizontal flip).
        hflip_prob: Horizontal flip probability when augment=True.
        ram_mode: Optional RAM cache mode: None | "auto" | "jpeg" | "uint8".
        ram_limit_gb: Max raw uint8 RAM GB before auto-falling back to compressed JPEG RAM cache.
        jpeg_quality: JPEG quality when pre-resizing for `ram_mode="jpeg"`.
        return_uint8: If True, returns uint8 CHW tensor (3, H, W) so GPU handles /255.0 normalization.
        test_mode: Whether dataset is in test/eval mode.
    """

    def __init__(
        self,
        data_root: str,
        img_size: Union[int, Tuple[int, int]] = 1280,
        pipeline: Optional[Union[List[Dict[str, Any]], Callable]] = None,
        augment: bool = False,
        hflip_prob: float = 0.5,
        ram_mode: Optional[str] = None,
        ram_limit_gb: float = 1.5,
        jpeg_quality: int = 92,
        return_uint8: bool = False,
        test_mode: bool = False,
        **kwargs: Any,
    ):
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = (int(img_size[0]), int(img_size[1]))

        self.augment = bool(augment) and (not test_mode)
        self.hflip_prob = float(hflip_prob)
        self.ram_mode = str(ram_mode).lower() if ram_mode is not None else None
        self.ram_limit_gb = float(ram_limit_gb)
        self.jpeg_quality = int(jpeg_quality)
        self.return_uint8 = bool(return_uint8)

        self.env = None
        self.txn = None
        self._ram_uint8_imgs: Optional[torch.Tensor] = None
        self._ram_jpeg_buf: Optional[torch.Tensor] = None
        self._ram_jpeg_offsets: Optional[torch.Tensor] = None
        self._ram_targets: Optional[List[Dict[str, Any]]] = None

        super().__init__(data_root=data_root, pipeline=pipeline, test_mode=test_mode)

        if self.ram_mode in ("auto", "jpeg", "uint8") and len(self.data_infos) > 0:
            self._build_ram_cache()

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

    def _decode_bytes_to_rgb(self, raw_bytes: bytes, target_h: int, target_w: int) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Decode compressed image bytes to RGB uint8 ndarray resized to (target_h, target_w)."""
        if cv2 is not None:
            cv2.setNumThreads(1)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
                if orig_h != target_h or orig_w != target_w:
                    bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                return rgb, (orig_w, orig_h)

        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        orig_w, orig_h = image.size
        if (orig_w, orig_h) != (target_w, target_h):
            image = image.resize((target_w, target_h), Image.BILINEAR)
        return np.asarray(image, dtype=np.uint8), (orig_w, orig_h)

    def _build_ram_cache(self) -> None:
        """Pre-resize and cache all images into shared-memory RAM to eliminate disk/LMDB & resize bottlenecks."""
        target_h, target_w = self.img_size
        n = len(self.data_infos)
        est_gb = (n * target_h * target_w * 3) / (1024.0 ** 3)

        if self.ram_mode == "uint8":
            use_uint8 = True
        elif self.ram_mode == "jpeg":
            use_uint8 = False
        else:
            use_uint8 = est_gb <= self.ram_limit_gb

        rank = int(os.environ.get("RANK", "0"))
        if rank == 0:
            mode_str = f"uint8_ram ({est_gb:.2f} GB)" if use_uint8 else f"jpeg_ram (raw={est_gb:.2f} GB > {self.ram_limit_gb:.1f} GB)"
            print(f"[VisDroneBenchLMDBDataset] Caching {n} images ({target_h}x{target_w}) in shared RAM as {mode_str}...")

        self._init_db()
        targets: List[Dict[str, Any]] = []
        buf = torch.empty((n, target_h, target_w, 3), dtype=torch.uint8) if use_uint8 else None
        jpegs: Optional[List[bytes]] = None if use_uint8 else []
        enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality] if cv2 is not None else None

        for idx, info in enumerate(self.data_infos):
            raw = self.txn.get(info["lmdb_key"])
            if raw is None:
                self.txn = self.env.begin(write=False)
                raw = self.txn.get(info["lmdb_key"])
            sample = pickle.loads(raw)
            raw_bytes = sample["image"]

            boxes = np.asarray(sample.get("boxes", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
            labels = np.asarray(sample.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
            if boxes.ndim == 1:
                boxes = boxes.reshape(-1, 4)

            if cv2 is not None:
                cv2.setNumThreads(1)
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    bgr = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
                if orig_h != target_h or orig_w != target_w:
                    bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                    if not use_uint8:
                        ok, enc = cv2.imencode(".jpg", bgr, enc_params)
                        raw_bytes = enc.tobytes() if ok else raw_bytes
                if use_uint8:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    buf[idx].copy_(torch.from_numpy(rgb))
                else:
                    jpegs.append(raw_bytes)
            else:
                rgb, (orig_w, orig_h) = self._decode_bytes_to_rgb(raw_bytes, target_h, target_w)
                if use_uint8:
                    buf[idx].copy_(torch.from_numpy(rgb))
                else:
                    out_buf = io.BytesIO()
                    Image.fromarray(rgb).save(out_buf, format="JPEG", quality=self.jpeg_quality)
                    jpegs.append(out_buf.getvalue())

            targets.append(
                {
                    "boxes": boxes,
                    "labels": labels,
                    "orig_size": (orig_w, orig_h),
                    "filename": sample.get("filename", f"{idx}.jpg"),
                }
            )

        # Detach LMDB handles so worker processes rely solely on shared RAM
        self.env = None
        self.txn = None

        if buf is not None:
            buf.share_memory_()
            self._ram_uint8_imgs = buf
        else:
            offsets = torch.zeros(n + 1, dtype=torch.int64)
            total_bytes = 0
            for i, jb in enumerate(jpegs):
                total_bytes += len(jb)
                offsets[i + 1] = total_bytes
            flat_buf = torch.empty(total_bytes, dtype=torch.uint8)
            flat_np = flat_buf.numpy()
            for i, jb in enumerate(jpegs):
                s, e = int(offsets[i].item()), int(offsets[i + 1].item())
                flat_np[s:e] = np.frombuffer(jb, dtype=np.uint8)
            del jpegs
            flat_buf.share_memory_()
            offsets.share_memory_()
            self._ram_jpeg_buf = flat_buf
            self._ram_jpeg_offsets = offsets
        self._ram_targets = targets

        if rank == 0:
            if self._ram_jpeg_buf is not None:
                mb = self._ram_jpeg_buf.numel() / (1024.0 ** 2)
                print(f"[VisDroneBenchLMDBDataset] Cached {n} pre-resized JPEGs in shared RAM ({mb:.1f} MB).")
            else:
                print(f"[VisDroneBenchLMDBDataset] Cached {n} uint8 RGB tensors in shared RAM.")

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        """Fetch sample from shared-memory RAM cache or lazy-load from LMDB."""
        target_h, target_w = self.img_size

        if self._ram_targets is not None:
            t_info = self._ram_targets[idx]
            if self._ram_uint8_imgs is not None:
                rgb = self._ram_uint8_imgs[idx].numpy().copy()
            else:
                s = int(self._ram_jpeg_offsets[idx].item())
                e = int(self._ram_jpeg_offsets[idx + 1].item())
                jpeg_np = self._ram_jpeg_buf[s:e].numpy()
                if cv2 is not None:
                    cv2.setNumThreads(1)
                    bgr = cv2.imdecode(jpeg_np, cv2.IMREAD_COLOR)
                    if bgr is None:
                        bgr = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                    elif bgr.shape[0] != target_h or bgr.shape[1] != target_w:
                        bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                else:
                    rgb, _ = self._decode_bytes_to_rgb(jpeg_np.tobytes(), target_h, target_w)
            return {
                "rgb": rgb,
                "boxes": t_info["boxes"],
                "labels": t_info["labels"],
                "orig_size": t_info["orig_size"],
                "filename": t_info["filename"],
            }

        self._init_db()
        key_bytes = self.data_infos[idx]["lmdb_key"]
        raw = self.txn.get(key_bytes)
        if raw is None:
            self.txn = self.env.begin(write=False)
            raw = self.txn.get(key_bytes)
        sample = pickle.loads(raw)

        rgb, orig_size = self._decode_bytes_to_rgb(sample["image"], target_h, target_w)
        boxes = np.asarray(sample.get("boxes", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
        labels = np.asarray(sample.get("labels", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
        if boxes.ndim == 1:
            boxes = boxes.reshape(-1, 4)

        return {
            "rgb": rgb,
            "boxes": boxes,
            "labels": labels,
            "orig_size": orig_size,
            "filename": sample.get("filename", f"{idx}.jpg"),
        }

    def prepare_data(self, idx: int) -> Optional[Dict[str, Any]]:
        """Decode sample, apply optional flip, and format tensors (uint8 or float32)."""
        info = self.get_data_info(idx)
        rgb: np.ndarray = info["rgb"]
        boxes: np.ndarray = info["boxes"]
        labels: np.ndarray = info["labels"]

        if self.return_uint8:
            img_tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))  # uint8 (3, H, W)
        else:
            img_np = rgb.astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1)))

        boxes_t = torch.from_numpy(boxes.copy()).float() if len(boxes) > 0 else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.from_numpy(labels.copy()).long() if len(labels) > 0 else torch.zeros((0,), dtype=torch.long)

        if len(boxes_t) > 0:
            valid = (boxes_t[:, 2] > 0.0) & (boxes_t[:, 3] > 0.0) & (labels_t >= 0) & (labels_t < len(VISDRONE_CLASSES))
            boxes_t = boxes_t[valid].clamp(0.0, 1.0)
            labels_t = labels_t[valid]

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
