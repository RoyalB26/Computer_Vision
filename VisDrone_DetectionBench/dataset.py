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
        mosaic_prob: float = 0.0,
        scale: float = 0.3,
        translate: float = 0.1,
        erasing: float = 0.0,
        ram_mode: Optional[str] = None,
        ram_limit_gb: float = 1.5,
        jpeg_quality: int = 92,
        return_uint8: bool = False,
        return_hwc: bool = False,
        test_mode: bool = False,
        **kwargs: Any,
    ):
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = (int(img_size[0]), int(img_size[1]))

        self.augment = bool(augment) and (not test_mode)
        self.hflip_prob = float(hflip_prob)
        init_mp = float(mosaic_prob) if self.augment else 0.0
        # Shared-memory scalar so CloseMosaicHook propagates immediately to persistent_workers
        self._mosaic_prob_shared = torch.tensor([init_mp], dtype=torch.float32).share_memory_()
        self.scale_gain = float(scale) if self.augment else 0.0
        self.translate_gain = float(translate) if self.augment else 0.0
        self.erasing_prob = float(erasing) if self.augment else 0.0
        self.ram_mode = str(ram_mode).lower() if ram_mode is not None else None
        self.ram_limit_gb = float(ram_limit_gb)
        self.jpeg_quality = int(jpeg_quality)
        self.return_uint8 = bool(return_uint8)
        self.return_hwc = bool(return_hwc)

        self.env = None
        self.txn = None
        self._ram_uint8_imgs: Optional[torch.Tensor] = None
        self._ram_jpeg_buf: Optional[torch.Tensor] = None
        self._ram_jpeg_offsets: Optional[torch.Tensor] = None
        self._ram_targets: Optional[List[Dict[str, Any]]] = None

        super().__init__(data_root=data_root, pipeline=pipeline, test_mode=test_mode)

        if self.ram_mode in ("auto", "jpeg", "uint8") and len(self.data_infos) > 0:
            self._build_ram_cache()

    @property
    def mosaic_prob(self) -> float:
        return float(self._mosaic_prob_shared[0].item())

    @mosaic_prob.setter
    def mosaic_prob(self, value: float) -> None:
        self._mosaic_prob_shared[0] = float(value)

    def _mosaic4(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], str]:
        """4-image Ultralytics-style Mosaic in fast uint8 NumPy."""
        h, w = self.img_size
        yc = random.randint(int(h * 0.25), int(h * 0.75))
        xc = random.randint(int(w * 0.25), int(w * 0.75))

        n_ds = len(self.data_infos)
        indices = [idx] + [random.randint(0, n_ds - 1) for _ in range(3)]
        canvas = np.full((h, w, 3), 114, dtype=np.uint8)
        all_boxes: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        orig_size = (w, h)
        filename = f"{idx}.jpg"

        for i, s_idx in enumerate(indices):
            info = self.get_data_info(s_idx)
            rgb = info["rgb"]
            ih, iw = rgb.shape[:2]
            if i == 0:
                orig_size = info["orig_size"]
                filename = info["filename"]

            if i == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - iw, 0), max(yc - ih, 0), xc, yc
                x1b, y1b, x2b, y2b = iw - (x2a - x1a), ih - (y2a - y1a), iw, ih
            elif i == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - ih, 0), min(xc + iw, w), yc
                x1b, y1b, x2b, y2b = 0, ih - (y2a - y1a), min(iw, x2a - x1a), ih
            elif i == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - iw, 0), yc, xc, min(w, yc + ih) if False else min(h, yc + ih)
                x1b, y1b, x2b, y2b = iw - (x2a - x1a), 0, iw, min(ih, y2a - y1a)
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + iw, w), min(h, yc + ih)
                x1b, y1b, x2b, y2b = 0, 0, min(iw, x2a - x1a), min(ih, y2a - y1a)

            canvas[y1a:y2a, x1a:x2a] = rgb[y1b:y2b, x1b:x2b]
            padw = x1a - x1b
            padh = y1a - y1b

            b = info["boxes"]
            l = info["labels"]
            if len(b) > 0:
                # normalized cxcywh -> pixel xyxy on canvas
                x1 = np.clip((b[:, 0] - b[:, 2] * 0.5) * iw + padw, 0.0, float(w))
                y1 = np.clip((b[:, 1] - b[:, 3] * 0.5) * ih + padh, 0.0, float(h))
                x2 = np.clip((b[:, 0] + b[:, 2] * 0.5) * iw + padw, 0.0, float(w))
                y2 = np.clip((b[:, 1] + b[:, 3] * 0.5) * ih + padh, 0.0, float(h))
                bw = x2 - x1
                bh = y2 - y1
                keep = (bw >= 2.0) & (bh >= 2.0)
                if np.any(keep):
                    cx = ((x1[keep] + x2[keep]) * 0.5) / float(w)
                    cy = ((y1[keep] + y2[keep]) * 0.5) / float(h)
                    all_boxes.append(np.stack([cx, cy, bw[keep] / float(w), bh[keep] / float(h)], axis=-1).astype(np.float32))
                    all_labels.append(l[keep].astype(np.int64))

        boxes_out = np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 4), dtype=np.float32)
        labels_out = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
        return canvas, boxes_out, labels_out, orig_size, filename

    def _random_scale_translate(
        self, rgb: np.ndarray, boxes: np.ndarray, labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ultralytics-style random scale & translate in uint8 OpenCV."""
        if cv2 is None or (self.scale_gain <= 0.0 and self.translate_gain <= 0.0):
            return rgb, boxes, labels
        h, w = rgb.shape[:2]
        s = random.uniform(max(0.2, 1.0 - self.scale_gain), 1.0 + self.scale_gain)
        tx = random.uniform(-self.translate_gain, self.translate_gain) * w
        ty = random.uniform(-self.translate_gain, self.translate_gain) * h
        # Scale around image center + translate
        M = np.array(
            [[s, 0.0, (1.0 - s) * w * 0.5 + tx], [0.0, s, (1.0 - s) * h * 0.5 + ty]],
            dtype=np.float32,
        )
        cv2.setNumThreads(1)
        out_rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        if len(boxes) == 0:
            return out_rgb, boxes, labels

        x1 = np.clip((boxes[:, 0] - boxes[:, 2] * 0.5) * w * s + M[0, 2], 0.0, float(w))
        y1 = np.clip((boxes[:, 1] - boxes[:, 3] * 0.5) * h * s + M[1, 2], 0.0, float(h))
        x2 = np.clip((boxes[:, 0] + boxes[:, 2] * 0.5) * w * s + M[0, 2], 0.0, float(w))
        y2 = np.clip((boxes[:, 1] + boxes[:, 3] * 0.5) * h * s + M[1, 2], 0.0, float(h))
        bw = x2 - x1
        bh = y2 - y1
        keep = (bw >= 2.0) & (bh >= 2.0)
        if not np.any(keep):
            return out_rgb, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        new_boxes = np.stack(
            [((x1[keep] + x2[keep]) * 0.5) / w, ((y1[keep] + y2[keep]) * 0.5) / h, bw[keep] / w, bh[keep] / h],
            axis=-1,
        ).astype(np.float32)
        return out_rgb, new_boxes, labels[keep]

    def _random_erasing(self, rgb: np.ndarray) -> np.ndarray:
        """Fast uint8 Random Erasing (matching DetectionBench erasing=0.4)."""
        if self.erasing_prob <= 0.0 or random.random() >= self.erasing_prob:
            return rgb
        h, w = rgb.shape[:2]
        area = h * w
        target_area = random.uniform(0.02, 0.2) * area
        aspect = random.uniform(0.3, 3.3)
        eh = min(h, max(1, int(round((target_area * aspect) ** 0.5))))
        ew = min(w, max(1, int(round((target_area / aspect) ** 0.5))))
        y0 = random.randint(0, max(0, h - eh))
        x0 = random.randint(0, max(0, w - ew))
        out = rgb.copy()
        out[y0 : y0 + eh, x0 : x0 + ew] = 114
        return out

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
        """Decode sample, apply DetectionBench augmentations (Mosaic4/Scale/Translate/Flip/Erasing), and format tensors."""
        if self.augment and self.mosaic_prob > 0.0 and len(self.data_infos) >= 4 and random.random() < self.mosaic_prob:
            rgb, boxes, labels, orig_size, filename = self._mosaic4(idx)
        else:
            info = self.get_data_info(idx)
            rgb = info["rgb"]
            boxes = info["boxes"]
            labels = info["labels"]
            orig_size = info["orig_size"]
            filename = info["filename"]

        if self.augment:
            rgb, boxes, labels = self._random_scale_translate(rgb, boxes, labels)
            rgb = self._random_erasing(rgb)

        if self.return_uint8:
            if self.return_hwc:
                # Zero-copy uint8 HWC tensor (GPU permutes HWC->CHW in <0.1ms!)
                img_tensor = torch.from_numpy(rgb if rgb.flags["C_CONTIGUOUS"] else np.ascontiguousarray(rgb))
            else:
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
            flip_dim = 1 if (self.return_uint8 and self.return_hwc) else 2
            img_tensor = torch.flip(img_tensor, dims=[flip_dim])
            if len(boxes_t) > 0:
                boxes_t[:, 0] = 1.0 - boxes_t[:, 0]

        return {
            "image": img_tensor,
            "target": {
                "boxes": boxes_t,
                "labels": labels_t,
                "orig_size": orig_size,
                "filename": filename,
            },
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stack images into (B, 3, H, W) and keep variable-length target dicts as a list."""
        images = torch.stack([b["image"] for b in batch], dim=0)
        targets = [b["target"] for b in batch]
        return {"image": images, "target": targets}
