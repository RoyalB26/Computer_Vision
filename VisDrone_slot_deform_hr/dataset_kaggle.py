"""Kaggle-Optimized In-RAM Dataset Loader for VisDrone (eliminates GPU data starvation).

Key optimizations for Kaggle (4 vCPUs, 30 GB RAM, 1x/2x T4 GPUs):
  1. **100% In-RAM Caching (`ram_mode='auto'`)**:
     - If decoded `uint8` tensor `(N, H, W, 3)` fits within `ram_limit_gb` (default 8.5 GB/rank),
       decodes & resizes ALL images into shared `torch.uint8` RAM at startup -> 0 disk I/O,
       0 JPEG decode during training!
     - Otherwise (e.g. 6,471 train images @ 1280x1280 = 31.8 GB raw), pre-resizes & caches
       compressed JPEG bytes in RAM (~1.3 GB/rank) -> 0 disk/LMDB I/O and 0 `cv2.resize`
       during training.
  2. **4x Smaller PCIe & Shared-Memory Footprint (`return_uint8=True`)**:
     - Returns `uint8` CHW tensors `(3, H, W)` instead of `float32` (4.9 MB vs 19.6 MB/img).
     - Moves `uint8 -> float32 / 255.0` AND photometric/blur jitter onto the GPU!
  3. **Zero Heavy CPU Photometric/Blur Work**:
     - CPU workers only run fast `uint8` Mosaic4, Flip, and Scale/Crop with `cv2.setNumThreads(1)`
       to prevent OpenCV thread contention across DDP workers.
"""
from __future__ import annotations

import os
import pickle
import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import lmdb
import numpy as np
import torch

from BaseModel.core import DATASETS
from VisDrone_deformable_slot.dataset import VisDroneDualResLMDBDataset


@DATASETS.register_module(name="VisDroneKaggleRAMDataset", force=True)
class VisDroneKaggleRAMDataset(VisDroneDualResLMDBDataset):
    """In-RAM Kaggle Dataset returning `uint8` CHW tensors for zero CPU/PCIe starvation."""

    def __init__(
        self,
        *args,
        ram_mode: str = "auto",        # "auto" | "uint8" | "jpeg"
        ram_limit_gb: float = 1.5,     # Safe for 2-rank DDP + workers on 30GB Kaggle
        jpeg_quality: int = 92,
        return_uint8: bool = True,
        **kwargs,
    ):
        # Prevent parent VisDroneLMDBDataset from running its own cache_images pass
        kwargs["cache_images"] = None
        kwargs.setdefault("drone_aug", False)
        super().__init__(*args, **kwargs)

        self.ram_mode = str(ram_mode).lower()
        self.ram_limit_gb = float(ram_limit_gb)
        self.jpeg_quality = int(jpeg_quality)
        self.return_uint8 = bool(return_uint8)

        self._k_uint8_imgs: Optional[torch.Tensor] = None
        self._k_jpeg_buf: Optional[torch.Tensor] = None
        self._k_jpeg_offsets: Optional[torch.Tensor] = None
        self._k_targets: Optional[List[Dict[str, Any]]] = None

        if len(self.data_infos) > 0:
            self._build_kaggle_ram_cache()

    def _build_kaggle_ram_cache(self) -> None:
        h, w = self.cache_size
        n = len(self.data_infos)
        est_gb = (n * h * w * 3) / (1024.0 ** 3)

        if self.ram_mode == "uint8":
            use_uint8 = True
        elif self.ram_mode == "jpeg":
            use_uint8 = False
        else:
            use_uint8 = est_gb <= self.ram_limit_gb

        rank = int(os.environ.get("RANK", "0"))
        mode_str = f"uint8_ram ({est_gb:.2f} GB)" if use_uint8 else f"jpeg_ram (raw={est_gb:.2f} GB > {self.ram_limit_gb:.1f} GB)"
        if rank == 0:
            print(f"[VisDroneKaggleRAMDataset] Caching {n} images ({h}x{w}) into RAM as {mode_str}...")

        self._init_db()
        targets: List[Dict[str, Any]] = []
        if use_uint8:
            buf = torch.empty((n, h, w, 3), dtype=torch.uint8)
            jpegs = None
        else:
            buf = None
            jpegs = []

        enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        for idx, info in enumerate(self.data_infos):
            real_idx = info["lmdb_idx"]
            key = f"{real_idx:08d}".encode("ascii")
            byteflow = self.txn.get(key)
            data = pickle.loads(byteflow)
            raw_bytes = data["image"]

            # Extract compact numpy target dict
            t = self._build_target(data, key)
            t_np: Dict[str, Any] = {"_is_cxcywh": t.get("_is_cxcywh", True)}
            for k in ("counts", "boxes", "labels"):
                if k in t:
                    v = t[k]
                    t_np[k] = v.cpu().numpy() if isinstance(v, torch.Tensor) else v
            targets.append(t_np)

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = np.zeros((h, w, 3), dtype=np.uint8)
            if bgr.shape[0] != h or bgr.shape[1] != w:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                if not use_uint8:
                    ok, enc = cv2.imencode(".jpg", bgr, enc_params)
                    raw_bytes = enc.tobytes() if ok else raw_bytes

            if use_uint8:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                buf[idx].copy_(torch.from_numpy(rgb))
            else:
                jpegs.append(raw_bytes)

        # Detach LMDB references cleanly (do NOT close shared open_lmdb singleton)
        self.env = None
        self.txn = None

        if buf is not None:
            buf.share_memory_()
            self._k_uint8_imgs = buf
        else:
            # Pack all JPEG bytes into a single shared-memory ByteTensor so forkserver workers
            # share 1 copy per rank with ZERO pickle duplication!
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
            self._k_jpeg_buf = flat_buf
            self._k_jpeg_offsets = offsets
        self._k_targets = targets

        if rank == 0:
            if self._k_jpeg_buf is not None:
                mb = self._k_jpeg_buf.numel() / (1024.0 ** 2)
                print(f"[VisDroneKaggleRAMDataset] Cached {n} pre-resized JPEGs in shared RAM ({mb:.1f} MB).")
            else:
                print(f"[VisDroneKaggleRAMDataset] Cached {n} uint8 RGB tensors in shared RAM.")

    def _read_uint8_rgb_and_target(self, idx: int) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        cv2.setNumThreads(1)
        h, w = self.cache_size
        t_np = self._k_targets[idx]
        target: Dict[str, Any] = {"_is_cxcywh": t_np.get("_is_cxcywh", True)}
        for k in ("counts", "boxes", "labels"):
            if k in t_np:
                v = t_np[k]
                target[k] = torch.from_numpy(v) if isinstance(v, np.ndarray) else v

        if self._k_uint8_imgs is not None:
            return self._k_uint8_imgs[idx].numpy().copy(), target

        s = int(self._k_jpeg_offsets[idx].item())
        e = int(self._k_jpeg_offsets[idx + 1].item())
        img_np = self._k_jpeg_buf[s:e].numpy()
        bgr = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        if bgr is None:
            return np.zeros((h, w, 3), dtype=np.uint8), target
        if bgr.shape[0] != h or bgr.shape[1] != w:
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), target

    def _fast_augment_uint8(
        self,
        rgb: np.ndarray,
        target: Dict[str, Any],
        do_scale_crop: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h, w = rgb.shape[:2]
        boxes = target.get("boxes", torch.empty((0, 4), dtype=torch.float32)).clone()
        labels = target.get("labels", torch.empty((0,), dtype=torch.int64)).clone()

        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            if len(boxes) > 0:
                boxes[:, 0] = (1.0 - boxes[:, 0]).clamp(0.0, 1.0)

        if do_scale_crop and random.random() < 0.5:
            scale = random.uniform(0.8, 1.2)
            nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
            rgb_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            if scale >= 1.0:
                y0 = random.randint(0, nh - h)
                x0 = random.randint(0, nw - w)
                rgb = np.ascontiguousarray(rgb_s[y0 : y0 + h, x0 : x0 + w])
                if len(boxes) > 0:
                    cx = (boxes[:, 0] * nw - x0) / float(w)
                    cy = (boxes[:, 1] * nh - y0) / float(h)
                    bw = boxes[:, 2] * (nw / float(w))
                    bh = boxes[:, 3] * (nh / float(h))
                    x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
                    y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
                    x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
                    y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
                    nbw, nbh = x2 - x1, y2 - y1
                    keep = (nbw > (2.0 / w)) & (nbh > (2.0 / h))
                    boxes = torch.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, nbw, nbh], dim=-1)[keep]
                    labels = labels[keep]
            else:
                canvas = np.full((h, w, 3), 114, dtype=np.uint8)
                y0 = random.randint(0, h - nh)
                x0 = random.randint(0, w - nw)
                canvas[y0 : y0 + nh, x0 : x0 + nw] = rgb_s
                rgb = canvas
                if len(boxes) > 0:
                    cx = (boxes[:, 0] * nw + x0) / float(w)
                    cy = (boxes[:, 1] * nh + y0) / float(h)
                    bw = boxes[:, 2] * (nw / float(w))
                    bh = boxes[:, 3] * (nh / float(h))
                    boxes = torch.stack([cx, cy, bw, bh], dim=-1)

        img_u8 = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
        img = img_u8 if self.return_uint8 else img_u8.to(dtype=torch.float32).div_(255.0)

        counts = torch.zeros(self.num_classes, dtype=torch.float32)
        if len(labels) > 0:
            valid = labels[(labels >= 0) & (labels < self.num_classes)]
            if len(valid) > 0:
                counts = torch.bincount(valid, minlength=self.num_classes).float()

        return img, {
            "_is_cxcywh": True,
            "counts": counts,
            "boxes": boxes,
            "labels": labels,
        }

    def prepare_data(self, idx: int) -> Optional[Dict[str, Any]]:
        if self.augment and self.mosaic_prob > 0.0 and len(self.data_infos) >= 4 and random.random() < self.mosaic_prob:
            rgb, target = self._apply_mosaic4_uint8(idx)
            img, target = self._fast_augment_uint8(rgb, target, do_scale_crop=False)
            return {"image": img, "target": target}

        rgb, target = self._read_uint8_rgb_and_target(idx)
        if rgb is None:
            return None
        if self.augment:
            img, target = self._fast_augment_uint8(rgb, target, do_scale_crop=True)
        else:
            img_u8 = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
            img = img_u8 if self.return_uint8 else img_u8.to(dtype=torch.float32).div_(255.0)
        return {"image": img, "target": target}
