
import os
import sys

# Add project root to sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from typing import Any, Dict, List, Tuple
import math
import random
import numpy as np
import torch
from BaseModel.core.registrar import TRANSFORMS


@TRANSFORMS.register_module("Action_Slot_Transform")
class Action_Slot_Transform:
    """Chuẩn hóa video clip và background mask; hỗ trợ truyền uint8 lên GPU để giảm 4x băng thông."""

    def __init__(
        self,
        video_size: Tuple[int, int] = (256, 768),
        mask_size: Tuple[int, int] = (32, 96),
        normalize_on_gpu: bool = True,
        is_train: bool = False,
        color_jitter_prob: float = 0.8,
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        grayscale_prob: float = 0.1,
        erasing_prob: float = 0.25,
    ):
        self.video_size = tuple(video_size)
        self.mask_size = tuple(mask_size)
        self.normalize_on_gpu = normalize_on_gpu
        self.is_train = bool(is_train)
        self.color_jitter_prob = float(color_jitter_prob)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.grayscale_prob = float(grayscale_prob)
        self.erasing_prob = float(erasing_prob)

    def _augment_video(self, video: torch.Tensor) -> torch.Tensor:
        """Apply temporally consistent, geometry-preserving augmentation on (T, 3, H, W) uint8/float tensor."""
        was_uint8 = video.dtype == torch.uint8
        x = video.float().div_(255.0) if was_uint8 else video.clone().float()

        if self.color_jitter_prob > 0.0 and random.random() < self.color_jitter_prob:
            if self.brightness > 0.0:
                b = random.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
                x = x * b
            if self.contrast > 0.0:
                c = random.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
                mean = x.mean(dim=(-2, -1), keepdim=True)
                x = (x - mean) * c + mean
            if self.saturation > 0.0 and x.shape[1] == 3:
                s = random.uniform(max(0.0, 1.0 - self.saturation), 1.0 + self.saturation)
                gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                x = (x - gray) * s + gray

        if self.grayscale_prob > 0.0 and x.shape[1] == 3 and random.random() < self.grayscale_prob:
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = gray.expand_as(x).clone()

        x = x.clamp_(0.0, 1.0)

        if self.erasing_prob > 0.0 and random.random() < self.erasing_prob:
            _, _, h, w = x.shape
            area = h * w
            target_area = random.uniform(0.02, 0.08) * area
            aspect = random.uniform(0.5, 2.0)
            eh = min(h, max(1, int(round(math.sqrt(target_area * aspect)))))
            ew = min(w, max(1, int(round(math.sqrt(target_area / aspect)))))
            top = random.randint(0, max(0, h - eh))
            left = random.randint(0, max(0, w - ew))
            x[:, :, top:top + eh, left:left + ew] = 0.45

        if was_uint8:
            return x.mul_(255.0).round_().to(torch.uint8)
        return x

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        inputs = data.get("inputs")
        if isinstance(inputs, torch.Tensor):
            if inputs.shape[-2:] != self.video_size:
                import torchvision.transforms.functional as TF
                from torchvision.transforms import InterpolationMode
                inputs = TF.resize(inputs, list(self.video_size), interpolation=InterpolationMode.BILINEAR, antialias=False)
            if self.is_train:
                inputs = self._augment_video(inputs)
            if not self.normalize_on_gpu and inputs.dtype == torch.uint8:
                inputs = inputs.float().mul_(1.0 / (255.0 * 0.225)).add_(-0.45 / 0.225)
            data["inputs"] = inputs
        elif inputs:
            tensor = self.process_videos(inputs)
            data["inputs"] = tensor

        targets = data.get("targets", {})
        bg_seg = targets.get("bg_seg")
        if isinstance(bg_seg, torch.Tensor):
            if bg_seg.shape[-2:] != self.mask_size:
                import torchvision.transforms.functional as TF
                from torchvision.transforms import InterpolationMode
                bg_seg = TF.resize(bg_seg, list(self.mask_size), interpolation=InterpolationMode.NEAREST)
            if bg_seg.dtype == torch.uint8:
                bg_seg = bg_seg.float().div_(255.0)
            targets["bg_seg"] = bg_seg
        elif bg_seg:
            targets["bg_seg"] = self.process_masks(bg_seg)

        return data

    def process_videos(self, data: List[Any]) -> torch.Tensor:
        """Fallback path cho danh sách PIL.Image/ndarray: resize ở uint8 trước khi chuẩn hóa."""
        from PIL import Image
        import torchvision.transforms.functional as TF

        target_h, target_w = self.video_size
        arr = np.empty((len(data), target_h, target_w, 3), dtype=np.uint8)
        for i, img in enumerate(data):
            if isinstance(img, Image.Image):
                if img.size != (target_w, target_h):
                    img = img.resize((target_w, target_h), Image.BILINEAR)
                arr[i] = np.asarray(img, dtype=np.uint8)
            else:
                np_img = img.cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
                if np_img.shape[:2] != (target_h, target_w):
                    im_pil = Image.fromarray(np_img.astype(np.uint8, copy=False)).resize((target_w, target_h), Image.BILINEAR)
                    arr[i] = np.asarray(im_pil, dtype=np.uint8)
                else:
                    arr[i] = np_img

        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        if self.is_train:
            tensor = self._augment_video(tensor)
        if not self.normalize_on_gpu:
            tensor = tensor.float().mul_(1.0 / (255.0 * 0.225)).add_(-0.45 / 0.225)
        return tensor

    def process_masks(self, data: List[Any]) -> torch.Tensor:
        """Fallback path cho danh sách background mask (T_mask, 1, 32, 96)."""
        from PIL import Image

        target_h, target_w = self.mask_size
        arr = np.empty((len(data), 1, target_h, target_w), dtype=np.uint8)
        for i, m in enumerate(data):
            if isinstance(m, Image.Image):
                if m.size != (target_w, target_h):
                    m = m.resize((target_w, target_h), Image.NEAREST)
                arr[i, 0] = np.asarray(m, dtype=np.uint8)
            else:
                np_m = np.squeeze(m.cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m))
                if np_m.shape[:2] != (target_h, target_w):
                    m_pil = Image.fromarray(np_m.astype(np.uint8, copy=False)).resize((target_w, target_h), Image.NEAREST)
                    arr[i, 0] = np.asarray(m_pil, dtype=np.uint8)
                else:
                    arr[i, 0] = np_m

        return torch.from_numpy(arr).float().div_(255.0)


    