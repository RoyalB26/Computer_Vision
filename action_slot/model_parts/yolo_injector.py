"""Sparse Keyframe YOLOv11 Feature Injector for Action-Slot Value Branch (Direction 1).

Runs a frozen pretrained YOLOv11n backbone + PANet neck on sparse video keyframes
(e.g. every 4 frames: 4x lower FLOPs than dense frame-by-frame) and injects projected
P4+P5 object-appearance features into SlotAttention's Value (`v`) tensor via a
zero-initialized learnable gate. Keeping Key (`k`) purely X3D-driven preserves
motion-based localization while giving the classifier crisp object-type & density cues.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from yolo.yolov11 import YOLOv11


def _resolve_yolo_weights(weights_path: Optional[str]) -> Optional[str]:
    if not weights_path:
        return None
    if os.path.isfile(weights_path):
        return weights_path
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cand = os.path.join(root_dir, weights_path)
    if os.path.isfile(cand):
        return cand
    return weights_path


class SparseYOLOValueInjector(nn.Module):
    """Frozen sparse-keyframe YOLOv11n (backbone + neck) -> gated Value residual (B, N, D)."""

    def __init__(
        self,
        slot_dim: int = 256,
        weights_path: str = "yolo11n.pt",
        keyframe_stride: int = 4,
        proj_dim: int = 128,
        use_fp16: bool = True,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.use_fp16 = bool(use_fp16)

        resolved_w = _resolve_yolo_weights(weights_path)
        yolo_full = YOLOv11(nc=80, weights=resolved_w)
        # Keep only backbone + PANet neck (drop Detect head to save params & FLOPs)
        self.yolo_backbone = yolo_full.backbone
        self.yolo_neck = yolo_full.neck

        for p in self.yolo_backbone.parameters():
            p.requires_grad = False
        for p in self.yolo_neck.parameters():
            p.requires_grad = False
        self.yolo_backbone.eval()
        self.yolo_neck.eval()

        # P4 (128ch, //16) + P5 (256ch, //32) = 384ch -> slot_dim
        self.proj = nn.Sequential(
            nn.Conv2d(384, proj_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=proj_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(proj_dim, slot_dim, kernel_size=1, bias=True),
        )
        # Zero-init channel gate so training starts identically to the X3D baseline
        self.gate = nn.Parameter(torch.zeros(1, 1, slot_dim))

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep frozen YOLO BN running stats in eval mode
        self.yolo_backbone.eval()
        self.yolo_neck.eval()
        return self

    def forward(
        self,
        videos_01: torch.Tensor,
        target_thw: Tuple[int, int, int],
    ) -> torch.Tensor:
        """Extract sparse-keyframe YOLO features and return Value residual (B, T*H*W, slot_dim).

        Args:
            videos_01: RGB video tensor in [0, 1] of shape (B, T, 3, H_in, W_in).
            target_thw: Target spatiotemporal feature grid (T_f, H_f, W_f) matching X3D output.
        """
        B, T, C, H_in, W_in = videos_01.shape
        T_f, H_f, W_f = target_thw

        # Subsample keyframes: (B, K, 3, H_in, W_in) -> (B*K, 3, H_in, W_in)
        kf = videos_01[:, :: self.keyframe_stride]
        K = kf.shape[1]
        kf_flat = kf.reshape(B * K, C, H_in, W_in)

        amp_enabled = self.use_fp16 and kf_flat.is_cuda
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                feat4, feat6, feat10 = self.yolo_backbone(kf_flat)
                _, p4, p5 = self.yolo_neck(feat4, feat6, feat10)

            p4_pool = F.adaptive_avg_pool2d(p4.float(), (H_f, W_f))
            p5_pool = (
                p5.float()
                if p5.shape[-2:] == (H_f, W_f)
                else F.adaptive_avg_pool2d(p5.float(), (H_f, W_f))
            )
            yolo_feat = torch.cat([p4_pool, p5_pool], dim=1)  # (B*K, 384, H_f, W_f)

        # Trainable projection
        proj = self.proj(yolo_feat)  # (B*K, slot_dim, H_f, W_f)
        proj = proj.view(B, K, self.slot_dim, H_f, W_f).permute(0, 2, 1, 3, 4)  # (B, D, K, H_f, W_f)

        # Temporal interpolation from K keyframes to T_f frames
        if K != T_f:
            proj = F.interpolate(proj, size=(T_f, H_f, W_f), mode="trilinear", align_corners=False)

        # Reshape to token sequence (B, T_f*H_f*W_f, slot_dim) and apply learnable gate
        tokens = proj.permute(0, 2, 3, 4, 1).reshape(B, T_f * H_f * W_f, self.slot_dim)
        return tokens * torch.tanh(self.gate)
