"""Slot-Guided Deformable High-Resolution Micro-Patch Injector (Full VisDrone_deformable_slot port).

Self-contained implementation for VisDrone_DetectionBench with strict FP32 / NaN protection:
  - _SEBlock & _ResSEBlock: Depthwise-separable Residual + Squeeze-and-Excitation with GroupNorm.
  - MicroPatchEncoder: GroupNorm CNN with optional ResSE + 4x4->8x8 Mini-FPN (`use_res_fpn=True`).
  - DeformableHighResPatchInjector (alias: DeformableHRPatchSampler):
      1. Selects Top-K foreground P3 locations via Slot Attention saliency + Uncertainty-Guided Routing
         + CenterNet-style 3x3 Local-Peak NMS.
      2. Predicts learned deformable center offsets (dx, dy) & adaptive scales (sx, sy).
      3. Samples K high-resolution RGB micro-patches (P x P) in a single batched `F.grid_sample`.
      4. Encodes micro-patches and injects Zero-Init scatter-add + 3x3 depthwise spread into P3.
      5. Optional 4x4 / 8x8 Sparse High-Res Sub-Head (`subhead_grid=8`) with context injection.
      6. `compute_patch_loss`: Class-weighted deformable offset + scale + optional patch_cls CE loss.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _ResSEBlock(nn.Module):
    """Depthwise-Separable Residual + SE block with GroupNorm for stable micro-patch encoding."""

    def __init__(self, channels: int, use_se: bool = True):
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.se = _SEBlock(channels) if use_se else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.se(self.conv(x)))


class MicroPatchEncoder(nn.Module):
    """Lightweight GroupNorm CNN encoding (B*K, 3, P, P) -> (B*K, out_dim) (+ optional 4x4/8x8 FPN map)."""

    def __init__(
        self,
        out_dim: int = 64,
        hidden_dim: int = 32,
        use_res_fpn: bool = True,
        fpn_out_size: int = 8,
    ):
        super().__init__()
        self.use_res_fpn = bool(use_res_fpn)
        self.fpn_out_size = int(fpn_out_size)
        g1 = min(8, hidden_dim)
        while hidden_dim % g1 != 0 and g1 > 1:
            g1 -= 1
        g2 = min(8, out_dim)
        while out_dim % g2 != 0 and g2 > 1:
            g2 -= 1

        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(g1, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, groups=hidden_dim, bias=False),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1, bias=False),
            nn.GroupNorm(g2, out_dim),
            nn.SiLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, groups=out_dim, bias=False),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            nn.GroupNorm(g2, out_dim),
            nn.SiLU(inplace=True),
        )
        if self.use_res_fpn:
            self.res16 = _ResSEBlock(hidden_dim)
            self.res8 = _ResSEBlock(out_dim)
            self.res4 = _ResSEBlock(out_dim)
            if self.fpn_out_size == 8:
                self.fpn_lat = nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False)
                self.fpn_fuse = _ResSEBlock(out_dim)
            else:
                self.fpn_lat = None
                self.fpn_fuse = None
        else:
            self.res16 = None
            self.res8 = None
            self.res4 = None
            self.fpn_lat = None
            self.fpn_fuse = None

        self.head = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        patches: torch.Tensor,
        return_spatial: bool = False,
    ):
        x16 = self.stem(patches)
        if self.res16 is not None:
            x16 = self.res16(x16)
        x8 = self.block1(x16)
        if self.res8 is not None:
            x8 = self.res8(x8)
        x4 = self.block2(x8)
        if self.res4 is not None:
            x4 = self.res4(x4)

        gap = x4.mean(dim=(2, 3))
        gmp = x4.amax(dim=(2, 3))
        emb = self.head(torch.cat([gap, gmp], dim=-1))
        if return_spatial:
            if self.fpn_out_size == 8:
                if self.fpn_lat is not None and self.fpn_fuse is not None:
                    up4 = F.interpolate(self.fpn_lat(x4), size=x8.shape[-2:], mode="bilinear", align_corners=False)
                    spatial = self.fpn_fuse(x8 + up4)
                else:
                    spatial = x8
            else:
                spatial = x4
            return emb, spatial
        return emb


class DeformableHighResPatchInjector(nn.Module):
    """Slot-Guided Deformable High-Res Micro-Patch Sampling & P3 Residual Injection."""

    def __init__(
        self,
        p3_channels: int = 64,
        num_classes: int = 10,
        num_patches: int = 256,
        patch_size: int = 32,
        base_patch_radius: float = 0.035,
        max_offset_cells: float = 1.5,
        class_focus_weights: Optional[List[float]] = None,
        spread_local_3x3: bool = True,
        patch_dropout: float = 0.1,
        use_uncertainty_routing: bool = True,
        uncertainty_floor: float = 0.2,
        use_sparse_subhead: bool = True,
        subhead_grid: int = 8,
        use_res_fpn: bool = True,
        use_patch_cls_loss: bool = True,
        reg_max: int = 16,
    ):
        super().__init__()
        self.p3_channels = int(p3_channels)
        self.num_classes = int(num_classes)
        self.num_patches = max(1, int(num_patches))
        self.patch_size = max(8, int(patch_size))
        self.base_patch_radius = float(base_patch_radius)
        self.max_offset_cells = float(max_offset_cells)
        self.spread_local_3x3 = bool(spread_local_3x3)
        self.use_uncertainty_routing = bool(use_uncertainty_routing)
        self.uncertainty_floor = float(uncertainty_floor)
        self.use_sparse_subhead = bool(use_sparse_subhead)
        self.use_res_fpn = bool(use_res_fpn)
        self.use_patch_cls_loss = bool(use_patch_cls_loss)
        self.reg_max = int(reg_max)
        self.sub_grid_size = int(subhead_grid) if int(subhead_grid) in (4, 8) else max(1, self.patch_size // 8)

        if class_focus_weights is None:
            class_focus_weights = [2.0, 2.0, 3.0, 0.3, 1.2, 1.5, 3.0, 3.0, 0.8, 2.0]
        assert len(class_focus_weights) == self.num_classes, (
            f"class_focus_weights len ({len(class_focus_weights)}) != num_classes ({self.num_classes})"
        )
        self.register_buffer(
            "class_weights",
            torch.tensor(class_focus_weights, dtype=torch.float32).view(1, self.num_classes, 1, 1),
            persistent=False,
        )

        # Deformable offset (dx, dy) and adaptive scale (sx, sy) predictors — zero-init
        self.offset_head = nn.Linear(self.p3_channels, 2)
        self.scale_head = nn.Linear(self.p3_channels, 2)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

        # Lightweight high-res RGB micro-patch encoder
        self.patch_encoder = MicroPatchEncoder(
            out_dim=self.p3_channels,
            hidden_dim=max(32 if self.use_res_fpn else 24, self.p3_channels // 2),
            use_res_fpn=self.use_res_fpn,
            fpn_out_size=self.sub_grid_size,
        )
        self.drop = nn.Dropout(patch_dropout)
        if self.use_patch_cls_loss:
            self.patch_cls_head = nn.Linear(self.p3_channels, self.num_classes)
        else:
            self.patch_cls_head = None

        # Zero-init projection back to P3 box/cls feature space
        self.box_proj = nn.Linear(self.p3_channels, self.p3_channels)
        self.cls_proj = nn.Linear(self.p3_channels, self.p3_channels)
        nn.init.zeros_(self.box_proj.weight)
        nn.init.zeros_(self.box_proj.bias)
        nn.init.zeros_(self.cls_proj.weight)
        nn.init.zeros_(self.cls_proj.bias)

        # Optional local 3x3 depthwise spread (identity-initialized)
        if self.spread_local_3x3:
            self.local_spread = nn.Conv2d(
                self.p3_channels, self.p3_channels, kernel_size=3, padding=1, groups=self.p3_channels, bias=False
            )
            nn.init.zeros_(self.local_spread.weight)
            with torch.no_grad():
                self.local_spread.weight[:, 0, 1, 1] = 1.0
        else:
            self.local_spread = None

        # Precompute base P x P sampling grid in [-1, 1]
        lin = torch.linspace(-1.0, 1.0, self.patch_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).view(1, 1, self.patch_size, self.patch_size, 2)
        self.register_buffer("base_grid", base_grid, persistent=False)

        # Optional 4x4 / 8x8 Sparse High-Res Sub-Head directly on MicroPatchEncoder's spatial map
        if self.use_sparse_subhead:
            g = self.sub_grid_size
            gn_groups = min(8, self.p3_channels)
            while self.p3_channels % gn_groups != 0 and gn_groups > 1:
                gn_groups -= 1
            u = ((torch.arange(g, dtype=torch.float32) + 0.5) / float(g)) * 2.0 - 1.0
            sgy, sgx = torch.meshgrid(u, u, indexing="ij")
            sub_grid_uv = torch.stack([sgx, sgy], dim=-1).view(1, 1, g * g, 2)
            self.register_buffer("sub_grid_uv", sub_grid_uv, persistent=False)

            self.sub_box_ctx = nn.Linear(self.p3_channels, self.p3_channels)
            self.sub_cls_ctx = nn.Linear(self.p3_channels, self.p3_channels)

            self.sub_box_refine = nn.Sequential(
                nn.Conv2d(self.p3_channels, self.p3_channels, kernel_size=3, padding=1, groups=self.p3_channels, bias=False),
                nn.Conv2d(self.p3_channels, self.p3_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn_groups, self.p3_channels),
                nn.SiLU(inplace=True),
            )
            self.sub_cls_refine = nn.Sequential(
                nn.Conv2d(self.p3_channels, self.p3_channels, kernel_size=3, padding=1, groups=self.p3_channels, bias=False),
                nn.Conv2d(self.p3_channels, self.p3_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn_groups, self.p3_channels),
                nn.SiLU(inplace=True),
            )
            self.sub_cv2 = nn.Conv2d(self.p3_channels, 4 * self.reg_max, kernel_size=1)
            self.sub_cv3 = nn.Conv2d(self.p3_channels, self.num_classes, kernel_size=1)
            nn.init.constant_(self.sub_cv2.bias, 1.0)
            nn.init.constant_(self.sub_cv3.bias, -4.5)

    def _select_topk_locations(
        self,
        attn_ori: torch.Tensor,
        h3: int,
        w3: int,
        k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-K P3 spatial indices using Slot Attention foreground & rare-class saliency."""
        bs = attn_ori.shape[0]
        n3 = h3 * w3
        k_target = int(k_override) if k_override is not None else self.num_patches
        k_eff = min(max(1, k_target), n3)

        attn_p3 = torch.nan_to_num(attn_ori[:, :, :n3].float(), nan=0.0, posinf=1.0, neginf=0.0).view(
            bs, self.num_classes + 1, h3, w3
        )
        cls_p3 = attn_p3[:, : self.num_classes, :, :].clamp(0.0, 1.0)
        fg_sal = (1.0 - attn_p3[:, -1, :, :]).clamp(0.0, 1.0)
        weighted_cls = (cls_p3 * self.class_weights).sum(dim=1)
        priority = fg_sal * (0.25 + weighted_cls)

        if self.use_uncertainty_routing:
            u_fg = (4.0 * fg_sal * (1.0 - fg_sal)).clamp(0.0, 1.0)
            q_cls = cls_p3 / (fg_sal.unsqueeze(1) + 1e-6)
            u_cls = (1.0 - q_cls.amax(dim=1)).clamp(0.0, 1.0)
            uncertainty = torch.maximum(u_fg, fg_sal * u_cls)
            fl = self.uncertainty_floor
            priority = priority * (fl + (1.0 - fl) * uncertainty)

        p_4d = priority.unsqueeze(1)
        is_peak = (p_4d == F.max_pool2d(p_4d, kernel_size=3, stride=1, padding=1)) & (p_4d > 0.0)
        peak_priority = torch.where(is_peak, p_4d, p_4d * 0.05).flatten(1)
        _, top_idx = torch.topk(peak_priority, k=k_eff, dim=1, sorted=False)

        raw_vals = torch.gather(priority.flatten(1), dim=1, index=top_idx)
        top_scores = torch.sigmoid(((raw_vals - 0.15) * 4.0).clamp(-20.0, 20.0))

        gy = (top_idx // w3).float()
        gx = (top_idx % w3).float()
        ref_x = ((gx + 0.5) / float(w3)) * 2.0 - 1.0
        ref_y = ((gy + 0.5) / float(h3)) * 2.0 - 1.0
        ref_xy = torch.stack([ref_x, ref_y], dim=-1)
        return top_idx, top_scores, ref_xy

    def forward(
        self,
        x_hr: torch.Tensor,
        p3_box: torch.Tensor,
        p3_cls: torch.Tensor,
        attn_ori: torch.Tensor,
        use_offset: bool = True,
        use_scale: bool = True,
        k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Sample deformable high-res micro-patches and inject residuals into P3 (box & cls)."""
        bs, c3, h3, w3 = p3_box.shape
        orig_dtype = p3_box.dtype
        device = p3_box.device

        # Run entire patch sampling, micro-encoder, sub-head, and patch_cls_head strictly in float32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            x_hr_f = torch.nan_to_num(x_hr.float(), nan=0.0, posinf=1.0, neginf=0.0)
            p3_box_f = torch.nan_to_num(p3_box.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            p3_cls_f = torch.nan_to_num(p3_cls.float(), nan=0.0, posinf=1e4, neginf=-1e4)

            # 1. Select Top-K foreground P3 locations guided by Slot Attention
            top_idx, top_scores, ref_xy = self._select_topk_locations(attn_ori, h3, w3, k_override=k_override)
            k_eff = top_idx.shape[1]

            # Gather P3 features at Top-K locations
            p3_flat = p3_box_f.flatten(2)
            gather_idx = top_idx.unsqueeze(1).expand(-1, c3, -1)
            p3_sel = torch.gather(p3_flat, dim=2, index=gather_idx).transpose(1, 2)  # (B, K, C3)

            # 2. Predict learned deformable center offsets & adaptive patch radii
            if use_offset:
                max_dx = (2.0 * self.max_offset_cells) / float(w3)
                max_dy = (2.0 * self.max_offset_cells) / float(h3)
                raw_off = torch.tanh(self.offset_head(p3_sel))
                delta_xy = torch.stack([raw_off[..., 0] * max_dx, raw_off[..., 1] * max_dy], dim=-1)
                centers_xy = (ref_xy + delta_xy).clamp(-1.0, 1.0)
            else:
                centers_xy = ref_xy

            if use_scale:
                scale_fac = 1.0 + 0.4 * torch.tanh(self.scale_head(p3_sel))
            else:
                scale_fac = torch.ones((bs, k_eff, 2), device=device, dtype=torch.float32)
            radii_xy = self.base_patch_radius * scale_fac

            # 3. Single batched GPU grid_sample
            grid = centers_xy[:, :, None, None, :] + self.base_grid * radii_xy[:, :, None, None, :]
            grid_packed = grid.view(bs, k_eff * self.patch_size, self.patch_size, 2)
            sampled_packed = F.grid_sample(
                x_hr_f,
                grid_packed,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            patches = (
                sampled_packed.view(bs, 3, k_eff, self.patch_size, self.patch_size)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .view(bs * k_eff, 3, self.patch_size, self.patch_size)
            )

            # 4. Encode micro-patches -> (B, K, C3) (+ optional 4x4/8x8 spatial feature map)
            if self.use_sparse_subhead:
                raw_emb, spatial_feat = self.patch_encoder(patches, return_spatial=True)
            else:
                raw_emb = self.patch_encoder(patches, return_spatial=False)
                spatial_feat = None
            raw_emb = torch.nan_to_num(raw_emb, nan=0.0, posinf=1e4, neginf=-1e4)
            patch_emb = self.drop(raw_emb.view(bs, k_eff, c3))
            gate = top_scores.unsqueeze(-1)

            delta_box = (self.box_proj(patch_emb) * gate).transpose(1, 2)
            delta_cls = (self.cls_proj(patch_emb) * gate).transpose(1, 2)

            # 5. Scatter-add sparse high-res residuals back onto P3 grid
            canvas_box = torch.zeros_like(p3_flat)
            canvas_cls = torch.zeros_like(p3_flat)
            canvas_box.scatter_add_(2, gather_idx, delta_box)
            canvas_cls.scatter_add_(2, gather_idx, delta_cls)

            map_box = canvas_box.view(bs, c3, h3, w3)
            map_cls = canvas_cls.view(bs, c3, h3, w3)
            if self.local_spread is not None:
                map_box = self.local_spread(map_box)
                map_cls = self.local_spread(map_cls)

            p3_box_out = torch.nan_to_num(p3_box_f + map_box, nan=0.0, posinf=1e4, neginf=-1e4).to(dtype=orig_dtype)
            p3_cls_out = torch.nan_to_num(p3_cls_f + map_cls, nan=0.0, posinf=1e4, neginf=-1e4).to(dtype=orig_dtype)

            # 6. Optional 4x4 / 8x8 Sparse High-Res Sub-Head
            sub_out: Dict[str, Any] = {}
            if self.use_sparse_subhead and spatial_feat is not None:
                g = int(spatial_feat.shape[-1])
                gg = g * g
                p3_cls_flat = p3_cls_f.flatten(2)
                p3_cls_sel = torch.gather(p3_cls_flat, dim=2, index=gather_idx).transpose(1, 2)

                ctx_box = self.sub_box_ctx(p3_sel).reshape(bs * k_eff, c3, 1, 1)
                ctx_cls = self.sub_cls_ctx(p3_cls_sel).reshape(bs * k_eff, c3, 1, 1)

                sub_box_feat = self.sub_box_refine(spatial_feat + ctx_box)
                sub_cls_feat = self.sub_cls_refine(spatial_feat + ctx_cls)

                sub_boxes_raw = (
                    self.sub_cv2(sub_box_feat)
                    .view(bs, k_eff, 4 * self.reg_max, gg)
                    .permute(0, 2, 1, 3)
                    .reshape(bs, 4 * self.reg_max, k_eff * gg)
                )
                sub_scores_raw = (
                    self.sub_cv3(sub_cls_feat)
                    .view(bs, k_eff, self.num_classes, gg)
                    .permute(0, 2, 1, 3)
                    .reshape(bs, self.num_classes, k_eff * gg)
                )

                # Clamp raw logits before casting back to orig_dtype to prevent FP16 overflow
                sub_boxes_raw = torch.nan_to_num(sub_boxes_raw, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
                sub_scores_raw = torch.nan_to_num(sub_scores_raw, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)

                sub_anchors_norm = (
                    centers_xy[:, :, None, :] + self.sub_grid_uv * radii_xy[:, :, None, :]
                ).clamp(-1.0, 1.0).reshape(bs, k_eff * gg, 2)
                sub_radii_norm = (
                    radii_xy[:, :, None, :].expand(-1, -1, gg, -1).reshape(bs, k_eff * gg, 2)
                )

                sub_out = {
                    "sub_boxes_raw": sub_boxes_raw.to(dtype=orig_dtype),
                    "sub_scores_raw": sub_scores_raw.to(dtype=orig_dtype),
                    "sub_anchors_norm": sub_anchors_norm,
                    "sub_radii_norm": sub_radii_norm,
                    "sub_grid_size": g,
                }

            patch_cls_logits = None
            if self.patch_cls_head is not None:
                patch_cls_logits = torch.nan_to_num(
                    self.patch_cls_head(patch_emb), nan=0.0, posinf=30.0, neginf=-30.0
                ).clamp(-30.0, 30.0)

        patch_info = {
            "ref_xy": ref_xy,
            "centers_xy": centers_xy,
            "radii_xy": radii_xy,
            "top_scores": top_scores,
            "top_idx": top_idx,
            "num_patches": k_eff,
            "grid_hw": (h3, w3),
            **sub_out,
        }
        if patch_cls_logits is not None:
            patch_info["patch_cls_logits"] = patch_cls_logits
        return p3_box_out, p3_cls_out, patch_info

    def compute_patch_loss(
        self,
        patch_info: Dict[str, Any],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
        reach_cells: float = 2.5,
        scale_padding: float = 1.35,
    ) -> Dict[str, torch.Tensor]:
        """Class-weighted deformable patch supervision (offset + adaptive scale + optional patch_cls CE)."""
        ref_xy = patch_info["ref_xy"].float()
        centers_xy = patch_info["centers_xy"].float()
        radii_xy = patch_info["radii_xy"].float()
        h3, w3 = patch_info["grid_hw"]
        device = ref_xy.device
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        bs, max_m, _ = gt_bboxes.shape
        if max_m == 0:
            out_zero = {"loss_patch": zero, "loss_patch_offset": zero, "loss_patch_scale": zero}
            if "patch_cls_logits" in patch_info:
                out_zero["loss_patch_cls"] = zero
            return out_zero

        with torch.amp.autocast(device_type=device.type, enabled=False):
            img_h, img_w = float(img_size[0]), float(img_size[1])
            valid = mask_gt.squeeze(-1).bool()
            lbls = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)

            gb = gt_bboxes.float()
            gt_cx_n = (0.5 * (gb[:, :, 0] + gb[:, :, 2]) / max(img_w, 1.0)).clamp(0.0, 1.0)
            gt_cy_n = (0.5 * (gb[:, :, 1] + gb[:, :, 3]) / max(img_h, 1.0)).clamp(0.0, 1.0)
            gt_w_n = ((gb[:, :, 2] - gb[:, :, 0]) / max(img_w, 1.0)).clamp(min=1e-4, max=1.0)
            gt_h_n = ((gb[:, :, 3] - gb[:, :, 1]) / max(img_h, 1.0)).clamp(min=1e-4, max=1.0)

            gt_xy = torch.stack([gt_cx_n * 2.0 - 1.0, gt_cy_n * 2.0 - 1.0], dim=-1)
            gt_wh = torch.stack([gt_w_n, gt_h_n], dim=-1)

            dx_c = (ref_xy[:, :, None, 0] - gt_xy[:, None, :, 0]) * (w3 * 0.5)
            dy_c = (ref_xy[:, :, None, 1] - gt_xy[:, None, :, 1]) * (h3 * 0.5)
            dist_cells = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-8)

            cw_flat = self.class_weights.view(self.num_classes)
            gt_cw = cw_flat[lbls].clamp(min=0.1)
            gt_sqrt_w = torch.sqrt(gt_cw)
            is_small_gt = (gt_w_n * gt_h_n) < ((32.0 / 1280.0) ** 2)
            small_boost = torch.where(is_small_gt, torch.full_like(gt_sqrt_w, 1.3), torch.ones_like(gt_sqrt_w))
            priority_denom = (gt_sqrt_w * small_boost).clamp(min=0.1)

            d_eff = dist_cells / priority_denom[:, None, :]
            in_reach = valid[:, None, :] & (dist_cells <= float(reach_cells))
            d_eff_masked = d_eff.masked_fill(~in_reach, 1e9)

            best_d, best_m = d_eff_masked.min(dim=-1)
            matched = best_d < 1e8

            if not matched.any():
                out_zero = {"loss_patch": zero, "loss_patch_offset": zero, "loss_patch_scale": zero}
                if "patch_cls_logits" in patch_info:
                    out_zero["loss_patch_cls"] = zero
                return out_zero

            m_idx2 = best_m.unsqueeze(-1).expand(-1, -1, 2)
            tgt_xy = torch.gather(gt_xy, dim=1, index=m_idx2)
            tgt_wh = torch.gather(gt_wh, dim=1, index=m_idx2)
            tgt_w = torch.gather(gt_sqrt_w, dim=1, index=best_m)

            max_dx = (2.0 * self.max_offset_cells) / float(w3)
            max_dy = (2.0 * self.max_offset_cells) / float(h3)
            tgt_dx = (tgt_xy[..., 0] - ref_xy[..., 0]).clamp(-max_dx, max_dx)
            tgt_dy = (tgt_xy[..., 1] - ref_xy[..., 1]).clamp(-max_dy, max_dy)
            pred_dx = centers_xy[..., 0] - ref_xy[..., 0]
            pred_dy = centers_xy[..., 1] - ref_xy[..., 1]

            err_off_x = F.smooth_l1_loss(pred_dx * (w3 * 0.5), tgt_dx * (w3 * 0.5), reduction="none", beta=0.5)
            err_off_y = F.smooth_l1_loss(pred_dy * (h3 * 0.5), tgt_dy * (h3 * 0.5), reduction="none", beta=0.5)
            per_pt_off = 0.5 * (err_off_x + err_off_y)

            pred_sc = radii_xy / max(self.base_patch_radius, 1e-6)
            tgt_sc = (tgt_wh * float(scale_padding) / max(self.base_patch_radius, 1e-6)).clamp(0.6, 1.4)
            per_pt_sc = F.smooth_l1_loss(pred_sc, tgt_sc, reduction="none", beta=0.25).mean(dim=-1)

            w_m = tgt_w[matched]
            w_sum = w_m.sum().clamp(min=1e-6)
            loss_off = (per_pt_off[matched] * w_m).sum() / w_sum
            loss_sc = (per_pt_sc[matched] * w_m).sum() / w_sum
            loss_patch = loss_off + 0.5 * loss_sc

            out_losses = {
                "loss_patch": loss_patch,
                "loss_patch_offset": loss_off,
                "loss_patch_scale": loss_sc,
            }
            if "patch_cls_logits" in patch_info:
                p_logits = torch.nan_to_num(
                    patch_info["patch_cls_logits"].float(), nan=0.0, posinf=30.0, neginf=-30.0
                ).clamp(-30.0, 30.0)
                tgt_cls = torch.gather(lbls, dim=1, index=best_m)
                ce_per_pt = F.cross_entropy(
                    p_logits.reshape(-1, self.num_classes),
                    tgt_cls.reshape(-1),
                    reduction="none",
                ).view(bs, -1)
                out_losses["loss_patch_cls"] = (ce_per_pt[matched] * w_m).sum() / w_sum

        return out_losses


# Backward-compatible alias for VisDrone_DetectionBench imports
DeformableHRPatchSampler = DeformableHighResPatchInjector
