"""Deformable High-Res Micro-Patch Sampler & Controlled Fusion (Blocks 2 & 3).

Paper-focused design:
  - Uses guidance map (Slot Attention by default; supports 'slot', 'slot_no_unc',
    'slot_uniform_cls', 'conf', 'uniform', 'random' for clean ablations) + 3x3 Peak NMS
    to select Top-K salient P3 reference points.
  - Predicts learned deformable center offsets (dx, dy) & adaptive scales (sx, sy).
  - Samples K high-resolution RGB micro-patches (P x P) directly from the original HR image
    in ONE batched `F.grid_sample` call (end-to-end differentiable).
  - Encodes patches with a lightweight GroupNorm Micro-CNN and injects residuals into P3
    with LayerScale + Stochastic Branch Drop so P3/P4/P5 baseline never degrades.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class MicroPatchEncoder(nn.Module):
    """Lightweight GroupNorm Depthwise-Separable CNN: (B*K, 3, P, P) -> (B*K, out_dim)."""

    def __init__(self, out_dim: int = 64, hidden_dim: int = 32):
        super().__init__()
        g1 = min(8, hidden_dim)
        g2 = min(8, out_dim)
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
        self.head = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(
        self, patches: torch.Tensor, return_spatial: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.block2(self.block1(self.stem(patches)))
        gap = x.mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        emb = self.head(torch.cat([gap, gmp], dim=-1))
        if return_spatial:
            return emb, x
        return emb


class DeformableHRPatchSampler(nn.Module):
    """Slot-Guided Deformable High-Res Micro-Patch Sampler with Controlled P3 Fusion."""

    def __init__(
        self,
        p3_channels: int = 64,
        num_classes: int = 10,
        num_patches: int = 192,
        patch_size: int = 32,
        base_patch_radius: float = 0.035,
        max_offset_cells: float = 1.5,
        class_focus_weights: Optional[List[float]] = None,
        use_uncertainty_routing: bool = True,
        uncertainty_floor: float = 0.2,
        spread_local_3x3: bool = True,
        patch_dropout: float = 0.1,
        branch_drop_prob: float = 0.2,
        layer_scale_init: float = 0.1,
        use_patch_cls_loss: bool = True,
        use_sparse_subhead: bool = True,
        reg_max: int = 16,
        sub_grid_size: int = 4,
    ):
        super().__init__()
        self.p3_channels = int(p3_channels)
        self.num_classes = int(num_classes)
        self.num_patches = max(1, int(num_patches))
        self.patch_size = max(8, int(patch_size))
        self.base_patch_radius = float(base_patch_radius)
        self.max_offset_cells = float(max_offset_cells)
        self.use_uncertainty_routing = bool(use_uncertainty_routing)
        self.uncertainty_floor = float(uncertainty_floor)
        self.spread_local_3x3 = bool(spread_local_3x3)
        self.branch_drop_prob = float(branch_drop_prob)
        self.use_patch_cls_loss = bool(use_patch_cls_loss)
        self.use_sparse_subhead = bool(use_sparse_subhead)
        self.reg_max = int(reg_max)
        self.sub_grid_size = max(2, int(sub_grid_size))

        if class_focus_weights is None:
            class_focus_weights = [2.0, 2.0, 3.0, 0.3, 1.2, 1.5, 3.0, 3.0, 0.8, 2.0]
        assert len(class_focus_weights) == num_classes
        self.register_buffer(
            "class_weights",
            torch.tensor(class_focus_weights, dtype=torch.float32).view(1, num_classes, 1, 1),
            persistent=False,
        )

        # Learned deformable offset (dx, dy) and adaptive scale (sx, sy)
        self.offset_head = nn.Linear(p3_channels, 2)
        self.scale_head = nn.Linear(p3_channels, 2)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)

        # Lightweight HR micro-patch encoder
        self.patch_encoder = MicroPatchEncoder(out_dim=p3_channels, hidden_dim=max(32, p3_channels // 2))
        self.drop = nn.Dropout(patch_dropout)
        self.patch_cls_head = nn.Linear(p3_channels, num_classes) if self.use_patch_cls_loss else None

        # Zero-init projections + LayerScale to prevent overpowering P3 features
        self.box_proj = nn.Linear(p3_channels, p3_channels)
        self.cls_proj = nn.Linear(p3_channels, p3_channels)
        nn.init.zeros_(self.box_proj.weight)
        nn.init.zeros_(self.box_proj.bias)
        nn.init.zeros_(self.cls_proj.weight)
        nn.init.zeros_(self.cls_proj.bias)
        self.gamma_box = nn.Parameter(torch.full((1, p3_channels, 1, 1), float(layer_scale_init)))
        self.gamma_cls = nn.Parameter(torch.full((1, p3_channels, 1, 1), float(layer_scale_init)))

        if self.spread_local_3x3:
            self.local_spread = nn.Conv2d(p3_channels, p3_channels, kernel_size=3, padding=1, groups=p3_channels, bias=False)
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

        # Optional 4x4 Sparse High-Res Sub-Head directly on each patch's spatial map (torch.cat to Detect head)
        if self.use_sparse_subhead:
            gn = min(8, p3_channels)
            self.sub_box_ctx = nn.Linear(p3_channels, p3_channels)
            self.sub_cls_ctx = nn.Linear(p3_channels, p3_channels)
            self.sub_box_refine = nn.Sequential(
                nn.Conv2d(p3_channels, p3_channels, kernel_size=3, padding=1, groups=p3_channels, bias=False),
                nn.Conv2d(p3_channels, p3_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn, p3_channels),
                nn.SiLU(inplace=True),
            )
            self.sub_cls_refine = nn.Sequential(
                nn.Conv2d(p3_channels, p3_channels, kernel_size=3, padding=1, groups=p3_channels, bias=False),
                nn.Conv2d(p3_channels, p3_channels, kernel_size=1, bias=False),
                nn.GroupNorm(gn, p3_channels),
                nn.SiLU(inplace=True),
            )
            self.sub_cv2 = nn.Conv2d(p3_channels, 4 * self.reg_max, kernel_size=1)
            self.sub_cv3 = nn.Conv2d(p3_channels, num_classes, kernel_size=1)
            nn.init.constant_(self.sub_cv2.bias, 1.0)
            nn.init.constant_(self.sub_cv3.bias, -5.0)

            g = self.sub_grid_size
            sub_lin = (torch.arange(g, dtype=torch.float32) + 0.5) / float(g) * 2.0 - 1.0
            sy, sx = torch.meshgrid(sub_lin, sub_lin, indexing="ij")
            sub_grid_uv = torch.stack([sx, sy], dim=-1).view(1, 1, g * g, 2)
            self.register_buffer("sub_grid_uv", sub_grid_uv, persistent=False)
        else:
            self.sub_box_ctx = None
            self.sub_cls_ctx = None
            self.sub_box_refine = None
            self.sub_cls_refine = None
            self.sub_cv2 = None
            self.sub_cv3 = None

    def _select_topk_locations(
        self,
        h3: int,
        w3: int,
        bs: int,
        device: torch.device,
        attn_ori: Optional[torch.Tensor] = None,
        conf_map: Optional[torch.Tensor] = None,
        guidance_mode: str = "slot",
        k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-K P3 reference locations under the requested guidance mode."""
        n3 = h3 * w3
        k_eff = min(int(k_override) if k_override is not None else self.num_patches, n3)

        if guidance_mode == "uniform":
            side = max(1, int(round(k_eff ** 0.5)))
            ys = torch.linspace(0, h3 - 1, side, device=device).long()
            xs = torch.linspace(0, w3 - 1, max(1, (k_eff + side - 1) // side), device=device).long()
            gy_g, gx_g = torch.meshgrid(ys, xs, indexing="ij")
            idx_1d = (gy_g * w3 + gx_g).reshape(-1)[:k_eff]
            if len(idx_1d) < k_eff:
                pad = torch.arange(k_eff - len(idx_1d), device=device) % n3
                idx_1d = torch.cat([idx_1d, pad], dim=0)
            top_idx = idx_1d.unsqueeze(0).expand(bs, -1)
            top_scores = torch.full((bs, k_eff), 0.75, device=device)
        elif guidance_mode == "random":
            g = torch.Generator(device=device).manual_seed(42)
            idx_1d = torch.randperm(n3, generator=g, device=device)[:k_eff]
            top_idx = idx_1d.unsqueeze(0).expand(bs, -1)
            top_scores = torch.full((bs, k_eff), 0.75, device=device)
        elif guidance_mode == "conf":
            assert conf_map is not None, "conf_map required for guidance_mode='conf'"
            # conf_map: (B, C, H3, W3) probabilities from Pass-1 head.cv3[0]
            max_c = conf_map.amax(dim=1)  # (B, H3, W3)
            priority = torch.where(max_c > 0.001, max_c, torch.zeros_like(max_c))
            p_4d = priority.unsqueeze(1)
            is_peak = (p_4d == F.max_pool2d(p_4d, kernel_size=3, stride=1, padding=1)) & (p_4d > 0.0)
            peak_p = torch.where(is_peak, p_4d, p_4d * 0.05).flatten(1)
            _, top_idx = torch.topk(peak_p, k=k_eff, dim=1, sorted=False)
            raw_vals = torch.gather(priority.flatten(1), dim=1, index=top_idx)
            top_scores = torch.sigmoid((raw_vals - 0.10) * 4.0)
        else:
            # Slot-guided modes: 'slot' (full), 'slot_no_unc', 'slot_uniform_cls'
            assert attn_ori is not None, "attn_ori required for slot guidance"
            attn_p3 = attn_ori[:, :, :n3].view(bs, self.num_classes + 1, h3, w3).float()
            cls_p3 = attn_p3[:, : self.num_classes, :, :]
            fg_sal = (1.0 - attn_p3[:, -1, :, :]).clamp(0.0, 1.0)
            if guidance_mode == "slot_uniform_cls":
                weighted_cls = cls_p3.sum(dim=1)
            else:
                weighted_cls = (cls_p3 * self.class_weights).sum(dim=1)
            priority = fg_sal * (0.25 + weighted_cls)

            use_unc = self.use_uncertainty_routing and (guidance_mode != "slot_no_unc")
            if use_unc:
                u_fg = (4.0 * fg_sal * (1.0 - fg_sal)).clamp(0.0, 1.0)
                q_cls = cls_p3 / (fg_sal.unsqueeze(1) + 1e-6)
                u_cls = (1.0 - q_cls.amax(dim=1)).clamp(0.0, 1.0)
                uncertainty = torch.maximum(u_fg, fg_sal * u_cls)
                fl = self.uncertainty_floor
                priority = priority * (fl + (1.0 - fl) * uncertainty)

            p_4d = priority.unsqueeze(1)
            is_peak = (p_4d == F.max_pool2d(p_4d, kernel_size=3, stride=1, padding=1)) & (p_4d > 0.0)
            peak_p = torch.where(is_peak, p_4d, p_4d * 0.05).flatten(1)
            _, top_idx = torch.topk(peak_p, k=k_eff, dim=1, sorted=False)
            raw_vals = torch.gather(priority.flatten(1), dim=1, index=top_idx)
            top_scores = torch.sigmoid((raw_vals - 0.15) * 4.0)

        gy = (top_idx // w3).float()
        gx = (top_idx % w3).float()
        ref_x = ((gx + 0.5) / float(w3)) * 2.0 - 1.0
        ref_y = ((gy + 0.5) / float(h3)) * 2.0 - 1.0
        ref_xy = torch.stack([ref_x, ref_y], dim=-1)  # (B, K, 2)
        return top_idx, top_scores, ref_xy

    def forward(
        self,
        x_hr: torch.Tensor,
        p3_box: torch.Tensor,
        p3_cls: torch.Tensor,
        attn_ori: Optional[torch.Tensor] = None,
        conf_map: Optional[torch.Tensor] = None,
        guidance_mode: str = "slot",
        use_offset: bool = True,
        use_scale: bool = True,
        k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        bs, c3, h3, w3 = p3_box.shape
        orig_dtype = p3_box.dtype
        device = p3_box.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            x_hr_f = x_hr.float()
            p3_box_f = p3_box.float()
            p3_cls_f = p3_cls.float()

            top_idx, top_scores, ref_xy = self._select_topk_locations(
                h3=h3, w3=w3, bs=bs, device=device,
                attn_ori=attn_ori, conf_map=conf_map,
                guidance_mode=guidance_mode, k_override=k_override,
            )
            k_eff = top_idx.shape[1]

            p3_flat = p3_box_f.flatten(2)  # (B, C3, N3)
            gather_idx = top_idx.unsqueeze(1).expand(-1, c3, -1)
            p3_sel = torch.gather(p3_flat, dim=2, index=gather_idx).transpose(1, 2)  # (B, K, C3)

            # Deformable offset
            if use_offset:
                max_dx = (2.0 * self.max_offset_cells) / float(w3)
                max_dy = (2.0 * self.max_offset_cells) / float(h3)
                raw_off = torch.tanh(self.offset_head(p3_sel))
                delta_xy = torch.stack([raw_off[..., 0] * max_dx, raw_off[..., 1] * max_dy], dim=-1)
                centers_xy = (ref_xy + delta_xy).clamp(-1.0, 1.0)
            else:
                centers_xy = ref_xy

            # Adaptive patch scale
            if use_scale:
                scale_fac = 1.0 + 0.4 * torch.tanh(self.scale_head(p3_sel))
                radii_xy = self.base_patch_radius * scale_fac
            else:
                radii_xy = torch.full_like(centers_xy, self.base_patch_radius)

            # Single batched F.grid_sample from original HR image
            grid = centers_xy[:, :, None, None, :] + self.base_grid * radii_xy[:, :, None, None, :]
            grid_packed = grid.view(bs, k_eff * self.patch_size, self.patch_size, 2)
            sampled_packed = F.grid_sample(
                x_hr_f, grid_packed, mode="bilinear", padding_mode="border", align_corners=False
            )
            patches = (
                sampled_packed.view(bs, 3, k_eff, self.patch_size, self.patch_size)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .view(bs * k_eff, 3, self.patch_size, self.patch_size)
            )

            if self.use_sparse_subhead:
                raw_emb, spatial_feat = self.patch_encoder(patches, return_spatial=True)
            else:
                raw_emb = self.patch_encoder(patches, return_spatial=False)
                spatial_feat = None
            patch_emb = self.drop(raw_emb.view(bs, k_eff, c3))
            gate = top_scores.unsqueeze(-1)

            delta_box = (self.box_proj(patch_emb) * gate).transpose(1, 2)  # (B, C3, K)
            delta_cls = (self.cls_proj(patch_emb) * gate).transpose(1, 2)  # (B, C3, K)

            canvas_box = torch.zeros_like(p3_flat)
            canvas_cls = torch.zeros_like(p3_flat)
            canvas_box.scatter_add_(2, gather_idx, delta_box)
            canvas_cls.scatter_add_(2, gather_idx, delta_cls)

            map_box = canvas_box.view(bs, c3, h3, w3)
            map_cls = canvas_cls.view(bs, c3, h3, w3)
            if self.local_spread is not None:
                map_box = self.local_spread(map_box)
                map_cls = self.local_spread(map_cls)

            # Controlled fusion: LayerScale + Stochastic Branch Drop during training
            map_box = map_box * self.gamma_box.float()
            map_cls = map_cls * self.gamma_cls.float()
            if self.training and self.branch_drop_prob > 0.0:
                keep_mask = (torch.rand((bs, 1, 1, 1), device=device) >= self.branch_drop_prob).float()
                map_box = map_box * keep_mask
                map_cls = map_cls * keep_mask

            p3_box_out = (p3_box_f + map_box).to(dtype=orig_dtype)
            p3_cls_out = (p3_cls_f + map_cls).to(dtype=orig_dtype)

            # Optional 4x4 Sparse High-Res Sub-Head directly on each patch's spatial map
            sub_out: Dict[str, Any] = {}
            if self.use_sparse_subhead and spatial_feat is not None:
                g = self.sub_grid_size
                if spatial_feat.shape[-2:] != (g, g):
                    spatial_feat = F.adaptive_avg_pool2d(spatial_feat, (g, g))
                gg = g * g
                p3_cls_flat = p3_cls_f.flatten(2)  # (B, C3, N3)
                p3_cls_sel = torch.gather(p3_cls_flat, dim=2, index=gather_idx).transpose(1, 2)  # (B, K, C3)

                ctx_box = self.sub_box_ctx(p3_sel).reshape(bs * k_eff, c3, 1, 1)
                ctx_cls = self.sub_cls_ctx(p3_cls_sel).reshape(bs * k_eff, c3, 1, 1)

                sub_box_feat = self.sub_box_refine(spatial_feat + ctx_box)
                sub_cls_feat = self.sub_cls_refine(spatial_feat + ctx_cls)

                sub_boxes_raw = (
                    self.sub_cv2(sub_box_feat)
                    .view(bs, k_eff, 4 * self.reg_max, gg)
                    .permute(0, 2, 1, 3)
                    .reshape(bs, 4 * self.reg_max, k_eff * gg)
                )  # (B, 4*reg_max, K*G*G)
                sub_scores_raw = (
                    self.sub_cv3(sub_cls_feat)
                    .view(bs, k_eff, self.num_classes, gg)
                    .permute(0, 2, 1, 3)
                    .reshape(bs, self.num_classes, k_eff * gg)
                )  # (B, num_classes, K*G*G)

                sub_anchors_norm = (
                    centers_xy[:, :, None, :] + self.sub_grid_uv * radii_xy[:, :, None, :]
                ).clamp(-1.0, 1.0).reshape(bs, k_eff * gg, 2)  # (B, K*G*G, 2)
                sub_radii_norm = (
                    radii_xy[:, :, None, :].expand(-1, -1, gg, -1).reshape(bs, k_eff * gg, 2)
                )  # (B, K*G*G, 2)

                sub_out = {
                    "sub_boxes_raw": sub_boxes_raw.to(dtype=orig_dtype),
                    "sub_scores_raw": sub_scores_raw.to(dtype=orig_dtype),
                    "sub_anchors_norm": sub_anchors_norm,
                    "sub_radii_norm": sub_radii_norm,
                    "sub_grid_size": g,
                }

        patch_info: Dict[str, Any] = {
            "ref_xy": ref_xy,
            "centers_xy": centers_xy,
            "radii_xy": radii_xy,
            "top_scores": top_scores,
            "top_idx": top_idx,
            "num_patches": k_eff,
            "grid_hw": (h3, w3),
            **sub_out,
        }
        if self.patch_cls_head is not None:
            patch_info["patch_cls_logits"] = self.patch_cls_head(patch_emb)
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
        ref_xy = patch_info["ref_xy"].float()
        centers_xy = patch_info["centers_xy"].float()
        radii_xy = patch_info["radii_xy"].float()
        h3, w3 = patch_info["grid_hw"]
        device = ref_xy.device
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        bs, max_m, _ = gt_bboxes.shape
        zero_geom = 0.0 * (centers_xy.sum() + radii_xy.sum())
        zero_cls = 0.0 * patch_info["patch_cls_logits"].sum() if "patch_cls_logits" in patch_info else zero
        if max_m == 0:
            out = {"loss_patch": zero_geom, "loss_patch_offset": zero_geom, "loss_patch_scale": zero_geom}
            if "patch_cls_logits" in patch_info:
                out["loss_patch_cls"] = zero_cls
            return out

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
            gt_sqrt_w = torch.sqrt(cw_flat[lbls].clamp(min=0.1))
            is_small_gt = (gt_w_n * gt_h_n) < ((32.0 / 1280.0) ** 2)
            small_boost = torch.where(is_small_gt, torch.full_like(gt_sqrt_w, 1.3), torch.ones_like(gt_sqrt_w))
            d_eff = dist_cells / (gt_sqrt_w * small_boost).clamp(min=0.1)[:, None, :]

            in_reach = valid[:, None, :] & (dist_cells <= float(reach_cells))
            best_d, best_m = d_eff.masked_fill(~in_reach, 1e9).min(dim=-1)
            matched = best_d < 1e8

            if not matched.any():
                out = {"loss_patch": zero_geom, "loss_patch_offset": zero_geom, "loss_patch_scale": zero_geom}
                if "patch_cls_logits" in patch_info:
                    out["loss_patch_cls"] = zero_cls
                return out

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

            out = {"loss_patch": loss_patch, "loss_patch_offset": loss_off, "loss_patch_scale": loss_sc}
            if "patch_cls_logits" in patch_info:
                p_logits = patch_info["patch_cls_logits"].float()
                tgt_cls = torch.gather(lbls, dim=1, index=best_m)
                ce_pt = F.cross_entropy(p_logits.reshape(-1, self.num_classes), tgt_cls.reshape(-1), reduction="none").view(bs, -1)
                out["loss_patch_cls"] = (ce_pt[matched] * w_m).sum() / w_sum
            return out
