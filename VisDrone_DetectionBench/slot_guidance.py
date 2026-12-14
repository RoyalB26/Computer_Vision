"""Minimal Semantic Slot Guidance Module (Block 1) — self-contained for VisDrone_DetectionBench.

Distilled strictly to its paper-core role:
  - Takes multi-scale Neck features [P3, P4, P5] at low resolution.
  - Runs lightweight Cosine Multi-Prototype Slot Attention (FG class prototypes + 1 BG slot).
  - Outputs class-level spatial attention posterior `attn_ori` (B, C+1, N) to guide
    Deformable High-Res Micro-Patch Sampling (no FiLM modulation, no extra head bloat).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionEmbeddingSine(nn.Module):
    """2D Sine-Cosine Positional Encoding (DETR-style) for spatial feature maps."""

    def __init__(
        self,
        num_pos_feats: int = 16,
        temperature: int = 10000,
        normalize: bool = True,
        scale: Optional[float] = None,
    ):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        ones = torch.ones((b, h, w), dtype=torch.float32, device=x.device)
        y_embed = ones.cumsum(1)
        x_embed = ones.cumsum(2)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos.to(dtype=x.dtype)


class SlotGuidanceModule(nn.Module):
    """Lightweight Multi-Scale Semantic Slot Attention for HR Patch Guidance."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (64, 128, 256),
        slot_dim: int = 64,
        num_classes: int = 10,
        num_prototypes: Union[int, List[int], Tuple[int, ...]] = (2, 2, 2, 1, 2, 3, 3, 3, 2, 2),
        num_iters: int = 1,
        use_cosine_attn: bool = True,
        slot_dropout: float = 0.1,
        fusion_mode: str = "film",
        use_bg_slot_write: bool = False,
    ):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.slot_dim = int(slot_dim)
        self.num_classes = int(num_classes)
        self.num_iters = max(1, int(num_iters))
        self.use_cosine_attn = bool(use_cosine_attn)
        self.fusion_mode = str(fusion_mode).lower()
        assert self.fusion_mode in ("film", "residual", "none"), f"Unsupported fusion_mode: {fusion_mode}"
        self.use_bg_slot_write = bool(use_bg_slot_write)
        self.scale = slot_dim ** -0.5

        if isinstance(num_prototypes, (list, tuple)):
            assert len(num_prototypes) == num_classes
            self.prototypes_per_class = [max(1, int(m)) for m in num_prototypes]
        else:
            self.prototypes_per_class = [max(1, int(num_prototypes))] * num_classes

        self.num_fg_slots = sum(self.prototypes_per_class)
        self.num_slots = self.num_fg_slots + 1  # FG prototypes + 1 BG slot

        # Precompute class ranges and -ln(M_c) prior correction for logsumexp aggregation
        prior_bias: List[float] = []
        self.cls_slot_ranges: List[Tuple[int, int]] = []
        cursor = 0
        for m_c in self.prototypes_per_class:
            self.cls_slot_ranges.append((cursor, cursor + m_c))
            cursor += m_c
            prior_bias.extend([-math.log(float(m_c))] * m_c)
        self.register_buffer(
            "proto_prior_bias",
            torch.tensor(prior_bias, dtype=torch.float32).view(1, self.num_fg_slots, 1),
            persistent=False,
        )

        # Input projections from P3, P4, P5 -> slot_dim
        gn = min(8, slot_dim)
        self.proj_in = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, slot_dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn, slot_dim),
                nn.SiLU(inplace=True),
            )
            for ch in self.in_channels
        ])
        self.pos_embed = PositionEmbeddingSine(num_pos_feats=slot_dim // 2, normalize=True)

        # Learnable semantic slot queries + attention layers
        self.obj_queries = nn.Parameter(torch.randn(1, self.num_slots, slot_dim) * 0.05)
        self.norm_input = nn.LayerNorm(slot_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(slot_dim, slot_dim, bias=False) if self.num_iters > 1 else None
        if self.use_cosine_attn:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        else:
            self.logit_scale = None
        if self.num_iters > 1:
            self.gru = nn.GRUCell(slot_dim, slot_dim)
            self.mlp = nn.Sequential(
                nn.LayerNorm(slot_dim),
                nn.Linear(slot_dim, slot_dim * 2),
                nn.SiLU(inplace=True),
                nn.Dropout(slot_dropout),
                nn.Linear(slot_dim * 2, slot_dim),
            )
        else:
            self.gru = None
            self.mlp = None

        # Post-Neck Decoupled Slot -> Classification Feature Modulators (Zero-Init FiLM or Residual)
        self.slot_drop = nn.Dropout2d(slot_dropout) if slot_dropout > 0.0 else nn.Identity()
        if self.fusion_mode == "film":
            self.modulators = nn.ModuleList([
                nn.Conv2d(slot_dim, 2 * ch, kernel_size=1, bias=True)
                for ch in self.in_channels
            ])
        elif self.fusion_mode == "residual":
            self.modulators = nn.ModuleList([
                nn.Conv2d(slot_dim, ch, kernel_size=1, bias=True)
                for ch in self.in_channels
            ])
        else:
            self.modulators = None

        if self.modulators is not None:
            for m in self.modulators:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def _aggregate_prototypes(self, dots_sub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate M_c sub-slot logits per class into (B, C+1, N) logits & softmax posterior."""
        fg_sub = dots_sub[:, : self.num_fg_slots, :] + self.proto_prior_bias
        bg_dot = dots_sub[:, -1:, :]
        cls_dots = [
            torch.logsumexp(fg_sub[:, s:e, :], dim=1, keepdim=True)
            for (s, e) in self.cls_slot_ranges
        ]
        dots_cls = torch.cat(cls_dots + [bg_dot], dim=1)  # (B, C+1, N)
        attn_ori = F.softmax(dots_cls, dim=1)
        return dots_cls, attn_ori

    def forward(self, feats: List[torch.Tensor]) -> Dict[str, Any]:
        """Compute multi-scale semantic slot attention maps and FiLM/Residual-modulated cls_feats from [P3, P4, P5]."""
        bs = feats[0].shape[0]
        orig_dtype = feats[0].dtype
        tokens_list: List[torch.Tensor] = []
        resolutions: List[Tuple[int, int]] = []
        counts: List[int] = []

        for proj, f in zip(self.proj_in, feats):
            h, w = int(f.shape[2]), int(f.shape[3])
            resolutions.append((h, w))
            counts.append(h * w)
            p = proj(f) + self.pos_embed(f)
            tokens_list.append(p.flatten(2).transpose(1, 2))  # (B, H*W, D)

        tokens = torch.cat(tokens_list, dim=1)  # (B, N, D)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            feats_f = [torch.nan_to_num(f.float(), nan=0.0, posinf=1e4, neginf=-1e4) for f in feats]
            x = self.norm_input(tokens.float())
            k = self.to_k(x)  # (B, N, D)
            v = self.to_v(x) if self.to_v is not None else None  # (B, N, D)
            if self.use_cosine_attn:
                k_norm = F.normalize(k, dim=-1)
                scale = self.logit_scale.exp().clamp(max=30.0)
            else:
                k_norm = k
                scale = self.scale

            slots = self.obj_queries.float().expand(bs, -1, -1)  # (B, S, D)
            dots_sub = None
            for it in range(self.num_iters):
                q = self.to_q(self.norm_slots(slots))
                if self.use_cosine_attn:
                    q = F.normalize(q, dim=-1)
                dots_sub = torch.bmm(q, k_norm.transpose(1, 2)) * scale  # (B, S, N)
                dots_sub = dots_sub.clamp(-30.0, 30.0)

                if it < self.num_iters - 1 and self.gru is not None and self.mlp is not None:
                    attn_w = F.softmax(dots_sub, dim=1)
                    attn_w = attn_w / (attn_w.sum(dim=-1, keepdim=True) + 1e-6)
                    updates = torch.bmm(attn_w, v)  # (B, S, D)
                    slots_next = self.gru(
                        updates.reshape(-1, self.slot_dim),
                        slots.reshape(-1, self.slot_dim),
                    ).view(bs, self.num_slots, self.slot_dim)
                    slots = slots_next + self.mlp(slots_next)

            dots_cls, attn_ori = self._aggregate_prototypes(dots_sub)

            # Post-Neck Decoupled Slot Broadcast -> FiLM / Residual modulation on cls_feats only
            if self.modulators is not None:
                attn_sub = F.softmax(dots_sub, dim=1)  # (B, S, N)
                s_write = self.num_slots if self.use_bg_slot_write else self.num_fg_slots
                slot_broadcast = torch.einsum(
                    "bsd,bsn->bdn", slots[:, :s_write, :], attn_sub[:, :s_write, :]
                )  # (B, D, N)

                cls_feats: List[torch.Tensor] = []
                offset = 0
                for i, (f, (h, w), n_i) in enumerate(zip(feats_f, resolutions, counts)):
                    slot_map_i = slot_broadcast[:, :, offset : offset + n_i].view(bs, self.slot_dim, h, w)
                    offset += n_i
                    slot_map_i = self.slot_drop(slot_map_i)

                    if self.fusion_mode == "film":
                        delta_gamma, delta_beta = self.modulators[i](slot_map_i).chunk(2, dim=1)
                        # Bound FiLM scale [0.5, 1.5] and shift [-0.5, +0.5] for stable P3/P4/P5 cls stats
                        f_cls = f * (1.0 + 0.5 * torch.tanh(delta_gamma)) + 0.5 * torch.tanh(delta_beta)
                    else:
                        f_cls = f + self.modulators[i](slot_map_i)
                    cls_feats.append(f_cls.to(dtype=orig_dtype))
            else:
                cls_feats = list(feats)

        return {
            "cls_feats": cls_feats,    # List[(B, C_i, H_i, W_i)] modulated for head.cv3
            "attn_ori": attn_ori,      # (B, C+1, N)
            "dots": dots_cls,          # (B, C+1, N)
            "resolutions": resolutions,
            "obj_queries": self.obj_queries,
        }


class SlotGuidanceLoss(nn.Module):
    """Clean 3-term supervision for SlotGuidanceModule: FG/BG + Class CE + Orthogonality."""

    def __init__(
        self,
        num_classes: int = 10,
        fg_weight: float = 0.7,
        bg_weight: float = 0.3,
        cls_weight: float = 0.8,
        ortho_weight: float = 0.1,
        class_freq_max_weight: float = 2.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.fg_weight = float(fg_weight)
        self.bg_weight = float(bg_weight)
        self.cls_weight = float(cls_weight)
        self.ortho_weight = float(ortho_weight)
        self.class_freq_max_weight = float(class_freq_max_weight)

    def _build_gt_masks(
        self,
        resolutions: List[Tuple[int, int]],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rasterize GT boxes onto multi-scale token grid -> (fg_mask (B, N), cls_target (B, N))."""
        bs = gt_bboxes.shape[0]
        device = gt_bboxes.device
        img_h, img_w = float(img_size[0]), float(img_size[1])
        valid = mask_gt.squeeze(-1).bool()  # (B, M)
        lbls = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)  # (B, M)

        fg_list: List[torch.Tensor] = []
        cls_list: List[torch.Tensor] = []

        for h, w in resolutions:
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * (img_h / float(h))
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * (img_w / float(w))
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            gx_f = gx.reshape(1, 1, -1)  # (1, 1, HW)
            gy_f = gy.reshape(1, 1, -1)

            x1 = gt_bboxes[:, :, 0:1]
            y1 = gt_bboxes[:, :, 1:2]
            x2 = gt_bboxes[:, :, 2:3]
            y2 = gt_bboxes[:, :, 3:4]
            areas = ((x2 - x1).clamp(min=1.0) * (y2 - y1).clamp(min=1.0))  # (B, M, 1)

            in_box = (
                valid.unsqueeze(-1)
                & (gx_f >= x1) & (gx_f <= x2)
                & (gy_f >= y1) & (gy_f <= y2)
            )  # (B, M, HW)

            # Smallest GT box wins when boxes overlap (preserves tiny objects)
            cost = torch.where(in_box, areas.expand_as(in_box), torch.full_like(in_box, 1e12, dtype=torch.float32))
            min_area, min_idx = cost.min(dim=1)  # (B, HW)
            is_fg = min_area < 1e11
            cls_t = torch.gather(lbls, dim=1, index=min_idx)  # (B, HW)
            cls_t = torch.where(is_fg, cls_t, torch.full_like(cls_t, self.num_classes))

            fg_list.append(is_fg)
            cls_list.append(cls_t)

        return torch.cat(fg_list, dim=1), torch.cat(cls_list, dim=1)

    def forward(
        self,
        slot_info: Dict[str, Any],
        gt_bboxes: torch.Tensor,
        gt_labels: torch.Tensor,
        mask_gt: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        dots = slot_info["dots"].float()            # (B, C+1, N)
        attn_ori = slot_info["attn_ori"].float()    # (B, C+1, N)
        obj_queries = slot_info["obj_queries"].float()
        device = dots.device
        zero = torch.tensor(0.0, device=device)

        if gt_bboxes.shape[1] == 0:
            return {"loss_slot": zero, "loss_slot_fgbg": zero, "loss_slot_cls": zero, "loss_slot_ortho": zero}

        with torch.amp.autocast(device_type=device.type, enabled=False):
            fg_mask, cls_target = self._build_gt_masks(
                slot_info["resolutions"], gt_bboxes, gt_labels, mask_gt, img_size
            )
            p_bg = attn_ori[:, -1, :].clamp(1e-6, 1.0 - 1e-6)
            p_fg = (1.0 - p_bg).clamp(1e-6, 1.0 - 1e-6)

            # 1. FG / BG guidance loss
            loss_fg = -torch.log(p_fg[fg_mask]).mean() if fg_mask.any() else zero
            bg_mask = ~fg_mask
            loss_bg = -torch.log(p_bg[bg_mask]).mean() if bg_mask.any() else zero
            loss_fgbg = self.fg_weight * loss_fg + self.bg_weight * loss_bg

            # 2. Class-balanced CE on FG tokens
            if fg_mask.any():
                fg_logits = dots.permute(0, 2, 1)[fg_mask]  # (N_fg, C+1)
                fg_targets = cls_target[fg_mask]            # (N_fg,)
                ce = F.cross_entropy(fg_logits, fg_targets, reduction="none")
                counts = torch.bincount(fg_targets, minlength=self.num_classes + 1).float().clamp(min=1.0)
                inv_w = (counts.mean() / counts).sqrt().clamp(0.5, self.class_freq_max_weight)
                w_tok = inv_w[fg_targets]
                loss_cls = (ce * w_tok).sum() / w_tok.sum().clamp(min=1.0)
            else:
                loss_cls = zero

            # 3. Query orthogonality regularization
            q_norm = F.normalize(obj_queries[0], dim=-1)  # (S, D)
            gram = q_norm @ q_norm.t()
            eye = torch.eye(gram.shape[0], device=device)
            loss_ortho = ((gram - eye) ** 2).mean()

            loss_slot = loss_fgbg + self.cls_weight * loss_cls + self.ortho_weight * loss_ortho

        return {
            "loss_slot": loss_slot,
            "loss_slot_fgbg": loss_fgbg,
            "loss_slot_cls": loss_cls,
            "loss_slot_ortho": loss_ortho,
        }
