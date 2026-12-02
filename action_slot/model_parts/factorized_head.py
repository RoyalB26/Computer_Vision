"""Factorized Motion-Slot and Context-Deconfounded Object Classification Head."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ContextDeconfounder(nn.Module):
    """Estimate context vector U from (S_bg, ego_x) and project out spurious alignment."""

    def __init__(self, slot_dim: int, ego_dim: int = 128):
        super().__init__()
        self.slot_dim = slot_dim
        self.ego_dim = ego_dim
        in_dim = slot_dim + max(0, ego_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, slot_dim),
            nn.LayerNorm(slot_dim),
        )
        # sigmoid(0) = 0.5 initial projection strength
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        feats: Tensor,
        s_bg: Tensor,
        ego_x: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Remove gated projection onto U from (B, M, D) features.

        Args:
            feats: Tensor of shape (B, M, D).
            s_bg: Background slot tensor of shape (B, D).
            ego_x: Optional ego feature tensor of shape (B, ego_dim).

        Returns:
            (deconfounded_feats (B, M, D), context_vector u_ctx (B, D))
        """
        if self.ego_dim > 0 and ego_x is not None:
            ctx_in = torch.cat([s_bg.detach(), ego_x.detach()], dim=-1)
        elif self.ego_dim > 0:
            pad = torch.zeros(
                s_bg.shape[0], self.ego_dim, device=s_bg.device, dtype=s_bg.dtype
            )
            ctx_in = torch.cat([s_bg.detach(), pad], dim=-1)
        else:
            ctx_in = s_bg.detach()

        u_ctx = self.proj(ctx_in)  # (B, D)
        u = u_ctx.unsqueeze(1)  # (B, 1, D)
        denom = u.pow(2).sum(dim=-1, keepdim=True) + 1e-6
        proj = (feats * u).sum(dim=-1, keepdim=True) / denom * u
        f_deconf = feats - torch.sigmoid(self.gate) * proj
        return f_deconf, u_ctx


class AttentionGeometryEncoder(nn.Module):
    """Encode spatiotemporal extent & cardinality cues from each motion slot's attention volume.

    When ``use_world_tube=True``, extracts a per-frame 9D World-Tube sequence
    (mass, peak, area, centroid mu_x/mu_y, centroid velocity dmu_x/dmu_y,
    spatial spread sigma_xy, and soft 2D local-peak count) and processes it
    with a lightweight 1D temporal CNN to distinguish single smooth world-tubes
    (c/b/p) from multi-actor or time-staggered groups (c+/b+/p+).
    """

    def __init__(self, out_dim: int = 32, use_world_tube: bool = False):
        super().__init__()
        self.out_dim = out_dim
        self.use_world_tube = use_world_tube
        if use_world_tube:
            self.mlp = None
            num_groups = 4 if out_dim % 4 == 0 else 1
            self.temporal_net = nn.Sequential(
                nn.Conv1d(9, out_dim, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups, out_dim),
                nn.ReLU(inplace=False),
                nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups, out_dim),
                nn.ReLU(inplace=False),
            )
            self.out_proj = nn.Sequential(
                nn.Linear(out_dim * 2, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(inplace=False),
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(4, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(inplace=False),
            )
            self.temporal_net = None
            self.out_proj = None

    def forward(self, attn_mot_vol: Tensor) -> Tensor:
        """Compute (B, M, out_dim) geometry descriptors from (B, M, T, H, W) attention."""
        if not self.use_world_tube:
            mass_mean = attn_mot_vol.mean(dim=(2, 3, 4))
            mass_max = attn_mot_vol.amax(dim=(2, 3, 4))
            active_area = torch.sigmoid(10.0 * (attn_mot_vol - 0.1)).mean(dim=(2, 3, 4))
            temporal_span = attn_mot_vol.amax(dim=(3, 4)).mean(dim=2)
            geom_stats = torch.stack(
                [mass_mean, mass_max, active_area, temporal_span], dim=-1
            )  # (B, M, 4)
            return self.mlp(geom_stats)

        bsz, num_m, t_len, height, width = attn_mot_vol.shape
        device, dtype = attn_mot_vol.device, attn_mot_vol.dtype

        e_mean = attn_mot_vol.mean(dim=(3, 4))  # (B, M, T)
        e_max = attn_mot_vol.amax(dim=(3, 4))  # (B, M, T)
        active_area = torch.sigmoid(10.0 * (attn_mot_vol - 0.1)).mean(dim=(3, 4))  # (B, M, T)

        w = attn_mot_vol / (attn_mot_vol.sum(dim=(3, 4), keepdim=True) + 1e-6)
        ys = (
            torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
            if height > 1
            else torch.zeros(1, device=device, dtype=dtype)
        ).view(1, 1, 1, height, 1)
        xs = (
            torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
            if width > 1
            else torch.zeros(1, device=device, dtype=dtype)
        ).view(1, 1, 1, 1, width)

        mu_x = (w * xs).sum(dim=(3, 4))  # (B, M, T)
        mu_y = (w * ys).sum(dim=(3, 4))  # (B, M, T)
        if t_len > 1:
            dmu_x = F.pad(mu_x[:, :, 1:] - mu_x[:, :, :-1], (1, 0))
            dmu_y = F.pad(mu_y[:, :, 1:] - mu_y[:, :, :-1], (1, 0))
        else:
            dmu_x = torch.zeros_like(mu_x)
            dmu_y = torch.zeros_like(mu_y)

        var_xy = (
            w * ((xs - mu_x.unsqueeze(-1).unsqueeze(-1)).pow(2)
                 + (ys - mu_y.unsqueeze(-1).unsqueeze(-1)).pow(2))
        ).sum(dim=(3, 4))
        sigma_xy = torch.sqrt(var_xy.clamp_min(1e-6))  # (B, M, T)

        attn_2d = attn_mot_vol.reshape(bsz * num_m * t_len, 1, height, width)
        local_max = F.max_pool2d(attn_2d, kernel_size=3, stride=1, padding=1)
        soft_peaks = torch.sigmoid(20.0 * (attn_2d - local_max + 1e-3)) * torch.sigmoid(
            10.0 * (attn_2d - 0.1)
        )
        peak_count = torch.log1p(soft_peaks.sum(dim=(2, 3)).reshape(bsz, num_m, t_len))

        g_seq = torch.stack(
            [e_mean, e_max, active_area, mu_x, mu_y, dmu_x, dmu_y, sigma_xy, peak_count],
            dim=2,
        )  # (B, M, 9, T)
        h_seq = self.temporal_net(g_seq.reshape(bsz * num_m, 9, t_len))  # (B*M, out_dim, T)
        h_mean = h_seq.mean(dim=-1)
        h_max = h_seq.amax(dim=-1)
        h_cat = torch.cat([h_mean, h_max], dim=-1).reshape(bsz, num_m, self.out_dim * 2)
        return self.out_proj(h_cat)


def _factorized_joint_logit(motion_logit: Tensor, obj_logit: Tensor) -> Tensor:
    """Exact log-odds corresponding to sigmoid(motion_logit) * sigmoid(obj_logit)."""
    m_exp = motion_logit.expand_as(obj_logit)
    return -torch.logsumexp(
        torch.stack([-m_exp, -obj_logit, -(m_exp + obj_logit)], dim=-1), dim=-1
    )


class FactorizedMotionObjectHead(nn.Module):
    """Factorized P(O, M) = P(M) * P(O | M, geom) head over 20 shared motion slots."""

    def __init__(
        self,
        slot_dim: int = 256,
        num_ego_classes: int = 4,
        ego_channel: int = 128,
        num_veh_motions: int = 12,
        num_ped_motions: int = 8,
        geom_dim: int = 32,
        dropout: float = 0.3,
        shared_motion_head: bool = False,
        use_world_tube_geom: bool = False,
        factorized_obj_head: bool = False,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.num_ego_classes = num_ego_classes
        self.ego_channel = ego_channel
        self.num_veh_motions = num_veh_motions
        self.num_ped_motions = num_ped_motions
        self.num_motions = num_veh_motions + num_ped_motions
        self.shared_motion_head = shared_motion_head
        self.use_world_tube_geom = use_world_tube_geom
        self.factorized_obj_head = factorized_obj_head

        if self.num_ego_classes > 0:
            in_ego = ego_channel if ego_channel > 0 else slot_dim
            self.fc_ego = nn.Sequential(
                nn.ReLU(inplace=False),
                nn.Linear(in_ego, num_ego_classes),
            )
        else:
            self.fc_ego = None

        self.deconf_motion = ContextDeconfounder(slot_dim, ego_channel)
        self.deconf_obj = ContextDeconfounder(slot_dim, ego_channel)
        self.geom_enc = AttentionGeometryEncoder(geom_dim, use_world_tube=use_world_tube_geom)

        in_obj = slot_dim + geom_dim
        motion_hidden = slot_dim // 2
        if self.shared_motion_head:
            self.motion_head = nn.Sequential(
                nn.LayerNorm(slot_dim),
                nn.Linear(slot_dim, motion_hidden),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
                nn.Linear(motion_hidden, 1),
            )
            self.motion_proj = None
            self.motion_weight = None
        else:
            self.motion_head = None
            self.motion_proj = nn.Sequential(
                nn.LayerNorm(in_obj),
                nn.Linear(in_obj, motion_hidden),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
            )
            self.motion_weight = nn.Parameter(torch.empty(self.num_motions, motion_hidden))
            nn.init.normal_(self.motion_weight, 0.0, motion_hidden ** -0.5)
        self.motion_bias = nn.Parameter(torch.zeros(1, self.num_motions))
        if self.factorized_obj_head:
            # 3-factor Causal Object Head: P(O|m) = P(Type|obj_deconf) * P(Card|WorldTube, obj_deconf)
            self.veh_type_head = nn.Sequential(
                nn.LayerNorm(slot_dim),
                nn.Linear(slot_dim, slot_dim),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
                nn.Linear(slot_dim, 2),  # [car, bike] — appearance-only
            )
            self.shared_card_head = nn.Sequential(
                nn.LayerNorm(in_obj),
                nn.Linear(in_obj, motion_hidden),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
                nn.Linear(motion_hidden, 1),  # shared group (+) log-odds across all 20 slots
            )
            self.card_family_bias = nn.Parameter(torch.zeros(2))  # [veh_bias, ped_bias]
            self.veh_obj_head = None
            self.ped_obj_head = None
        else:
            self.veh_type_head = None
            self.shared_card_head = None
            self.card_family_bias = None
            self.veh_obj_head = nn.Sequential(
                nn.LayerNorm(in_obj),
                nn.Linear(in_obj, slot_dim),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
                nn.Linear(slot_dim, 4),  # [c, c+, b, b+]
            )
            self.ped_obj_head = nn.Sequential(
                nn.LayerNorm(in_obj),
                nn.Linear(in_obj, slot_dim),
                nn.ReLU(inplace=False),
                nn.Dropout(dropout),
                nn.Linear(slot_dim, 2),  # [p, p+]
            )

    def forward(
        self,
        motion_slots: Tensor,
        ego_x: Optional[Tensor] = None,
        s_bg: Optional[Tensor] = None,
        obj_feats: Optional[Tensor] = None,
        attn_mot_vol: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tensor], Tensor, Dict[str, Tensor]]:
        """Predict ego logits, 64 canonical actor logits, and factorized auxiliary tensors."""
        bsz, num_m, dim = motion_slots.shape
        if s_bg is None:
            s_bg = torch.zeros(bsz, dim, device=motion_slots.device, dtype=motion_slots.dtype)
        if obj_feats is None:
            obj_feats = motion_slots
        if attn_mot_vol is None:
            attn_mot_vol = torch.zeros(
                bsz, num_m, 1, 1, 1, device=motion_slots.device, dtype=motion_slots.dtype
            )

        y_ego = self.fc_ego(ego_x) if self.fc_ego is not None else None

        motion_deconf, _ = self.deconf_motion(motion_slots, s_bg, ego_x)
        obj_deconf, _ = self.deconf_obj(obj_feats, s_bg, ego_x)
        geom_feat = self.geom_enc(attn_mot_vol)  # (B, 20, geom_dim)

        if self.shared_motion_head:
            motion_logits = self.motion_head(motion_deconf).squeeze(-1) + self.motion_bias  # (B, 20)
        else:
            motion_in = torch.cat([motion_deconf, geom_feat], dim=-1)  # (B, 20, D + geom_dim)
            h_mot = self.motion_proj(motion_in)  # (B, 20, motion_hidden)
            motion_logits = (h_mot * self.motion_weight.unsqueeze(0)).sum(dim=-1) + self.motion_bias  # (B, 20)

        obj_in = torch.cat([obj_deconf, geom_feat], dim=-1)  # (B, 20, D + geom_dim)
        veh_type_logits = None
        card_group_logits = None
        if self.factorized_obj_head:
            veh_type_logits = self.veh_type_head(obj_deconf[:, :self.num_veh_motions])  # (B, 12, 2) [car, bike]
            raw_card = self.shared_card_head(obj_in).squeeze(-1)  # (B, 20)
            l_grp_veh = raw_card[:, :self.num_veh_motions] + self.card_family_bias[0]
            l_grp_ped = raw_card[:, self.num_veh_motions:] + self.card_family_bias[1]
            card_group_logits = torch.cat([l_grp_veh, l_grp_ped], dim=1)  # (B, 20)

            # Complementary single vs group+ log-odds: P(single) = 1 - P(group+)
            veh_card_logits = torch.stack([-l_grp_veh, l_grp_veh], dim=-1)  # (B, 12, 2)
            car_pair = _factorized_joint_logit(veh_type_logits[:, :, 0:1], veh_card_logits)   # [c, c+]
            bike_pair = _factorized_joint_logit(veh_type_logits[:, :, 1:2], veh_card_logits)  # [b, b+]
            veh_obj_logits = torch.cat([car_pair, bike_pair], dim=-1)  # (B, 12, 4) [c, c+, b, b+]
            ped_obj_logits = torch.stack([-l_grp_ped, l_grp_ped], dim=-1)  # (B, 8, 2) [p, p+]
        else:
            veh_obj_logits = self.veh_obj_head(obj_in[:, :self.num_veh_motions])  # (B, 12, 4)
            ped_obj_logits = self.ped_obj_head(obj_in[:, self.num_veh_motions:])  # (B, 8, 2)

        veh_joint = _factorized_joint_logit(
            motion_logits[:, :self.num_veh_motions].unsqueeze(-1),
            veh_obj_logits,
        )  # (B, 12, 4)
        veh_flat = veh_joint.transpose(1, 2).reshape(bsz, 4 * self.num_veh_motions)  # (B, 48)

        ped_joint = _factorized_joint_logit(
            motion_logits[:, self.num_veh_motions:].unsqueeze(-1),
            ped_obj_logits,
        )  # (B, 8, 2)
        ped_flat = ped_joint.transpose(1, 2).reshape(bsz, 2 * self.num_ped_motions)  # (B, 16)

        y_actor = torch.cat([veh_flat, ped_flat], dim=1)  # (B, 64)

        s_bg_det = s_bg.detach()
        if self.shared_motion_head:
            bg_cf_logits = self.motion_head(s_bg_det).expand(-1, self.num_motions) + self.motion_bias
        else:
            bg_geom_zero = torch.zeros(bsz, geom_feat.shape[-1], device=s_bg_det.device, dtype=s_bg_det.dtype)
            h_bg = self.motion_proj(torch.cat([s_bg_det, bg_geom_zero], dim=-1))  # (B, motion_hidden)
            bg_cf_logits = torch.einsum("bd,md->bm", h_bg, self.motion_weight) + self.motion_bias

        aux = {
            "motion_logits": motion_logits,
            "veh_obj_logits": veh_obj_logits,
            "ped_obj_logits": ped_obj_logits,
            "bg_cf_logits": bg_cf_logits,
            "motion_slots_deconf": motion_deconf,
            "s_bg_detached": s_bg_det,
        }
        if veh_type_logits is not None and card_group_logits is not None:
            aux["veh_type_logits"] = veh_type_logits
            aux["card_group_logits"] = card_group_logits
        return y_ego, y_actor, aux
