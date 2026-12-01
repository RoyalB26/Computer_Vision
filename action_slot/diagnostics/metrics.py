"""Spatiotemporal feature metrics, slot-attention diagnostics, ablations, and TACO mAP."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from action_slot.model import build_2d_sincos_position_embedding
from action_slot.model_parts.heads import Allocated_Head, ReduceAllocatedHead
from action_slot.diagnostics.taxonomy import (
    TACO_64_LABELS,
    ROAD_USER_GROUPS,
    REDUCED_SLOT_PAIRS,
    _build_reverse_direction_map,
    _classify_topology,
)

# =============================================================================
# 3. SPATIOTEMPORAL FEATURE, SLOT ATTENTION & GRADIENT DIAGNOSTICS
# =============================================================================

def _compute_pca_rgb_gpu(fs: torch.Tensor) -> torch.Tensor:
    """Fast GPU PCA-3D projection for feature map (C, H, W) -> (H, W, 3) in [0, 1]."""
    c, h, w = fs.shape
    flat = fs.reshape(c, -1).transpose(0, 1).float()  # (H*W, C)
    flat_c = flat - flat.mean(dim=0, keepdim=True)
    if c >= 3:
        cov = (flat_c.transpose(0, 1) @ flat_c) / max(1, flat_c.shape[0] - 1)
        _, eigvecs = torch.linalg.eigh(cov)
        V = eigvecs[:, -3:].flip(1)
        proj = flat_c @ V
    else:
        proj = F.pad(flat_c, (0, 3 - c))
    out = torch.empty_like(proj)
    for ch in range(3):
        col = proj[:, ch]
        lo = torch.quantile(col, 0.02)
        hi = torch.quantile(col, 0.98)
        if hi > lo:
            out[:, ch] = torch.clamp((col - lo) / (hi - lo), 0.0, 1.0)
        else:
            out[:, ch] = 0.5
    return out.reshape(h, w, 3)


def _align_bg_mask_3d(bg_seg: torch.Tensor, T: int, H: int, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align bg_seg (T_mask, 1, Hm, Wm) to (T, H, W) boolean masks (fg_mask, bg_mask).

    bg_seg = 1 indicates static background (sky/buildings); 0 indicates foreground road corridor / road users.
    """
    # (1, 1, T_mask, Hm, Wm) -> nearest upsample to (T, H, W)
    m5 = bg_seg.float().permute(1, 0, 2, 3).unsqueeze(0)  # (1, 1, T_mask, Hm, Wm)
    m_res = F.interpolate(m5, size=(T, H, W), mode="nearest")[0, 0]  # (T, H, W)
    bg_m = m_res > 0.5
    fg_m = ~bg_m
    return fg_m, bg_m


def measure_spatiotemporal_component_metrics(
    feat: torch.Tensor,
    bg_seg: Optional[torch.Tensor],
    grid_thw: Tuple[int, int, int],
) -> Dict[str, float]:
    """Compute activation health + spatial FG/BG contrast + temporal dynamics on a component tensor.

    Supports:
      - 5D volumetric tensors (1, C, T, H, W) from X3D backbone, conv3d, conv3d_ego, PE3D.
      - 3D token tensors (1, T*H*W, D) from SlotAttention TokenMLP, Keys, Values (reshaped to 5D).
      - 2D/3D slot or logit tensors (1, S, D) or (1, C) -> activation stats only.
    """
    f = feat[0].float()
    out: Dict[str, float] = {
        "act_mean": float(f.mean().item()),
        "act_std": float(f.std().item()) if f.numel() > 1 else 0.0,
        "neg_frac": float((f < 0).float().mean().item()),
        "zero_frac": float((f.abs() < 1e-6).float().mean().item()),
    }

    vol: Optional[torch.Tensor] = None
    T_g, H_g, W_g = grid_thw
    if f.ndim == 4:
        # (C, T, H, W)
        vol = f
    elif f.ndim == 2 and f.shape[0] == T_g * H_g * W_g:
        # (N, D) -> (D, T, H, W)
        vol = f.transpose(0, 1).reshape(f.shape[1], T_g, H_g, W_g)
    elif f.ndim == 2:
        # (S, D) slot representations
        out["l2_mean"] = float(torch.linalg.vector_norm(f, dim=-1).mean().item())
        return out
    elif f.ndim == 1:
        out["l2_mean"] = float(torch.linalg.vector_norm(f).item())
        return out

    if vol is None:
        return out

    C, T, H, W = vol.shape
    l2 = torch.linalg.vector_norm(vol, dim=0)  # (T, H, W)
    l2_mean = float(l2.mean().item())
    out["l2_mean"] = l2_mean

    # Spatial FG vs BG energy contrast using TACO background segmentation mask
    if bg_seg is not None and bg_seg.numel() > 0:
        fg_m, bg_m = _align_bg_mask_3d(bg_seg.to(vol.device), T, H, W)
        if fg_m.any() and bg_m.any():
            fg_e = float(l2[fg_m].mean().item())
            bg_e = float(l2[bg_m].mean().item())
            out["fg_bg_energy_ratio"] = fg_e / (bg_e + 1e-8)
            out["fg_mass_pct"] = float((l2[fg_m].sum() / (l2.sum() + 1e-8)).item() * 100.0)

        # Temporal Motion Energy Isolation: ||F_{t+1} - F_t||_2 inside FG vs BG
        if T >= 2:
            diff_l2 = torch.linalg.vector_norm(vol[:, 1:, :, :] - vol[:, :-1, :, :], dim=0)  # (T-1, H, W)
            fg_d = fg_m[:-1] | fg_m[1:]
            bg_d = bg_m[:-1] & bg_m[1:]
            if fg_d.any() and bg_d.any():
                out["temporal_fg_bg_ratio"] = float(
                    (diff_l2[fg_d].mean() / (diff_l2[bg_d].mean() + 1e-8)).item()
                )

    # Temporal variance energy ratio: how much feature energy varies across time (motion sensitivity)
    if T >= 2:
        t_std = torch.linalg.vector_norm(vol.std(dim=1), dim=0).mean()  # scalar
        out["temporal_energy_ratio"] = float(t_std.item()) / (l2_mean + 1e-8)

        vn = F.normalize(vol, dim=0, eps=1e-8)
        cos_t = (vn[:, :-1, :, :] * vn[:, 1:, :, :]).sum(dim=0)
        out["temporal_decorr"] = float((1.0 - cos_t).mean().item())

        # Spatial decorrelation between adjacent cells
        decorrs = []
        if W >= 2:
            cos_x = (vn[:, :, :, :-1] * vn[:, :, :, 1:]).sum(dim=0)
            decorrs.append(float((1.0 - cos_x).mean().item()))
        if H >= 2:
            cos_y = (vn[:, :, :-1, :] * vn[:, :, 1:, :]).sum(dim=0)
            decorrs.append(float((1.0 - cos_y).mean().item()))
        if decorrs:
            out["spatial_decorr"] = float(np.mean(decorrs))

    return out


def _get_slot_gt_info(
    actor_gt_64: np.ndarray,
    num_action_slots: int,
    is_reduced_head: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (slot_pos_mask[S], slot_3way_target[S]).

    For ReduceAllocatedHead (S=32): 0=single, 1=group, 2=absent.
    For Allocated_Head (S=64): 0=present, 2=absent.
    """
    if is_reduced_head and num_action_slots == 32:
        slot_pos = np.zeros(32, dtype=bool)
        slot_tgt = np.full(32, 2, dtype=np.int64)
        for s_idx, (c_single, c_group, _, _) in enumerate(REDUCED_SLOT_PAIRS):
            s_on = actor_gt_64[c_single] > 0.5
            g_on = actor_gt_64[c_group] > 0.5
            if s_on or g_on:
                slot_pos[s_idx] = True
                slot_tgt[s_idx] = 0 if s_on else 1
        return slot_pos, slot_tgt
    elif num_action_slots == 20:
        veh_pos = (actor_gt_64[0:48].reshape(4, 12) > 0.5).any(axis=0)
        ped_pos = (actor_gt_64[48:64].reshape(2, 8) > 0.5).any(axis=0)
        slot_pos = np.concatenate([veh_pos, ped_pos])
        slot_tgt = np.where(slot_pos, 0, 2).astype(np.int64)
        return slot_pos, slot_tgt
    else:
        slot_pos = actor_gt_64[:num_action_slots] > 0.5
        slot_tgt = np.where(slot_pos, 0, 2).astype(np.int64)
        return slot_pos, slot_tgt


def measure_slot_attention_clip_metrics(
    model: ActionSlotModel,
    sa_cache: Dict[str, torch.Tensor],
    conv3d_feat: torch.Tensor,
    actor_gt_64: np.ndarray,
    bg_seg: torch.Tensor,
    is_reduced_head: bool,
    has_bg_slot: bool,
    grid_thw: Tuple[int, int, int],
    attn_thresh: float = 0.2,
) -> Tuple[Dict[str, float], Dict[int, Dict[str, List[float]]], Dict[str, Any]]:
    """Compute per-clip Action-Slot diagnostics directly matching the 4 paper design pillars.

    Returns:
        (clip_metrics, per_slot_updates, vis_extras)
    """
    sa = model.slot_attention
    T, H, W = grid_thw
    N = T * H * W
    S_act = model.num_slots
    S_all = sa.num_slots

    q = sa_cache["q"][0].float()           # (S_all, D)
    k = sa_cache["k"][0].float()           # (N, D)
    v = sa_cache["v"][0].float()           # (N, D)
    slots_pre = sa_cache["slots_pre_ffn"][0].float()    # (S_kept, D)
    slots_post = sa_cache["slots_post_ffn"][0].float()  # (S_kept, D)
    ffn_delta = sa_cache["ffn_delta"][0].float()        # (S_kept, D)

    # Exact SlotAttention logits and normalized attention maps
    dots = (q @ k.transpose(0, 1)) * sa.scale           # (S_all, N)
    attn_ori = dots.softmax(dim=0) + sa.eps             # (S_all, N) slot-wise competition
    attn_tok = attn_ori / attn_ori.sum(dim=-1, keepdim=True)  # (S_all, N) token-normalized aggregation weights

    slot_pos_np, _ = _get_slot_gt_info(actor_gt_64, S_act, is_reduced_head)
    slot_pos_t = torch.from_numpy(slot_pos_np).to(dots.device)
    slot_neg_t = ~slot_pos_t

    # Align BG mask at slot resolution (T, H, W) and also at supervision resolution (T_mask, 32, 96)
    fg_m3d, bg_m3d = _align_bg_mask_3d(bg_seg.to(dots.device), T, H, W)
    fg_flat = fg_m3d.reshape(-1)  # (N,)
    bg_flat = bg_m3d.reshape(-1)  # (N,)

    out: Dict[str, float] = {
        "dots_std": float(dots.std().item()),
        "dots_abs_max": float(dots.abs().max().item()),
    }
    per_slot: Dict[int, Dict[str, List[float]]] = {
        s: {
            "pos_attn_mean": [], "pos_attn_max": [], "pos_area_gt02_pct": [],
            "neg_attn_mean": [], "neg_fa_gt02_pct": [],
            "pos_fg_focus_pct": [], "pos_temporal_entropy": [],
            "dot_pos_peak": [], "gap_vs_bg_peak": [],
            "pos_vs_global_v_cos": [], "neg_vs_global_v_cos": [],
        }
        for s in range(S_act)
    }

    # 1. PE-to-Feature Ratios (2D Sin-Cos PE + 3D SoftPositionEmbed3D)
    pe_in = sa_cache.get("pe_in")    # (1, T, H, W, D) = conv3d + PE_2D
    pe_out = sa_cache.get("pe_out")  # (1, T, H, W, D) = conv3d + PE_2D + PE_3D
    if pe_in is not None and pe_out is not None:
        vis_raw = conv3d_feat[0].float().permute(1, 2, 3, 0)  # (T, H, W, D)
        pe2d = pe_in[0].float() - vis_raw
        pe3d = pe_out[0].float() - pe_in[0].float()
        vis_norm = float(torch.linalg.vector_norm(vis_raw, dim=-1).mean().item())
        out["pe2d_to_feat_ratio"] = float(torch.linalg.vector_norm(pe2d, dim=-1).mean().item()) / (vis_norm + 1e-8)
        out["pe3d_to_feat_ratio"] = float(torch.linalg.vector_norm(pe3d, dim=-1).mean().item()) / (vis_norm + 1e-8)

    # 2. Slot-wise softmax entropy & competition margin on FG vs BG
    p_safe = attn_ori.clamp(min=1e-7)
    ent_all = -(p_safe * p_safe.log()).sum(dim=0) / float(np.log(S_all))  # (N,) in [0, 1]
    if fg_flat.any():
        out["attn_entropy_fg"] = float(ent_all[fg_flat].mean().item())
        top2_fg = torch.topk(dots[:, fg_flat], k=min(2, S_all), dim=0).values
        if top2_fg.shape[0] == 2:
            out["dots_margin_fg"] = float((top2_fg[0] - top2_fg[1]).mean().item())
    if bg_flat.any():
        out["attn_entropy_bg"] = float(ent_all[bg_flat].mean().item())

    # 3. Background Slot Guidance (L_bg) at native + upsampled supervision resolution (32x96 every 4 frames)
    bg_idx = S_all - 1 if has_bg_slot else -1
    if has_bg_slot:
        bg_attn_flat = attn_ori[bg_idx]  # (N,)
        if bg_flat.any():
            out["bg_slot_on_bg_mean"] = float(bg_attn_flat[bg_flat].mean().item())
        if fg_flat.any():
            out["bg_slot_on_fg_mean"] = float(bg_attn_flat[fg_flat].mean().item())
        if bg_flat.any() and fg_flat.any():
            out["bg_slot_fg_bg_logit_gap"] = float(
                (dots[bg_idx, bg_flat].mean() - dots[bg_idx, fg_flat].mean()).item()
            )

        # Exact supervision-grid evaluation (4 frames x 32 x 96) matching ActionSlotLoss
        bg_attn_3d = bg_attn_flat.view(T, H, W)
        T_mask, _, Hm, Wm = bg_seg.shape
        step_t = max(1, T // T_mask)
        bg_sub = bg_attn_3d[::step_t][:T_mask].unsqueeze(1)  # (T_mask, 1, H, W)
        bg_up = F.interpolate(bg_sub, size=(Hm, Wm), mode="bilinear", align_corners=False).clamp(1e-6, 1.0 - 1e-6)
        bg_gt = bg_seg.to(bg_up.device).float().clamp(0.0, 1.0)

        out["bg_slot_bce"] = float(F.binary_cross_entropy(bg_up, bg_gt).item())
        pred_bin = bg_up > 0.5
        gt_bin = bg_gt > 0.5
        inter = float((pred_bin & gt_bin).sum().item())
        union = float((pred_bin | gt_bin).sum().item())
        out["bg_slot_iou"] = inter / max(union, 1.0)
        out["bg_slot_dice"] = float((2.0 * (bg_up * bg_gt).sum() / (bg_up.sum() + bg_gt.sum() + 1e-8)).item())

        # Who wins argmax on foreground road-corridor tokens? (BG vs Positive Slots vs Negative Slots)
        if fg_flat.any():
            winners_fg = attn_ori[:, fg_flat].argmax(dim=0)  # (N_fg,)
            n_fg = float(fg_flat.sum().item())
            out["bg_slot_leak_fg_pct"] = float((winners_fg == bg_idx).sum().item()) / n_fg * 100.0
            pos_ids = torch.where(slot_pos_t)[0]
            neg_ids = torch.where(slot_neg_t)[0]
            if len(pos_ids) > 0:
                won_pos = torch.isin(winners_fg, pos_ids).sum().item()
                out["fg_claimed_by_pos_pct"] = float(won_pos) / n_fg * 100.0
            if len(neg_ids) > 0:
                won_neg = torch.isin(winners_fg, neg_ids).sum().item()
                out["neg_slot_win_fg_pct"] = float(won_neg) / n_fg * 100.0

    # 4. Positive vs Negative Action Slots (L_neg, localization, temporal dynamics, global-V divergence)
    act_attn = attn_ori[:S_act]  # (S_act, N)
    v_global = F.normalize(v.mean(dim=0), dim=0, eps=1e-8)  # (D,)
    slots_pre_act = F.normalize(slots_pre[:S_act], dim=-1, eps=1e-8)
    slots_post_act = F.normalize(slots_post[:S_act], dim=-1, eps=1e-8)
    cos_to_vglob = (slots_pre_act @ v_global)  # (S_act,)

    if slot_pos_t.any():
        pos_attn = act_attn[slot_pos_t]  # (K_pos, N)
        out["pos_slot_attn_mean"] = float(pos_attn.mean().item())
        out["pos_slot_attn_max"] = float(pos_attn.amax(dim=-1).mean().item())
        out["pos_slot_active_area_gt02_pct"] = float((pos_attn > attn_thresh).float().mean().item() * 100.0)
        out["pos_slot_vs_global_v_cos"] = float(cos_to_vglob[slot_pos_t].mean().item())

        # Positive slot FG focus, temporal span/entropy, spatial compactness, and peak margin vs BG
        fg_focus_list, t_span_list, t_ent_list, s_ent_list, margin_bg_list = [], [], [], [], []
        pos_indices = torch.where(slot_pos_t)[0].tolist()
        for s_idx in pos_indices:
            a_s = act_attn[s_idx]              # (N,)
            a_3d = a_s.view(T, H, W)
            tot_a = float(a_s.sum().item()) + 1e-8
            fg_foc = float(a_s[fg_flat].sum().item()) / tot_a * 100.0 if fg_flat.any() else 0.0
            fg_focus_list.append(fg_foc)

            # Temporal distribution of slot attention across T frames
            t_mass = a_3d.sum(dim=(1, 2))  # (T,)
            t_prob = (t_mass / (t_mass.sum() + 1e-8)).clamp(min=1e-7)
            t_ent = float(-(t_prob * t_prob.log()).sum().item() / np.log(max(T, 2)))
            t_active_frames = float((a_3d.amax(dim=(1, 2)) > attn_thresh).float().mean().item() * 100.0)
            t_span_list.append(t_active_frames)
            t_ent_list.append(t_ent)

            # Spatial compactness (entropy of token-normalized spatial map averaged over active frames)
            s_mass = a_3d.sum(dim=0).reshape(-1)  # (H*W,)
            s_prob = (s_mass / (s_mass.sum() + 1e-8)).clamp(min=1e-7)
            s_ent = float(-(s_prob * s_prob.log()).sum().item() / np.log(max(H * W, 2)))
            s_ent_list.append(s_ent)

            # Peak token dot logit and gap vs BG
            pk_idx = int(a_s.argmax().item())
            d_pk = float(dots[s_idx, pk_idx].item())
            gap_bg = float((dots[s_idx, pk_idx] - dots[bg_idx, pk_idx]).item()) if has_bg_slot else 0.0
            margin_bg_list.append(gap_bg)

            ps = per_slot[s_idx]
            ps["pos_attn_mean"].append(float(a_s.mean().item()))
            ps["pos_attn_max"].append(float(a_s.max().item()))
            ps["pos_area_gt02_pct"].append(float((a_s > attn_thresh).float().mean().item() * 100.0))
            ps["pos_fg_focus_pct"].append(fg_foc)
            ps["pos_temporal_entropy"].append(t_ent)
            ps["dot_pos_peak"].append(d_pk)
            ps["gap_vs_bg_peak"].append(gap_bg)
            ps["pos_vs_global_v_cos"].append(float(cos_to_vglob[s_idx].item()))

        out["pos_slot_fg_focus_pct"] = float(np.mean(fg_focus_list))
        out["pos_slot_temporal_span_pct"] = float(np.mean(t_span_list))
        out["pos_slot_temporal_entropy"] = float(np.mean(t_ent_list))
        out["pos_slot_spatial_entropy"] = float(np.mean(s_ent_list))
        if has_bg_slot:
            out["dots_margin_pos_vs_bg"] = float(np.mean(margin_bg_list))

        # Co-occurring positive slot spatiotemporal overlap (Paper Appendix F occlusion/competition check)
        if len(pos_indices) >= 2:
            pa_norm = F.normalize(pos_attn, dim=-1, eps=1e-8)
            ov_mat = pa_norm @ pa_norm.T
            off_ov = ov_mat[~torch.eye(len(pos_indices), dtype=torch.bool, device=ov_mat.device)]
            out["pos_cooccur_attn_overlap"] = float(off_ov.mean().item())

    if slot_neg_t.any():
        neg_attn = act_attn[slot_neg_t]  # (K_neg, N)
        out["neg_slot_attn_mean"] = float(neg_attn.mean().item())
        out["neg_slot_attn_max"] = float(neg_attn.amax(dim=-1).mean().item())
        out["neg_slot_fa_gt02_pct"] = float((neg_attn > attn_thresh).float().mean().item() * 100.0)
        out["neg_slot_bce"] = float(
            F.binary_cross_entropy(neg_attn.clamp(1e-6, 1.0 - 1e-6), torch.zeros_like(neg_attn)).item()
        )
        out["neg_slot_vs_global_v_cos"] = float(cos_to_vglob[slot_neg_t].mean().item())

        neg_indices = torch.where(slot_neg_t)[0].tolist()
        for s_idx in neg_indices:
            a_s = act_attn[s_idx]
            ps = per_slot[s_idx]
            ps["neg_attn_mean"].append(float(a_s.mean().item()))
            ps["neg_fa_gt02_pct"].append(float((a_s > attn_thresh).float().mean().item() * 100.0))
            ps["neg_vs_global_v_cos"].append(float(cos_to_vglob[s_idx].item()))

    if "pos_slot_attn_mean" in out and "neg_slot_attn_mean" in out:
        out["pos_neg_attn_ratio"] = out["pos_slot_attn_mean"] / (out["neg_slot_attn_mean"] + 1e-8)

    # 5. Output Slot Geometry & Residual FFN Strength
    sim_s = slots_post_act @ slots_post_act.T
    off_s = sim_s[~torch.eye(S_act, dtype=torch.bool, device=sim_s.device)]
    out["slot_cos_sep"] = float((1.0 - off_s).mean().item())

    pre_norm = torch.linalg.vector_norm(slots_pre[:S_act], dim=-1).mean().item()
    ffn_norm = torch.linalg.vector_norm(ffn_delta[:S_act], dim=-1).mean().item()
    out["slot_ffn_delta_ratio"] = float(ffn_norm / (pre_norm + 1e-8))

    # Positive vs Negative slot vector L2 norm ratio
    if slot_pos_t.any() and slot_neg_t.any():
        s_norms = torch.linalg.vector_norm(slots_post[:S_act], dim=-1)
        out["slot_pos_neg_l2_ratio"] = float(
            (s_norms[slot_pos_t].mean() / (s_norms[slot_neg_t].mean() + 1e-8)).item()
        )

    vis_extras = {
        "attn_ori_3d": attn_ori.view(S_all, T, H, W).detach().cpu().numpy(),
        "slot_pos_mask": slot_pos_np,
    }
    return out, per_slot, vis_extras


def _compute_uniform_attn_ablation_logits(
    model: ActionSlotModel,
    sa_cache: Dict[str, torch.Tensor],
    is_reduced_head: bool,
) -> np.ndarray:
    """Zero-retrain counterfactual ablation: replace SlotAttention weights with uniform 1/N pooling
    (every slot receives the identical global mean Value vector), then pass through the exact same
    FFN + classification head to isolate the net mAP gain from spatiotemporal slot localization.
    """
    sa = model.slot_attention
    v = sa_cache["v"].float()                      # (1, N, D)
    slots_post = sa_cache["slots_post_ffn"]        # (1, S_kept, D)
    ego_pooled = sa_cache.get("ego_pooled")
    ego_x = ego_pooled.reshape(1, -1) if ego_pooled is not None else None

    S_kept = slots_post.shape[1]
    v_mean = v.mean(dim=1, keepdim=True).expand(1, S_kept, -1)
    slots_unif = v_mean + sa.fc2(F.relu(sa.fc1(sa.norm_pre_ff(v_mean))))
    if getattr(model, "use_factorized_motion", False):
        motion_slots_unif = slots_unif[:, :model.num_slots]
        s_bg_unif = slots_unif[:, model.num_slots] if slots_unif.shape[1] > model.num_slots else None
        if "conv3d_obj" in sa_cache:
            x_app = sa_cache["conv3d_obj"].float()
            obj_unif = x_app.mean(dim=(2, 3, 4)).unsqueeze(1).expand(1, model.num_slots, -1)
            grid = x_app.shape[2:]
        else:
            obj_unif = motion_slots_unif
            grid = (16, 8, 24)
        attn_unif = torch.full(
            (1, model.num_slots, *grid),
            1.0 / float(sa.num_slots),
            device=slots_unif.device,
            dtype=slots_unif.dtype,
        )
        _, pred_actor_raw, _ = model.head(
            motion_slots_unif,
            ego_x=ego_x,
            s_bg=s_bg_unif,
            obj_feats=obj_unif,
            attn_mot_vol=attn_unif,
        )
    else:
        slots_unif = slots_unif[:, :model.num_actor_class]
        _, pred_actor_raw = model.head(slots_unif, ego_x=ego_x)
    if is_reduced_head:
        logits_64 = model._process_output(pred_actor_raw)
    else:
        logits_64 = pred_actor_raw
    return torch.sigmoid(logits_64[0].float()).detach().cpu().numpy()


def measure_multitask_gradient_conflict(
    model: ActionSlotModel,
    video_t: torch.Tensor,
    target_dict: Dict[str, Any],
    is_reduced_head: bool,
    device: torch.device,
) -> Dict[str, float]:
    """Measure multi-task gradient cosine similarity and magnitude ratios between:
      - L_actor vs L_attn (L_neg + w_bg * L_bg) at conv3d and backbone.block4
      - L_neg vs L_bg at conv3d
      - L_actor vs L_ego at backbone.block4
    """
    was_training = model.training
    model.eval()
    out: Dict[str, float] = {}

    with torch.enable_grad():
        with torch.no_grad():
            vid = video_t
            if vid.dtype == torch.uint8:
                vid = vid.float().mul_(1.0 / (255.0 * 0.225)).add_(-0.45 / 0.225)
            vid = vid.permute(0, 2, 1, 3, 4)  # (1, 3, T, H, W)
            seq_len = vid.shape[2]
            bb_feats_detached = model.backbone(vid)

        bb_feats = bb_feats_detached.detach().requires_grad_(True)

        # Ego branch
        ego_x = None
        if model.conv3d_ego is not None:
            ego_feat = model.pool_ego(model.conv3d_ego(bb_feats))
            ego_x = ego_feat.reshape(1, model.ego_c)

        _, _, new_seq_len, new_h, new_w = bb_feats.shape
        x_proj = model.conv3d(bb_feats)
        x_proj.retain_grad()

        pe2d = build_2d_sincos_position_embedding(new_h, new_w, model.slot_dim, device=x_proj.device, dtype=x_proj.dtype).unsqueeze(2)
        x = (x_proj + pe2d).permute(0, 2, 3, 4, 1).reshape(1, new_seq_len, new_h, new_w, model.slot_dim)

        slots, attn_masks = model.slot_attention(x)
        attn_masks_raw = attn_masks
        b, n, _ = attn_masks.shape
        attn_masks = attn_masks.view(b * n, 1, new_seq_len, new_h, new_w)
        if seq_len > new_seq_len:
            attn_masks = F.interpolate(attn_masks, size=(seq_len, new_h, new_w), mode="trilinear")
        attn_masks = attn_masks.reshape(b, n, seq_len, new_h, new_w).permute(0, 2, 1, 3, 4)

        if getattr(model, "use_factorized_motion", False):
            motion_slots = slots[:, :model.num_slots]
            s_bg = slots[:, model.num_slots]
            x_app = model.conv3d_obj(bb_feats).permute(0, 2, 3, 4, 1).contiguous()
            attn_mot_raw = attn_masks_raw[:, :model.num_slots, :]
            attn_mot_norm = attn_mot_raw / (attn_mot_raw.sum(dim=-1, keepdim=True) + 1e-8)
            obj_feats = torch.einsum("bmn,bnd->bmd", attn_mot_norm, x_app.reshape(1, -1, model.slot_dim))
            attn_mot_vol = attn_mot_raw.reshape(1, model.num_slots, new_seq_len, new_h, new_w)
            pred_ego, pred_actor, _ = model.head(
                motion_slots,
                ego_x=ego_x,
                s_bg=s_bg,
                obj_feats=obj_feats,
                attn_mot_vol=attn_mot_vol,
            )
        else:
            slots = slots[:, :model.num_actor_class]
            pred_ego, pred_actor = model.head(slots, ego_x=ego_x)

        lbl = {
            "ego": target_dict["ego"].to(device).long().unsqueeze(0),
            "actor": target_dict["actor"].to(device).float().unsqueeze(0),
            "bg_seg": target_dict["bg_seg"].to(device).float().unsqueeze(0),
        }

        # Compute individual loss terms
        loss_ego = model.loss_fn.ego_loss(pred_ego, lbl["ego"])
        if is_reduced_head:
            actor_gt = lbl["actor"]
            p1 = actor_gt[:, 0:24].reshape(1, 2, 12).transpose(1, 2)
            p2 = actor_gt[:, 24:48].reshape(1, 2, 12).transpose(1, 2)
            p3 = actor_gt[:, 48:64].reshape(1, 2, 8).transpose(1, 2)
            fg = torch.cat([p1, p2, p3], dim=1)
            targets_3 = torch.where(fg.sum(dim=-1) == 0, 2, fg.argmax(dim=-1)).long()
            loss_actor = model.loss_fn.actor_loss_reduce(pred_actor, targets_3)
        else:
            loss_actor = F.binary_cross_entropy_with_logits(pred_actor, lbl["actor"])

        attn_dict = model.loss_fn.attn_loss(attn_masks, lbl, validate=False)
        loss_neg = attn_dict.get("attn_loss")
        loss_bg = attn_dict.get("bg_attn_loss")
        loss_attn = None
        if loss_neg is not None and loss_bg is not None:
            loss_attn = loss_neg + loss_bg
        elif loss_neg is not None:
            loss_attn = loss_neg
        elif loss_bg is not None:
            loss_attn = loss_bg

        def _cos_and_ratio(g1: Optional[torch.Tensor], g2: Optional[torch.Tensor]) -> Optional[Tuple[float, float]]:
            if g1 is None or g2 is None:
                return None
            v1 = g1.reshape(-1).float()
            v2 = g2.reshape(-1).float()
            n1 = float(v1.norm().item())
            n2 = float(v2.norm().item())
            if n1 < 1e-9 or n2 < 1e-9:
                return None
            cos = float(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item())
            return cos, n1 / (n2 + 1e-9)

        # Compute gradients cleanly without accumulating into model parameters
        if loss_actor.requires_grad and loss_attn is not None and loss_attn.requires_grad:
            g_act_x, g_act_bb = torch.autograd.grad(loss_actor, (x_proj, bb_feats), retain_graph=True, allow_unused=True)
            g_att_x, g_att_bb = torch.autograd.grad(loss_attn, (x_proj, bb_feats), retain_graph=True, allow_unused=True)

            res = _cos_and_ratio(g_act_x, g_att_x)
            if res is not None:
                out["grad_cos_actor_vs_attn_conv3d"], out["grad_ratio_actor_over_attn_conv3d"] = res
            res_bb = _cos_and_ratio(g_act_bb, g_att_bb)
            if res_bb is not None:
                out["grad_cos_actor_vs_attn_backbone"], out["grad_ratio_actor_over_attn_backbone"] = res_bb

            if loss_neg is not None and loss_bg is not None and loss_neg.requires_grad and loss_bg.requires_grad:
                g_neg_x = torch.autograd.grad(loss_neg, x_proj, retain_graph=True, allow_unused=True)[0]
                g_bg_x = torch.autograd.grad(loss_bg, x_proj, retain_graph=True, allow_unused=True)[0]
                res_nb = _cos_and_ratio(g_neg_x, g_bg_x)
                if res_nb is not None:
                    out["grad_cos_neg_vs_bg_conv3d"], out["grad_ratio_neg_over_bg_conv3d"] = res_nb

            if loss_ego is not None and loss_ego.requires_grad:
                g_ego_bb = torch.autograd.grad(0.5 * loss_ego, bb_feats, retain_graph=False, allow_unused=True)[0]
                res_ae = _cos_and_ratio(g_act_bb, g_ego_bb)
                if res_ae is not None:
                    out["grad_cos_actor_vs_ego_backbone"], out["grad_ratio_actor_over_ego_backbone"] = res_ae

    if was_training:
        model.train()
    return out


# =============================================================================
# 4. MULTI-LABEL, CALIBRATION & REPRESENTATION SEPARABILITY METRICS
# =============================================================================

def compute_binary_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) flattened across all clips x 64 multi-label binary outputs."""
    p = probs.reshape(-1)
    y = targets.reshape(-1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = max(len(p), 1)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            ece += (cnt / n_tot) * abs(acc - conf)
    return float(ece)


def compute_fisher_and_cos_sep(vecs: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Compute multi-class Fisher Discriminant Ratio and inter-class cosine distance."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return float("nan"), float("nan")
    grand_mean = vecs.mean(axis=0)
    sb, sw = 0.0, 0.0
    protos = []
    for c in uniq:
        sub = vecs[labels == c]
        if len(sub) == 0:
            continue
        mu_c = sub.mean(axis=0)
        sb += len(sub) * float(np.sum((mu_c - grand_mean) ** 2))
        sw += float(np.sum((sub - mu_c) ** 2))
        norm_mu = np.linalg.norm(mu_c)
        if norm_mu > 1e-8:
            protos.append(mu_c / norm_mu)
    fisher = sb / (sw + 1e-8)
    cos_sep = float("nan")
    if len(protos) >= 2:
        P = np.stack(protos, axis=0)
        sim = P @ P.T
        off = sim[~np.eye(len(protos), dtype=bool)]
        cos_sep = float(1.0 - off.mean())
    return float(fisher), cos_sep


REVERSE_DIR_MAP = _build_reverse_direction_map()


def compute_taco_multilabel_metrics(
    scores_64: np.ndarray,
    targets_64: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], np.ndarray]:
    """Compute full TACO multi-label metrics (overall mAP, 6 groups, topology, concurrency, per-class AP)."""
    N, C = scores_64.shape
    aps = np.zeros(C, dtype=np.float64)
    active_mask = np.zeros(C, dtype=bool)
    per_class_rows: List[Dict[str, Any]] = []

    # Precompute reverse-direction confusion per class
    rev_conf_list = []

    for c in range(C):
        y_t = targets_64[:, c]
        y_s = scores_64[:, c]
        supp = int((y_t == 1).sum())
        pred_pos = y_s >= threshold
        tp = int(((y_t == 1) & pred_pos).sum())
        fp = int(((y_t == 0) & pred_pos).sum())
        fn = int(((y_t == 1) & (~pred_pos)).sum())
        tn = int(((y_t == 0) & (~pred_pos)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if supp > 0:
            active_mask[c] = True
            try:
                ap = float(average_precision_score(y_t, y_s))
            except Exception:
                ap = 0.0
        else:
            ap = 0.0
        aps[c] = ap

        pos_prob_m = float(y_s[y_t == 1].mean()) if supp > 0 else float("nan")
        neg_prob_m = float(y_s[y_t == 0].mean()) if (N - supp) > 0 else float("nan")

        # Reverse-direction confusion: when class c is active and reverse(c) is absent
        rev_c = REVERSE_DIR_MAP.get(c, -1)
        rev_prob = float("nan")
        if rev_c >= 0:
            m_rev = (y_t == 1) & (targets_64[:, rev_c] == 0)
            if m_rev.any():
                rev_prob = float(scores_64[m_rev, rev_c].mean())
                rev_conf_list.append(rev_prob)

        cname = TACO_64_LABELS[c]
        grp = cname.split(":")[0]
        origin_z, maneuver_t = _classify_topology(cname)

        # Find paired slot_id in 32-slot layout
        slot_id = c
        for s_idx, (cs, cg, _, _) in enumerate(REDUCED_SLOT_PAIRS):
            if c in (cs, cg):
                slot_id = s_idx
                break

        per_class_rows.append({
            "class_id": c,
            "class_name": cname,
            "road_user_group": grp,
            "origin_zone": origin_z,
            "maneuver": maneuver_t,
            "paired_slot_id": slot_id,
            "support": supp,
            "predicted_pos": int(pred_pos.sum()),
            "ap": round(ap, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "pos_prob_mean": round(pos_prob_m, 4) if np.isfinite(pos_prob_m) else np.nan,
            "neg_prob_mean": round(neg_prob_m, 4) if np.isfinite(neg_prob_m) else np.nan,
            "reverse_dir_conf_prob": round(rev_prob, 4) if np.isfinite(rev_prob) else np.nan,
        })

    def _mean_ap(idxs: List[int]) -> float:
        valid = [aps[i] for i in idxs if active_mask[i]]
        return float(np.mean(valid)) if valid else 0.0

    # Overall mAP (matching TACOActionMetric: mean over all 64 classes; also report active-only mAP)
    map_all_64 = float(np.mean(aps))
    map_active = float(np.mean(aps[active_mask])) if active_mask.any() else 0.0

    # Road-user group mAPs (Paper Table 2)
    map_c = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["c"]]))
    map_b = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["b"]]))
    map_p = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["p"]]))
    map_c_plus = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["c+"]]))
    map_b_plus = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["b+"]]))
    map_p_plus = float(np.mean([aps[i] for i in ROAD_USER_GROUPS["p+"]]))

    map_single = _mean_ap(ROAD_USER_GROUPS["c"] + ROAD_USER_GROUPS["b"] + ROAD_USER_GROUPS["p"])
    map_group = _mean_ap(ROAD_USER_GROUPS["c+"] + ROAD_USER_GROUPS["b+"] + ROAD_USER_GROUPS["p+"])

    # Topology & maneuver mAPs
    origin_buckets: Dict[str, List[int]] = {"near_ego": [], "lateral": [], "far_opposite": []}
    maneuver_buckets: Dict[str, List[int]] = {"straight": [], "right_turn": [], "left_turn": [], "crosswalk": []}
    for c, name in enumerate(TACO_64_LABELS):
        oz, mv = _classify_topology(name)
        origin_buckets[oz].append(c)
        maneuver_buckets[mv].append(c)

    # Sample-level multi-label metrics at threshold
    preds_bin = (scores_64 >= threshold).astype(np.int32)
    gt_bin = (targets_64 >= 0.5).astype(np.int32)
    tp_tot = int(((preds_bin == 1) & (gt_bin == 1)).sum())
    fp_tot = int(((preds_bin == 1) & (gt_bin == 0)).sum())
    fn_tot = int(((preds_bin == 0) & (gt_bin == 1)).sum())
    micro_p = tp_tot / max(tp_tot + fp_tot, 1)
    micro_r = tp_tot / max(tp_tot + fn_tot, 1)
    micro_f1 = 2 * micro_p * micro_r / max(micro_p + micro_r, 1e-8)
    macro_f1 = float(np.mean([r["f1"] for r in per_class_rows if r["support"] > 0])) if active_mask.any() else 0.0
    hamming = float((preds_bin != gt_bin).mean())
    exact_match = float((preds_bin == gt_bin).all(axis=1).mean() * 100.0)

    # Optimal threshold search (micro-F1)
    best_thr, best_opt_f1 = threshold, micro_f1
    for thr_cand in np.linspace(0.1, 0.9, 17):
        pb = (scores_64 >= thr_cand).astype(np.int32)
        tp_c = int(((pb == 1) & (gt_bin == 1)).sum())
        fp_c = int(((pb == 1) & (gt_bin == 0)).sum())
        fn_c = int(((pb == 0) & (gt_bin == 1)).sum())
        f1_c = (2 * tp_c) / max(2 * tp_c + fp_c + fn_c, 1)
        if f1_c > best_opt_f1:
            best_opt_f1 = float(f1_c)
            best_thr = float(thr_cand)

    # Concurrency breakdown: clip-level F1 bucketed by # active GT atomic activities k = 1, 2, 3, 4+
    clip_gt_cnt = gt_bin.sum(axis=1)
    clip_tp = ((preds_bin == 1) & (gt_bin == 1)).sum(axis=1)
    clip_fp = ((preds_bin == 1) & (gt_bin == 0)).sum(axis=1)
    clip_fn = ((preds_bin == 0) & (gt_bin == 1)).sum(axis=1)
    clip_f1 = (2.0 * clip_tp) / np.maximum(2.0 * clip_tp + clip_fp + clip_fn, 1.0)

    def _bucket_f1(mask_b: np.ndarray) -> float:
        return float(clip_f1[mask_b].mean()) if mask_b.any() else float("nan")

    overall = {
        "mAP": map_all_64,
        "mAP_active_classes": map_active,
        "active_classes": int(active_mask.sum()),
        "total_clips": int(N),
        "avg_gt_pos_per_clip": float(gt_bin.sum(axis=1).mean()),
        "avg_pred_pos_per_clip": float(preds_bin.sum(axis=1).mean()),
        "mAP_c": map_c,
        "mAP_b": map_b,
        "mAP_p": map_p,
        "mAP_c_plus": map_c_plus,
        "mAP_b_plus": map_b_plus,
        "mAP_p_plus": map_p_plus,
        "mAP_single": map_single,
        "mAP_group": map_group,
        "mAP_near_ego": _mean_ap(origin_buckets["near_ego"]),
        "mAP_lateral": _mean_ap(origin_buckets["lateral"]),
        "mAP_far_opposite": _mean_ap(origin_buckets["far_opposite"]),
        "mAP_straight": _mean_ap(maneuver_buckets["straight"]),
        "mAP_right_turn": _mean_ap(maneuver_buckets["right_turn"]),
        "mAP_left_turn": _mean_ap(maneuver_buckets["left_turn"]),
        "mAP_crosswalk": _mean_ap(maneuver_buckets["crosswalk"]),
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
        "best_micro_f1": float(best_opt_f1),
        "best_micro_f1_thr": float(best_thr),
        "exact_match_pct": float(exact_match),
        "hamming_loss": float(hamming),
        "ece": compute_binary_ece(scores_64, targets_64),
        "pos_prob_mean": float(scores_64[gt_bin == 1].mean()) if (gt_bin == 1).any() else float("nan"),
        "neg_prob_mean": float(scores_64[gt_bin == 0].mean()) if (gt_bin == 0).any() else float("nan"),
        "reverse_dir_conf_prob_mean": float(np.mean(rev_conf_list)) if rev_conf_list else float("nan"),
        "concurrency_f1_k1": _bucket_f1(clip_gt_cnt == 1),
        "concurrency_f1_k2": _bucket_f1(clip_gt_cnt == 2),
        "concurrency_f1_k3": _bucket_f1(clip_gt_cnt == 3),
        "concurrency_f1_k4plus": _bucket_f1(clip_gt_cnt >= 4),
    }
    return overall, per_class_rows, aps


# Precompute static TACO taxonomy tables once for fast O(1) lookup
_LABEL_TO_IDX: Dict[str, int] = {label: idx for idx, label in enumerate(TACO_64_LABELS)}
_PARSED_LABELS: List[Tuple[str, str, str, str]] = []
for _lbl in TACO_64_LABELS:
    _prefix, _direction = _lbl.split(":")
    _src, _dst = _direction.split("-")
    _PARSED_LABELS.append((_prefix, _direction, _src, _dst))

_VEHICLE_PREFIXES: Set[str] = {"c", "c+", "b", "b+"}
_DST_Z: Set[str] = {"z1", "z2", "z3", "z4"}
_DST_C: Set[str] = {"c1", "c2", "c3", "c4"}


def _build_sample_sets(
    gt_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (cross_binding_X, control_C, type_swap_S) index arrays for one clip."""
    gt_set = set(gt_indices.tolist())

    obj_pairs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    obj_actions: Dict[str, Set[str]] = defaultdict(set)
    src_groups: Dict[str, Set[str]] = defaultdict(set)
    dst_groups: Dict[str, Set[str]] = defaultdict(set)

    for idx in gt_indices:
        prefix, direction, src, dst = _PARSED_LABELS[int(idx)]
        obj_pairs[prefix].append((src, dst))
        obj_actions[prefix].add(direction)
        src_groups[prefix].add(src)
        dst_groups[prefix].add(dst)

    cross_set: Set[int] = set()
    for prefix, pairs in obj_pairs.items():
        if len(pairs) < 2:
            continue
        for (o1, d1), (o2, d2) in combinations(pairs, 2):
            if o1 != d2:
                cand_idx = _LABEL_TO_IDX.get(f"{prefix}:{o1}-{d2}")
                if cand_idx is not None and cand_idx not in gt_set:
                    cross_set.add(cand_idx)
            if o2 != d1:
                cand_idx = _LABEL_TO_IDX.get(f"{prefix}:{o2}-{d1}")
                if cand_idx is not None and cand_idx not in gt_set:
                    cross_set.add(cand_idx)

    control_set: Set[int] = set()
    for prefix, srcs in src_groups.items():
        omega = _DST_Z if prefix in _VEHICLE_PREFIXES else _DST_C
        available_dst = omega - dst_groups[prefix]
        for s in srcs:
            for d in available_dst:
                if s != d:
                    cand_idx = _LABEL_TO_IDX.get(f"{prefix}:{s}-{d}")
                    if cand_idx is not None and cand_idx not in gt_set:
                        control_set.add(cand_idx)

    type_swap_set: Set[int] = set()
    if len(obj_actions) >= 2:
        for obj_a, obj_b in combinations(obj_actions.keys(), 2):
            for action in obj_actions[obj_b]:
                cand_idx = _LABEL_TO_IDX.get(f"{obj_a}:{action}")
                if cand_idx is not None and cand_idx not in gt_set:
                    type_swap_set.add(cand_idx)
            for action in obj_actions[obj_a]:
                cand_idx = _LABEL_TO_IDX.get(f"{obj_b}:{action}")
                if cand_idx is not None and cand_idx not in gt_set:
                    type_swap_set.add(cand_idx)

    return (
        np.fromiter(cross_set, dtype=np.int64),
        np.fromiter(control_set, dtype=np.int64),
        np.fromiter(type_swap_set, dtype=np.int64),
    )


def compute_taco_cross_error_metrics(
    scores_64: np.ndarray,
    targets_64: np.ndarray,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute cross-binding & type-swap diagnostics from (B, 64) probabilities and binary targets."""
    scores_64 = np.asarray(scores_64, dtype=np.float64)
    targets_64 = np.asarray(targets_64)
    n_clips = scores_64.shape[0]

    cross_fa_per_clip: List[float] = []
    control_fa_per_clip: List[float] = []
    auc_per_clip: List[float] = []
    violation_per_clip: List[float] = []
    type_swap_scores: List[np.ndarray] = []

    for i in range(n_clips):
        gt_idx = np.flatnonzero(targets_64[i] > 0.5)
        if gt_idx.size == 0:
            continue

        cross_idx, control_idx, type_swap_idx = _build_sample_sets(gt_idx)
        row_scores = scores_64[i]

        if cross_idx.size > 0:
            cross_scores = row_scores[cross_idx]
            gt_scores = row_scores[gt_idx]

            cross_fa_per_clip.append(float(cross_scores.mean()))
            auc_per_clip.append(float((gt_scores[:, None] > cross_scores[None, :]).mean()))
            violation_per_clip.append(float((cross_scores > gt_scores.min()).mean()))

        if control_idx.size > 0:
            control_fa_per_clip.append(float(row_scores[control_idx].mean()))

        if type_swap_idx.size > 0:
            type_swap_scores.append(row_scores[type_swap_idx])

    cross_binding_fa = float(np.mean(cross_fa_per_clip)) if cross_fa_per_clip else float("nan")
    control_fa = float(np.mean(control_fa_per_clip)) if control_fa_per_clip else float("nan")

    if np.isfinite(cross_binding_fa) and np.isfinite(control_fa):
        cross_binding_ratio = cross_binding_fa / (control_fa + eps)
    else:
        cross_binding_ratio = float("nan")

    binding_auc = float(np.mean(auc_per_clip)) if auc_per_clip else float("nan")
    binding_violation_rate = float(np.mean(violation_per_clip)) if violation_per_clip else float("nan")
    type_swap_fa = float(np.concatenate(type_swap_scores).mean()) if type_swap_scores else float("nan")

    return {
        "cross_binding_fa": cross_binding_fa,
        "cross_binding_ratio": cross_binding_ratio,
        "binding_auc": binding_auc,
        "binding_violation_rate": binding_violation_rate,
        "type_swap_fa": type_swap_fa,
    }
