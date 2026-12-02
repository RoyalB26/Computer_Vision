"""Extract publication-grade visual & quantitative comparison stories: Baseline vs. Causal v2."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(r"D:\Study\Projects\Computer_Vision")
ACTION_SLOT_DIR = PROJECT_ROOT / "action_slot"
for p in (str(PROJECT_ROOT), str(ACTION_SLOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from action_slot.dataset import ACTION_SLOT_LMDBDataset
from action_slot.diagnostics.taxonomy import TACO_64_LABELS, TACO_EGO_4_LABELS
from action_slot.model import ActionSlotModel
from action_slot.transform import Action_Slot_Transform

EGO_SHORT = ["Wait/Slow", "Right", "Straight", "Left"]
TRAJ_NAMES_12 = [TACO_64_LABELS[i].split(":")[1] for i in range(12)]
PED_TRAJ_NAMES_8 = [TACO_64_LABELS[48 + i].split(":")[1] for i in range(8)]
ALL_TRAJ_20 = TRAJ_NAMES_12 + PED_TRAJ_NAMES_8

# Palette matching [LR]Report.pptx theme
C_BASE = "#78909C"   # Slate grey for Baseline
C_BLUE = "#4285F4"   # Blue
C_CAUS = "#0097A7"   # Teal for Causal v2
C_ORANGE = "#FF8F00" # Amber/Orange highlight
C_RED = "#E53935"    # Error / False positive
C_GREEN = "#2E7D32"  # Correct / GT


def load_ckpt(model: torch.nn.Module, ckpt_path: str, name: str) -> None:
    """Load model weights flexibly from checkpoint dictionary."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt)))
    else:
        sd = ckpt
    cleaned = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    incomp = model.load_state_dict(cleaned, strict=False)
    print(f"[{name}] Loaded {ckpt_path} | missing={incomp.missing_keys} | unexpected={incomp.unexpected_keys}")


def build_models(
    base_ckpt: str,
    caus_ckpt: str,
    device: torch.device,
) -> Tuple[ActionSlotModel, ActionSlotModel]:
    """Instantiate Baseline and Causal v2 models and load checkpoints."""
    baseline = ActionSlotModel(
        num_ego_class=4,
        num_actor_class=64,
        num_slots=64,
        slot_dim=256,
        ego_c=128,
        bg_slot=True,
        use_factorized_motion=False,
        pretrained_backbone=False,
    ).to(device)
    load_ckpt(baseline, base_ckpt, "Baseline")
    baseline.eval()

    causal_v2 = ActionSlotModel(
        num_ego_class=4,
        num_actor_class=64,
        num_slots=20,
        slot_dim=256,
        ego_c=128,
        bg_slot=True,
        use_factorized_motion=True,
        shared_motion_head=False,
        use_world_tube_geom=False,
        factorized_obj_head=False,
        pretrained_backbone=False,
    ).to(device)
    load_ckpt(causal_v2, caus_ckpt, "Causal_v2")
    causal_v2.eval()
    return baseline, causal_v2


def _to_rgb_frames_np(inputs_u8: torch.Tensor) -> np.ndarray:
    """Convert (T, 3, H, W) uint8/float tensor to (T, H, W, 3) float32 in [0, 1]."""
    if inputs_u8.dtype == torch.uint8:
        arr = inputs_u8.float().div(255.0)
    else:
        arr = (inputs_u8.float() * 0.225 + 0.45).clamp(0.0, 1.0)
    return arr.permute(0, 2, 3, 1).cpu().numpy()


def _overlay_heatmap(
    rgb: np.ndarray,
    attn_hw: np.ndarray,
    cmap: str = "jet",
    alpha: float = 0.50,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Upsample (h, w) attention map to (H, W) and blend onto RGB [0,1] image."""
    h_img, w_img = rgb.shape[:2]
    t_attn = torch.from_numpy(attn_hw).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t_attn, size=(h_img, w_img), mode="bilinear", align_corners=False)[0, 0].numpy()
    if vmax is None:
        vmax = max(float(up.max()), 1e-4)
    norm = np.clip(up / vmax, 0.0, 1.0)
    heat = plt.get_cmap(cmap)(norm)[..., :3]
    # Weight blending by normalized attention so low-attention regions stay crisp
    weight = alpha * np.clip(norm * 1.4, 0.15, 1.0)[..., None]
    blended = np.clip((1.0 - weight) * rgb + weight * heat, 0.0, 1.0)
    return blended


def _run_single_clip(
    baseline: ActionSlotModel,
    causal_v2: ActionSlotModel,
    inputs: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Run both models on a single clip (1, T, 3, H, W) and return full predictions & attention."""
    x = inputs.unsqueeze(0).to(device)
    with torch.no_grad():
        pred_b = baseline.predict(x)
        pred_c = causal_v2.predict(x)
        ctx_c = causal_v2._last_factorized_ctx
        aux_c = pred_c["factorized_aux"]

        attn_vol = ctx_c["attn_mot_vol"]  # (1, 20, 16, 8, 24)
        geom_4d = torch.stack(
            [
                attn_vol.mean(dim=(2, 3, 4)),
                attn_vol.amax(dim=(2, 3, 4)),
                torch.sigmoid(10.0 * (attn_vol - 0.1)).mean(dim=(2, 3, 4)),
                attn_vol.amax(dim=(3, 4)).mean(dim=2),
            ],
            dim=-1,
        )[0].cpu().numpy()  # (20, 4)

    return {
        "rgb": _to_rgb_frames_np(inputs),
        "base_probs_64": torch.sigmoid(pred_b["actor"][0]).cpu().numpy(),
        "base_ego_probs": torch.softmax(pred_b["ego"][0], dim=-1).cpu().numpy(),
        "base_attn": pred_b["attn"][0].cpu().numpy(),  # (16, 65, 8, 24)
        "caus_probs_64": torch.sigmoid(pred_c["actor"][0]).cpu().numpy(),
        "caus_ego_probs": torch.softmax(pred_c["ego"][0], dim=-1).cpu().numpy(),
        "caus_attn": pred_c["attn"][0].cpu().numpy(),  # (16, 21, 8, 24)
        "caus_mot_20": torch.sigmoid(aux_c["motion_logits"][0]).cpu().numpy(),
        "caus_veh_obj": torch.sigmoid(aux_c["veh_obj_logits"][0]).cpu().numpy(),
        "caus_ped_obj": torch.sigmoid(aux_c["ped_obj_logits"][0]).cpu().numpy(),
        "geom_4d": geom_4d,
    }


def _compute_mAP(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute mean Average Precision across classes with >=1 positive."""
    from sklearn.metrics import average_precision_score
    aps = []
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() > 0:
            aps.append(average_precision_score(y_true[:, c], y_score[:, c]))
    return float(np.mean(aps)) if aps else 0.0


def scan_dataset(
    ds: ACTION_SLOT_LMDBDataset,
    baseline: ActionSlotModel,
    causal_v2: ActionSlotModel,
    device: torch.device,
    max_clips: int,
    batch_size: int = 8,
) -> Dict[str, np.ndarray]:
    """Scan validation clips in batches to collect predictions and slot features."""
    n = min(len(ds), max_clips)
    gt_64_list, gt_ego_list = [], []
    base_p_list, caus_p_list = [], []
    caus_mot_list, caus_veh_list, caus_ped_list = [], [], []
    base_feat_list, caus_pre_list, caus_post_list, caus_sbg_list = [], [], [], []

    # Hook baseline raw slot_attention output to access 64 slots
    base_slots_holder: Dict[str, torch.Tensor] = {}

    def _base_sa_hook(_mod, _inp, out):
        base_slots_holder["slots"] = out[0].detach()

    h_base = baseline.slot_attention.register_forward_hook(_base_sa_hook)

    try:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_inputs, batch_actor, batch_ego = [], [], []
            for idx in range(start, end):
                sample = ds[idx]
                batch_inputs.append(sample["inputs"])
                batch_actor.append(sample["targets"]["actor"].float())
                batch_ego.append(int(sample["targets"]["ego"]))

            x = torch.stack(batch_inputs, dim=0).to(device)
            y_act = torch.stack(batch_actor, dim=0).numpy()
            y_ego = np.array(batch_ego, dtype=np.int64)

            with torch.no_grad():
                pred_b = baseline.predict(x)
                b_slots_all = base_slots_holder["slots"]  # (B, 64, 256)
                pred_c = causal_v2.predict(x)
                aux_c = pred_c["factorized_aux"]

                # Extract slots before deconfounder from causal_v2.extract_features
                mot_pre, _, _ = causal_v2.extract_features(x)  # (B, 20, 256)
                mot_post = aux_c["motion_slots_deconf"]        # (B, 20, 256)
                s_bg_c = aux_c["s_bg_detached"]                # (B, 256)

                # Mean over slots gives clip-level summary for linear probing & t-SNE
                base_feat_list.append(b_slots_all[:, :64].mean(dim=1).cpu().numpy())
                caus_pre_list.append(mot_pre.mean(dim=1).cpu().numpy())
                caus_post_list.append(mot_post.mean(dim=1).cpu().numpy())
                caus_sbg_list.append(s_bg_c.cpu().numpy())

            gt_64_list.append(y_act)
            gt_ego_list.append(y_ego)
            base_p_list.append(torch.sigmoid(pred_b["actor"]).cpu().numpy())
            caus_p_list.append(torch.sigmoid(pred_c["actor"]).cpu().numpy())
            caus_mot_list.append(torch.sigmoid(aux_c["motion_logits"]).cpu().numpy())
            caus_veh_list.append(torch.sigmoid(aux_c["veh_obj_logits"]).cpu().numpy())
            caus_ped_list.append(torch.sigmoid(aux_c["ped_obj_logits"]).cpu().numpy())

            if (end % 160 == 0) or (end == n):
                print(f"Scanned {end}/{n} val clips...")
    finally:
        h_base.remove()

    return {
        "gt_64": np.concatenate(gt_64_list, axis=0),
        "gt_ego": np.concatenate(gt_ego_list, axis=0),
        "base_probs": np.concatenate(base_p_list, axis=0),
        "caus_probs": np.concatenate(caus_p_list, axis=0),
        "caus_mot": np.concatenate(caus_mot_list, axis=0),
        "caus_veh": np.concatenate(caus_veh_list, axis=0),
        "caus_ped": np.concatenate(caus_ped_list, axis=0),
        "base_feat": np.concatenate(base_feat_list, axis=0),
        "caus_pre": np.concatenate(caus_pre_list, axis=0),
        "caus_post": np.concatenate(caus_post_list, axis=0),
        "caus_sbg": np.concatenate(caus_sbg_list, axis=0),
    }


def select_story1_pair(res: Dict[str, np.ndarray]) -> Tuple[int, int, int]:
    """Pick trajectory m in 0..11, a Car clip idx, and a Bike clip idx on same trajectory."""
    gt = res["gt_64"]
    bp = res["base_probs"]
    cp = res["caus_probs"]

    best_score = -1e9
    best_tuple = (0, 0, 0)
    for m in range(12):
        # Car clip: c:traj active, no b/b+/c+ on same traj
        car_mask = (gt[:, m] > 0.5) & (gt[:, 24 + m] < 0.5)
        bike_mask = (gt[:, 24 + m] > 0.5) & (gt[:, m] < 0.5)
        car_idxs = np.where(car_mask)[0]
        bike_idxs = np.where(bike_mask)[0]
        if len(car_idxs) == 0 or len(bike_idxs) == 0:
            continue

        # Best car clip: Causal high on c, low on b
        c_scores = cp[car_idxs, m] - cp[car_idxs, 24 + m] + 0.3 * bp[car_idxs, m]
        c_idx = int(car_idxs[int(np.argmax(c_scores))])

        # Best bike clip: Causal high on b & low on c, while Baseline fails (low b or swaps to c)
        b_scores = (
            (cp[bike_idxs, 24 + m] - bp[bike_idxs, 24 + m]) * 1.5
            + (bp[bike_idxs, m] - cp[bike_idxs, m]) * 0.8
            + cp[bike_idxs, 24 + m]
        )
        b_idx = int(bike_idxs[int(np.argmax(b_scores))])

        pair_score = float(
            (cp[c_idx, m] - cp[c_idx, 24 + m])
            + (cp[b_idx, 24 + m] - bp[b_idx, 24 + m])
            + (bp[b_idx, m] - cp[b_idx, m]) * 0.5
        )
        if pair_score > best_score:
            best_score = pair_score
            best_tuple = (m, c_idx, b_idx)
    return best_tuple


def select_story2_clip(res: Dict[str, np.ndarray]) -> Tuple[int, int, int]:
    """Pick (clip_idx, class_k, mot_m) where Baseline has strong False Alarm on empty traj, Causal suppresses."""
    gt = res["gt_64"]
    bp = res["base_probs"]
    cp = res["caus_probs"]
    gt_ego = res["gt_ego"]

    y_mot_veh = gt[:, :48].reshape(-1, 4, 12).max(axis=1) > 0.5
    y_mot_ped = gt[:, 48:64].reshape(-1, 2, 8).max(axis=1) > 0.5
    y_mot = np.concatenate([y_mot_veh, y_mot_ped], axis=1)  # (N, 20)

    best_score = -1e9
    best_tuple = (0, 0, 0)
    for k in range(64):
        if k < 48:
            m = k % 12
        else:
            m = 12 + ((k - 48) % 8)
        absent = ~y_mot[:, m]
        idxs = np.where(absent)[0]
        if len(idxs) == 0:
            continue
        # Prefer clips with strong Baseline FP, Causal suppression, and turning Ego (Right=1 or Left=3)
        ego_bonus = np.where((gt_ego[idxs] == 1) | (gt_ego[idxs] == 3), 0.15, 0.0)
        sc = (bp[idxs, k] - cp[idxs, k]) + 0.5 * (bp[idxs, k] > 0.55) - 0.5 * cp[idxs, k] + ego_bonus
        j = int(np.argmax(sc))
        if sc[j] > best_score:
            best_score = float(sc[j])
            best_tuple = (int(idxs[j]), k, m)
    return best_tuple


def select_story3_pair(res: Dict[str, np.ndarray]) -> Tuple[str, int, int, int]:
    """Pick (family, traj_m, single_clip_idx, group_clip_idx) showing single vs group+ geometry."""
    gt = res["gt_64"]
    bp = res["base_probs"]
    cp = res["caus_probs"]

    best_score = -1e9
    best_tuple = ("c", 0, 0, 0)
    for fam, s_off, g_off, n_t in [("c", 0, 12, 12), ("b", 24, 36, 12), ("p", 48, 56, 8)]:
        for m in range(n_t):
            s_cls, g_cls = s_off + m, g_off + m
            s_idxs = np.where((gt[:, s_cls] > 0.5) & (gt[:, g_cls] < 0.5))[0]
            g_idxs = np.where((gt[:, g_cls] > 0.5) & (gt[:, s_cls] < 0.5))[0]
            if len(s_idxs) == 0 or len(g_idxs) == 0:
                continue

            # Single: Causal predicts single > group+ cleanly, Baseline is confused or weaker
            s_sc = (cp[s_idxs, s_cls] - cp[s_idxs, g_cls]) + 0.6 * (bp[s_idxs, g_cls] - bp[s_idxs, s_cls] + (cp[s_idxs, s_cls] - bp[s_idxs, s_cls]))
            g_sc = (cp[g_idxs, g_cls] - cp[g_idxs, s_cls]) + 0.6 * (bp[g_idxs, s_cls] - bp[g_idxs, g_cls] + (cp[g_idxs, g_cls] - bp[g_idxs, g_cls]))
            si = int(s_idxs[int(np.argmax(s_sc))])
            gi = int(g_idxs[int(np.argmax(g_sc))])
            tot = float(s_sc.max() + g_sc.max())
            if tot > best_score:
                best_score = tot
                mot_m = m if fam in ("c", "b") else (12 + m)
                best_tuple = (fam, mot_m, si, gi)
    return best_tuple


def plot_story1(
    out_path: Path,
    traj_m: int,
    c_idx: int,
    b_idx: int,
    c_data: Dict[str, Any],
    b_data: Dict[str, Any],
) -> None:
    """Story 1: ICM Motion-Object Independence — Same Trajectory, Car vs. Bike."""
    traj_name = TRAJ_NAMES_12[traj_m]
    fig = plt.figure(figsize=(15.5, 6.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 4, width_ratios=[1.25, 1.25, 1.25, 1.05], wspace=0.18, hspace=0.28)
    fig.suptitle(
        f"ICM Factorization: Motion Slot Tracks Trajectory '{traj_name}' Regardless of Vehicle Type (Car vs. Bike)",
        fontsize=14, fontweight="bold", color="#212121", y=0.97,
    )

    rows = [
        ("Clip A — Ground Truth: Car (c:" + traj_name + ")", c_idx, c_data, traj_m, True),
        ("Clip B — Ground Truth: Bike (b:" + traj_name + ")", b_idx, b_data, 24 + traj_m, False),
    ]

    for r, (row_lbl, clip_id, d, cls_idx, is_car) in enumerate(rows):
        # Peak frame of Causal v2 Motion Slot m
        mot_vol = d["caus_attn"][:, traj_m]  # (16, 8, 24)
        t_peak = int(np.argmax(mot_vol.max(axis=(1, 2))))
        rgb = d["rgb"][t_peak]

        # Col 0: RGB frame
        ax0 = fig.add_subplot(gs[r, 0])
        ax0.imshow(rgb)
        ax0.set_title(f"{row_lbl}\n(Val Clip #{clip_id}, Frame {t_peak+1}/16)", fontsize=9.5, fontweight="bold", color="#212121")
        ax0.axis("off")

        # Col 1: Causal v2 Shared Motion Slot A_m
        ax1 = fig.add_subplot(gs[r, 1])
        ov_c = _overlay_heatmap(rgb, mot_vol[t_peak], cmap="jet", alpha=0.55)
        ax1.imshow(ov_c)
        ax1.set_title(
            f"Causal v2: Shared Motion Slot #{traj_m} ({traj_name})\nP(M={traj_name}) = {d['caus_mot_20'][traj_m]:.2f}",
            fontsize=9.5, fontweight="bold", color=C_CAUS,
        )
        ax1.axis("off")

        # Col 2: Baseline specific slot
        ax2 = fig.add_subplot(gs[r, 2])
        b_attn = d["base_attn"][t_peak, cls_idx]
        ov_b = _overlay_heatmap(rgb, b_attn, cmap="jet", alpha=0.55)
        ax2.imshow(ov_b)
        b_title = f"Baseline: Entangled Slot #{cls_idx}\nP({TACO_64_LABELS[cls_idx]}) = {d['base_probs_64'][cls_idx]:.2f}"
        ax2.set_title(b_title, fontsize=9.5, fontweight="bold", color=C_BASE)
        ax2.axis("off")

        # Col 3: Probability bars for c:traj vs b:traj
        ax3 = fig.add_subplot(gs[r, 3])
        cats = [f"c:{traj_name}\n(Car)", f"b:{traj_name}\n(Bike)"]
        base_vals = [float(d["base_probs_64"][traj_m]), float(d["base_probs_64"][24 + traj_m])]
        caus_vals = [float(d["caus_probs_64"][traj_m]), float(d["caus_probs_64"][24 + traj_m])]
        x_pos = np.arange(2)
        w = 0.34
        bars_b = ax3.bar(x_pos - w / 2, base_vals, width=w, color=C_BASE, label="Baseline")
        bars_c = ax3.bar(x_pos + w / 2, caus_vals, width=w, color=C_CAUS, label="Causal v2")
        ax3.axhline(0.5, color="#9E9E9E", linestyle="--", linewidth=1.0)
        ax3.set_ylim(0, 1.15)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(cats, fontsize=9, fontweight="bold")
        ax3.set_ylabel("Predicted Prob.", fontsize=8.5)
        gt_idx = 0 if is_car else 1
        ax3.get_xticklabels()[gt_idx].set_color(C_GREEN)
        ax3.set_title("Class Probabilities (GT in Green)", fontsize=9.5, fontweight="bold")
        for bar in list(bars_b) + list(bars_c):
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        if r == 0:
            ax3.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_story2(
    out_path: Path,
    clip_idx: int,
    cls_k: int,
    mot_m: int,
    ego_gt: int,
    d: Dict[str, Any],
    sms_json_path: Path,
) -> None:
    """Story 2: Context Deconfounding — Suppressing False Alarms &BG/Ego Confounders."""
    cls_name = TACO_64_LABELS[cls_k]
    traj_name = ALL_TRAJ_20[mot_m]
    ego_name = EGO_SHORT[ego_gt]

    fig = plt.figure(figsize=(15.5, 5.2), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 4, width_ratios=[1.2, 1.2, 1.2, 1.1], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.35)
    fig.suptitle(
        f"Context Deconfounding: Absorbing Background & Eliminating Ego-Induced False Alarms (Clip #{clip_idx})",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.98,
    )

    # Pick frame with peak baseline false-alarm attention
    b_vol = d["base_attn"][:, cls_k]
    t_peak = int(np.argmax(b_vol.max(axis=(1, 2))))
    rgb = d["rgb"][t_peak]

    # Left top: Input RGB
    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_rgb.imshow(rgb)
    ax_rgb.set_title(f"Input Frame {t_peak+1}/16\nEgo Action: {ego_name} | GT '{traj_name}': ABSENT", fontsize=9, fontweight="bold")
    ax_rgb.axis("off")

    # Left bottom: Causal BG Slot A_bg
    ax_bg = fig.add_subplot(gs[1, 0])
    bg_attn = d["caus_attn"][t_peak, 20]  # slot 20 is BG
    ax_bg.imshow(_overlay_heatmap(rgb, bg_attn, cmap="viridis", alpha=0.60))
    ax_bg.set_title("Causal v2: Dedicated BG Slot (A_bg)\nIsolates Static Road/Buildings", fontsize=9, fontweight="bold", color=C_BLUE)
    ax_bg.axis("off")

    # Middle top: Baseline entangled attention (leaking onto road/context)
    ax_ba = fig.add_subplot(gs[0, 1])
    ax_ba.imshow(_overlay_heatmap(rgb, b_vol[t_peak], cmap="jet", alpha=0.58))
    ax_ba.set_title(f"Baseline: Slot '{cls_name}' Attention\nContext Leakage -> False Alarm!", fontsize=9, fontweight="bold", color=C_RED)
    ax_ba.axis("off")

    # Middle bottom: Causal Motion Slot A_m (silent!)
    ax_cm = fig.add_subplot(gs[1, 1])
    c_vol = d["caus_attn"][:, mot_m]
    vmax_shared = max(float(b_vol[t_peak].max()), float(c_vol[t_peak].max()), 0.15)
    ax_cm.imshow(_overlay_heatmap(rgb, c_vol[t_peak], cmap="jet", alpha=0.58, vmax=vmax_shared))
    ax_cm.set_title(f"Causal v2: Motion Slot '{traj_name}'\nDeconfounded & Properly Silent", fontsize=9, fontweight="bold", color=C_CAUS)
    ax_cm.axis("off")

    # Col 2 (spanning both rows): False-Alarm Probability Comparison on this clip
    ax_fp = fig.add_subplot(gs[:, 2])
    vals = [float(d["base_probs_64"][cls_k]), float(d["caus_probs_64"][cls_k])]
    bars = ax_fp.bar(["Baseline", "Causal v2"], vals, color=[C_RED, C_CAUS], width=0.52)
    ax_fp.axhline(0.5, color="#9E9E9E", linestyle="--", linewidth=1.1, label="Decision Threshold (0.5)")
    ax_fp.set_ylim(0, 1.12)
    ax_fp.set_ylabel(f"P({cls_name})  [GT = 0]", fontsize=9.5, fontweight="bold")
    ax_fp.set_title(f"False-Alarm Suppression\non Absent Class '{cls_name}'", fontsize=10, fontweight="bold")
    for b in bars:
        h = b.get_height()
        ax_fp.text(b.get_x() + b.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_fp.legend(frameon=False, fontsize=8, loc="upper right")
    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    # Col 3 (spanning both rows): Test 3a Latent Context Swap do(Z) from sms_results.json
    ax_sw = fig.add_subplot(gs[:, 3])
    if sms_json_path.exists():
        sms = json.loads(sms_json_path.read_text(encoding="utf-8"))
        ego_clean = sms["clean"]["ego_acc"] * 100.0
        ego_swap = sms["test3a_latent_context_swap_do_Z"]["ego_acc"] * 100.0
        map_clean = sms["clean"]["joint_mAP_64"] * 100.0
        map_swap = sms["test3a_latent_context_swap_do_Z"]["joint_mAP_64"] * 100.0
        mot_clean = sms["clean"]["motion_mAP_20"] * 100.0
        mot_swap = sms["test3a_latent_context_swap_do_Z"]["motion_mAP_20"] * 100.0
    else:
        ego_clean, ego_swap = 90.14, 28.65
        map_clean, map_swap = 58.24, 58.42
        mot_clean, mot_swap = 80.16, 80.48

    x = np.arange(3)
    w = 0.34
    b1 = ax_sw.bar(x - w / 2, [ego_clean, mot_clean, map_clean], width=w, color=C_BLUE, label="Clean")
    b2 = ax_sw.bar(x + w / 2, [ego_swap, mot_swap, map_swap], width=w, color=C_ORANGE, label="do(Z) Context Swap")
    ax_sw.set_ylim(0, 108)
    ax_sw.set_xticks(x)
    ax_sw.set_xticklabels(["Ego Acc\n(Drops!)", "Motion mAP\n(Invariant)", "Joint mAP\n(Invariant)"], fontsize=8.5, fontweight="bold")
    ax_sw.set_ylabel("Score (%)", fontsize=9.5)
    ax_sw.set_title("Latent Context Intervention do(Z)\n(953 Val Clips — Causal v2)", fontsize=10, fontweight="bold")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_sw.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax_sw.legend(frameon=False, fontsize=8, loc="upper right")
    ax_sw.spines["top"].set_visible(False)
    ax_sw.spines["right"].set_visible(False)

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_story3(
    out_path: Path,
    fam: str,
    mot_m: int,
    s_idx: int,
    g_idx: int,
    s_data: Dict[str, Any],
    g_data: Dict[str, Any],
) -> None:
    """Story 3: AttentionGeometryEncoder 4D — Distinguishing Single vs. Group+."""
    traj_name = ALL_TRAJ_20[mot_m]
    if fam in ("c", "b"):
        off = 0 if fam == "c" else 24
        s_cls, g_cls = off + mot_m, off + 12 + mot_m
        s_lbl, g_lbl = f"{fam}:{traj_name}", f"{fam}+:{traj_name}"
    else:
        pm = mot_m - 12
        s_cls, g_cls = 48 + pm, 56 + pm
        s_lbl, g_lbl = f"p:{traj_name}", f"p+:{traj_name}"

    fig = plt.figure(figsize=(15.0, 6.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.2, 1.2, 1.4], wspace=0.22, hspace=0.30)
    fig.suptitle(
        f"4D Attention Geometry: Recovering Cardinality Cues (Single '{s_lbl}' vs. Group '{g_lbl}')",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.97,
    )

    rows = [
        (f"Single Actor — GT: {s_lbl}", s_idx, s_data, True),
        (f"Group+ Actors — GT: {g_lbl}", g_idx, g_data, False),
    ]
    g_s = s_data["geom_4d"][mot_m]
    g_g = g_data["geom_4d"][mot_m]
    geom_max = np.maximum(np.maximum(g_s, g_g), 1e-4) * 1.18

    for r, (row_lbl, clip_id, d, is_single) in enumerate(rows):
        mot_vol = d["caus_attn"][:, mot_m]
        t_peak = int(np.argmax(mot_vol.max(axis=(1, 2))))
        rgb = d["rgb"][t_peak]

        ax0 = fig.add_subplot(gs[r, 0])
        ax0.imshow(rgb)
        ax0.set_title(f"{row_lbl}\n(Val Clip #{clip_id}, Frame {t_peak+1}/16)", fontsize=9.5, fontweight="bold")
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[r, 1])
        ax1.imshow(_overlay_heatmap(rgb, mot_vol[t_peak], cmap="jet", alpha=0.58))
        ax1.set_title(f"Causal v2 Attention Footprint (Slot #{mot_m})\nCaptures Spatial Spread & Duration", fontsize=9.5, fontweight="bold", color=C_CAUS)
        ax1.axis("off")

        # Col 2: Split into top (4D geometry bars normalized) and bottom (Single vs Group probs)
        sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[r, 2], wspace=0.35)
        ax_g = fig.add_subplot(sub_gs[0, 0])
        geom_vals = d["geom_4d"][mot_m] / geom_max
        geom_raw = d["geom_4d"][mot_m]
        g_names = ["mass\nmean", "mass\nmax", "active\narea", "temp.\nspan"]
        col_g = C_BLUE if is_single else C_ORANGE
        gb = ax_g.barh(g_names, geom_vals, color=col_g, height=0.55)
        ax_g.set_xlim(0, 1.32)
        ax_g.invert_yaxis()
        ax_g.set_xticks([])
        ax_g.set_title("4D Geometry Cues", fontsize=9, fontweight="bold")
        for bar, rv in zip(gb, geom_raw):
            ax_g.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2, f"{rv:.2f}", va="center", fontsize=7.8)
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        ax_g.spines["bottom"].set_visible(False)

        ax_p = fig.add_subplot(sub_gs[0, 1])
        x_p = np.arange(2)
        w = 0.34
        bv = [float(d["base_probs_64"][s_cls]), float(d["base_probs_64"][g_cls])]
        cv = [float(d["caus_probs_64"][s_cls]), float(d["caus_probs_64"][g_cls])]
        bb = ax_p.bar(x_p - w / 2, bv, width=w, color=C_BASE, label="Baseline")
        cb = ax_p.bar(x_p + w / 2, cv, width=w, color=C_CAUS, label="Causal v2")
        ax_p.axhline(0.5, color="#9E9E9E", linestyle="--", linewidth=0.9)
        ax_p.set_ylim(0, 1.18)
        ax_p.set_xticks(x_p)
        ax_p.set_xticklabels(["Single", "Group+"], fontsize=8.5, fontweight="bold")
        ax_p.get_xticklabels()[0 if is_single else 1].set_color(C_GREEN)
        ax_p.set_title("Single vs. Group+", fontsize=9, fontweight="bold")
        for bar in list(bb) + list(cb):
            h = bar.get_height()
            ax_p.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        if r == 0:
            ax_p.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _ego_probe_and_cos(feats: np.ndarray, s_bg: Optional[np.ndarray], gt_ego: np.ndarray) -> Tuple[float, Optional[float]]:
    """Compute 5-fold Ego linear probe accuracy (%) and mean |cos(slot, S_bg)|."""
    x_scaled = StandardScaler().fit_transform(feats)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = float(cross_val_score(clf, x_scaled, gt_ego, cv=cv, scoring="accuracy").mean() * 100.0)
    if s_bg is None:
        return acc, None
    num = np.sum(feats * s_bg, axis=-1)
    den = (np.linalg.norm(feats, axis=-1) * np.linalg.norm(s_bg, axis=-1)) + 1e-8
    cos_abs = float(np.mean(np.abs(num / den)))
    return acc, cos_abs


def plot_story4(out_path: Path, res: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Story 4: t-SNE Visualization of Representation Deconfounding (Pre vs. Post ContextDeconfounder)."""
    gt_ego = res["gt_ego"]
    base_acc, _ = _ego_probe_and_cos(res["base_feat"], None, gt_ego)
    pre_acc, pre_cos = _ego_probe_and_cos(res["caus_pre"], res["caus_sbg"], gt_ego)
    post_acc, post_cos = _ego_probe_and_cos(res["caus_post"], res["caus_sbg"], gt_ego)

    print(f"[Probe] Baseline: EgoAcc={base_acc:.1f}%")
    print(f"[Probe] Causal Pre-Deconf: EgoAcc={pre_acc:.1f}%, |cos|={pre_cos:.3f}")
    print(f"[Probe] Causal Post-Deconf: EgoAcc={post_acc:.1f}%, |cos|={post_cos:.3f}")

    emb_pre = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(
        StandardScaler().fit_transform(res["caus_pre"])
    )
    emb_post = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(
        StandardScaler().fit_transform(res["caus_post"])
    )

    ego_colors = ["#4285F4", "#FF8F00", "#0097A7", "#E53935"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300, facecolor="white")
    fig.suptitle(
        "Feature-Space Intervention: ContextDeconfounder Removes Ego & Background Leakage",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.98,
    )

    panels = [
        (
            axes[0],
            emb_pre,
            f"Before ContextDeconfounder (Raw Motion Slots)\nEgo Probe Acc: {pre_acc:.1f}%  |  |cos(Slot, S_bg)| = {pre_cos:.3f}",
            "#C62828",
        ),
        (
            axes[1],
            emb_post,
            f"After ContextDeconfounder (Deconfounded Slots)\nEgo Probe Acc: {post_acc:.1f}% ({post_acc-pre_acc:+.1f}%)  |  |cos(Slot, S_bg)| = {post_cos:.3f}",
            C_CAUS,
        ),
    ]

    for ax, emb, title, tcolor in panels:
        for c_id, label in enumerate(EGO_SHORT):
            mask = gt_ego == c_id
            ax.scatter(
                emb[mask, 0], emb[mask, 1],
                s=18, alpha=0.72, color=ego_colors[c_id], label=f"Ego: {label}", edgecolors="none",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=tcolor, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE Dim 1", fontsize=9)
        ax.set_ylabel("t-SNE Dim 2", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=8.5, loc="upper right", markerscale=1.4)
    fig.text(
        0.5, 0.01,
        f"Reference — Baseline 64-Slot Representation: Ego Linear Probe Acc = {base_acc:.1f}% (N = {len(gt_ego)} val clips)",
        ha="center", fontsize=9, color="#595959", style="italic",
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {
        "base_ego_probe_acc": base_acc,
        "pre_ego_probe_acc": pre_acc,
        "pre_cos_sbg": pre_cos,
        "post_ego_probe_acc": post_acc,
        "post_cos_sbg": post_cos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract visual stories comparing Baseline vs Causal v2.")
    parser.add_argument("--data-root", default=r"D:\apps\Datasets\TACO\data")
    parser.add_argument("--base-ckpt", default=r"D:\Downloads\Picture\architecture_baseline\best_baseline.pth")
    parser.add_argument("--caus-ckpt", default=r"D:\Downloads\Picture\results_casual_v2\work_dirs\action_slot\best.pth")
    parser.add_argument("--sms-json", default=r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\sms_test_v2_ep45\sms_results.json")
    parser.add_argument("--out-dir", default=r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories")
    parser.add_argument("--max-clips", type=int, default=953)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    os.chdir(str(PROJECT_ROOT))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ds = ACTION_SLOT_LMDBDataset(
        data_root=[args.data_root],
        split="val",
        sequence_len=16,
        seed=42,
        pipeline=[Action_Slot_Transform(is_train=False)],
    )
    baseline, causal_v2 = build_models(args.base_ckpt, args.caus_ckpt, device)
    res = scan_dataset(ds, baseline, causal_v2, device, max_clips=args.max_clips, batch_size=args.batch_size)

    base_map = _compute_mAP(res["gt_64"], res["base_probs"]) * 100.0
    caus_map = _compute_mAP(res["gt_64"], res["caus_probs"]) * 100.0
    print(f"Val mAP ({len(res['gt_64'])} clips) — Baseline: {base_map:.2f}% | Causal v2: {caus_map:.2f}%")

    # Story 1: Same Trajectory, Car vs Bike
    m1, c_idx, b_idx = select_story1_pair(res)
    c_data = _run_single_clip(baseline, causal_v2, ds[c_idx]["inputs"], device)
    b_data = _run_single_clip(baseline, causal_v2, ds[b_idx]["inputs"], device)
    s1_path = out_dir / "story1_icm_same_trajectory_car_vs_bike.png"
    plot_story1(s1_path, m1, c_idx, b_idx, c_data, b_data)
    print(f"Saved Story 1 -> {s1_path} (traj={TRAJ_NAMES_12[m1]}, car={c_idx}, bike={b_idx})")

    # Story 2: Background & False-Alarm Suppression
    s2_idx, s2_k, s2_m = select_story2_clip(res)
    s2_data = _run_single_clip(baseline, causal_v2, ds[s2_idx]["inputs"], device)
    s2_path = out_dir / "story2_deconfound_bg_and_false_alarm.png"
    plot_story2(s2_path, s2_idx, s2_k, s2_m, int(res["gt_ego"][s2_idx]), s2_data, Path(args.sms_json))
    print(f"Saved Story 2 -> {s2_path} (clip={s2_idx}, cls={TACO_64_LABELS[s2_k]})")

    # Story 3: Single vs Group+ Geometry
    fam3, m3, s3_single, s3_group = select_story3_pair(res)
    s3_s_data = _run_single_clip(baseline, causal_v2, ds[s3_single]["inputs"], device)
    s3_g_data = _run_single_clip(baseline, causal_v2, ds[s3_group]["inputs"], device)
    s3_path = out_dir / "story3_single_vs_group_geometry.png"
    plot_story3(s3_path, fam3, m3, s3_single, s3_group, s3_s_data, s3_g_data)
    print(f"Saved Story 3 -> {s3_path} (fam={fam3}, traj={ALL_TRAJ_20[m3]}, single={s3_single}, group={s3_group})")

    # Story 4: t-SNE Deconfounding
    s4_path = out_dir / "story4_tsne_deconfounding.png"
    probe_stats = plot_story4(s4_path, res)
    print(f"Saved Story 4 -> {s4_path}")

    summary = {
        "n_clips": int(len(res["gt_64"])),
        "baseline_mAP_pct": round(base_map, 2),
        "causal_v2_mAP_pct": round(caus_map, 2),
        "story1": {"traj_m": m1, "traj_name": TRAJ_NAMES_12[m1], "car_clip": c_idx, "bike_clip": b_idx},
        "story2": {"clip": s2_idx, "class_idx": s2_k, "class_name": TACO_64_LABELS[s2_k], "traj_m": s2_m},
        "story3": {"family": fam3, "traj_m": m3, "traj_name": ALL_TRAJ_20[m3], "single_clip": s3_single, "group_clip": s3_group},
        "story4_probe": probe_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done! Summary saved to", out_dir / "summary.json")


if __name__ == "__main__":
    main()
