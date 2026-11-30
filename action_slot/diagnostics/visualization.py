"""Matplotlib diagnostic charts and HTML dashboard generator for ActionSlot."""
from __future__ import annotations

import html
import os
from typing import Any, Dict, List

import cv2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from action_slot.diagnostics.taxonomy import ROAD_USER_GROUPS, TACO_64_LABELS, TACO_EGO_4_LABELS

# =============================================================================
# 5. VISUALIZATION SUITE (6 PNG CHARTS + HTML DASHBOARD)
# =============================================================================

def _plot_component_progression(comp_rows: List[Dict[str, object]], save_path: str) -> None:
    """Chart 1: Spatiotemporal component progression (FG/BG contrast, Motion energy, Decorrelation, Health)."""
    sp_rows = [r for r in comp_rows if np.isfinite(float(r.get("fg_bg_energy_ratio", np.nan)))]
    if not sp_rows:
        return

    names = [str(r["component"]).split(" (")[0] for r in sp_rows]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # (a) Spatial FG/BG Energy Ratio & FG Mass %
    ax = axes[0, 0]
    fg_bg = [float(r["fg_bg_energy_ratio"]) for r in sp_rows]
    fg_mass = [float(r["fg_mass_pct"]) for r in sp_rows]
    ax.plot(x, fg_bg, "o-", color="#1f77b4", lw=2.2, label="FG/BG Energy Ratio")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_ylabel("FG/BG Energy Ratio", color="#1f77b4", fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(x, fg_mass, "s--", color="#ff7f0e", lw=2.0, label="FG Mass %")
    ax2.set_ylabel("FG Mass (%)", color="#ff7f0e", fontweight="bold")
    ax.set_title("Spatial Focus: Road-Corridor FG vs Static BG", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.grid(alpha=0.25)

    # (b) Temporal Motion Energy & Temporal FG/BG Motion Isolation
    ax = axes[0, 1]
    t_en = [float(r.get("temporal_energy_ratio", np.nan)) for r in sp_rows]
    t_fg = [float(r.get("temporal_fg_bg_ratio", np.nan)) for r in sp_rows]
    ax.plot(x, t_en, "o-", color="#2ca02c", lw=2.2, label="Temporal Energy Ratio")
    ax.set_ylabel("Temporal Energy Ratio", color="#2ca02c", fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(x, t_fg, "d--", color="#d62728", lw=2.0, label="Temporal FG/BG Motion Ratio")
    ax2.axhline(1.0, color="#d62728", ls=":", lw=1.0, alpha=0.6)
    ax2.set_ylabel("Temporal FG/BG Motion Ratio", color="#d62728", fontweight="bold")
    ax.set_title("Temporal Dynamics & Motion Isolation (Road vs BG)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.grid(alpha=0.25)

    # (c) Spatial vs Temporal Decorrelation
    ax = axes[1, 0]
    s_dec = [float(r.get("spatial_decorr", np.nan)) for r in sp_rows]
    t_dec = [float(r.get("temporal_decorr", np.nan)) for r in sp_rows]
    ax.plot(x, s_dec, "o-", color="#9467bd", lw=2.2, label="Spatial Decorrelation (1 - cos)")
    ax.plot(x, t_dec, "s-", color="#17becf", lw=2.2, label="Temporal Decorrelation (t -> t+1)")
    ax.set_title("Spatial vs Temporal Feature Diversity", fontweight="bold")
    ax.set_ylabel("Cosine Distance (1 - cos)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (d) Activation L2 Norm & Dead/Negative Fraction across ALL components
    ax = axes[1, 1]
    all_names = [str(r["component"]).split(" (")[0] for r in comp_rows]
    x_all = np.arange(len(all_names))
    l2_vals = [float(r.get("l2_mean", np.nan)) for r in comp_rows]
    zero_vals = [float(r.get("zero_frac", np.nan)) * 100.0 for r in comp_rows]
    ax.bar(x_all, l2_vals, color="#4c78a8", alpha=0.75, label="L2 Norm Mean")
    ax.set_ylabel("L2 Norm Mean", color="#4c78a8", fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(x_all, zero_vals, "o-", color="#e45756", lw=1.8, label="Zero Frac (%)")
    ax2.set_ylabel("Zero Frac (%)", color="#e45756", fontweight="bold")
    ax.set_title("Activation Energy & Sparsity (All Components)", fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(all_names, rotation=38, ha="right", fontsize=7.5)
    ax.grid(alpha=0.25)

    plt.suptitle("Action-Slot Component-by-Component Spatiotemporal Progression", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_group_and_topology_map(
    overall: Dict[str, float],
    grad_ablation: Dict[str, float],
    save_path: str,
) -> None:
    """Chart 2: TACO 6-Group mAP, Topology/Maneuver breakdown, Concurrency, and Counterfactual Ablations."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # (a) 6 Road-User Group mAPs (Paper Table 2)
    ax = axes[0, 0]
    grp_labels = ["C\n(Car)", "C+\n(Car Grp)", "K/B\n(Bike)", "K+/B+\n(Bike Grp)", "P\n(Ped)", "P+\n(Ped Grp)", "mAP\n(All 64)"]
    grp_vals = [
        overall["mAP_c"], overall["mAP_c_plus"],
        overall["mAP_b"], overall["mAP_b_plus"],
        overall["mAP_p"], overall["mAP_p_plus"],
        overall["mAP"],
    ]
    colors = ["#4c78a8", "#1f4e79", "#f58518", "#c25900", "#54a24b", "#2d6a2e", "#e45756"]
    bars = ax.bar(grp_labels, grp_vals, color=colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, grp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(0.2, max(grp_vals) * 1.18))
    ax.set_title("TACO Road-User Group mAP (Single vs Group)", fontweight="bold")
    ax.set_ylabel("mAP")
    ax.grid(axis="y", alpha=0.25)

    # (b) Topology & Maneuver Breakdown
    ax = axes[0, 1]
    topo_labels = ["Single\n(C,K,P)", "Group\n(C+,K+,P+)", "Near\n(Z1/C1/C4)", "Lateral\n(Z2/Z4)", "Far\n(Z3/C2/C3)", "Straight", "Right\nTurn", "Left\nTurn", "Crosswalk"]
    topo_vals = [
        overall["mAP_single"], overall["mAP_group"],
        overall["mAP_near_ego"], overall["mAP_lateral"], overall["mAP_far_opposite"],
        overall["mAP_straight"], overall["mAP_right_turn"], overall["mAP_left_turn"], overall["mAP_crosswalk"],
    ]
    t_cols = ["#72b7b2", "#2a7f7a", "#4c78a8", "#88aacc", "#c44e52", "#54a24b", "#eeca3b", "#f58518", "#b279a2"]
    bars = ax.bar(topo_labels, topo_vals, color=t_cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, topo_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylim(0, max(0.2, max(topo_vals) * 1.18))
    ax.set_title("Topology Distance & Maneuver Type mAP", fontweight="bold")
    ax.set_ylabel("mAP (Active Classes)")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (c) Concurrency Breakdown (Clip-level F1 vs # simultaneous GT activities)
    ax = axes[1, 0]
    k_labels = ["k = 1\nActivity", "k = 2\nActivities", "k = 3\nActivities", "k >= 4\nActivities"]
    k_vals = [
        overall.get("concurrency_f1_k1", np.nan),
        overall.get("concurrency_f1_k2", np.nan),
        overall.get("concurrency_f1_k3", np.nan),
        overall.get("concurrency_f1_k4plus", np.nan),
    ]
    k_plot = [v if np.isfinite(v) else 0.0 for v in k_vals]
    bars = ax.bar(k_labels, k_plot, color=["#54a24b", "#72b7b2", "#f58518", "#e45756"], edgecolor="black", linewidth=0.6)
    for b, raw_v in zip(bars, k_vals):
        txt = f"{raw_v:.3f}" if np.isfinite(raw_v) else "N/A"
        ax.text(b.get_x() + b.get_width() / 2, (raw_v if np.isfinite(raw_v) else 0.0) + 0.015, txt, ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(0.25, max(k_plot) * 1.2))
    ax.set_title("Multi-Label Concurrency Robustness (Clip F1 vs # Active Actions)", fontweight="bold")
    ax.set_ylabel("Mean Clip F1")
    ax.grid(axis="y", alpha=0.25)

    # (d) Zero-Retrain Counterfactual Ablations
    ax = axes[1, 1]
    ab_labels = ["Normal\nAction-Slot"]
    ab_vals = [grad_ablation.get("ablation_normal_mAP", overall["mAP"])]
    ab_cols = ["#1f77b4"]
    if np.isfinite(grad_ablation.get("ablation_uniform_attn_mAP", np.nan)):
        ab_labels.append("Uniform Attn\n(No Slot Loc.)")
        ab_vals.append(grad_ablation["ablation_uniform_attn_mAP"])
        ab_cols.append("#ff7f0e")
    if np.isfinite(grad_ablation.get("ablation_time_reversed_mAP", np.nan)):
        ab_labels.append("Time-Reversed\n(Motion Flip)")
        ab_vals.append(grad_ablation["ablation_time_reversed_mAP"])
        ab_cols.append("#d62728")
    bars = ax.bar(ab_labels, ab_vals, color=ab_cols, edgecolor="black", linewidth=0.6, width=0.52)
    for b, v in zip(bars, ab_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(0.2, max(ab_vals) * 1.22))
    ax.set_title("Zero-Retrain Counterfactual Ablations (mAP)", fontweight="bold")
    ax.set_ylabel("mAP (64 Classes)")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("TACO Multi-Label Atomic Activity Breakdown & Ablations", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_per_class_ap_heatmap(aps_64: np.ndarray, per_class_rows: List[Dict[str, Any]], save_path: str) -> None:
    """Chart 3: Structured 64-class TACO AP Heatmap mirroring Paper Table 10."""
    support_64 = np.array([int(r["support"]) for r in per_class_rows])

    veh_trajs = ["Z1-Z2", "Z1-Z3", "Z1-Z4", "Z2-Z1", "Z2-Z3", "Z2-Z4", "Z3-Z1", "Z3-Z2", "Z3-Z4", "Z4-Z1", "Z4-Z2", "Z4-Z3"]
    ped_trajs = ["C1-C2", "C1-C4", "C2-C1", "C2-C3", "C3-C2", "C3-C4", "C4-C1", "C4-C3"]

    veh_mat = np.zeros((4, 12), dtype=np.float64)
    veh_sup = np.zeros((4, 12), dtype=np.int64)
    for r_idx, gkey in enumerate(["c", "c+", "b", "b+"]):
        idxs = ROAD_USER_GROUPS[gkey]
        veh_mat[r_idx] = aps_64[idxs]
        veh_sup[r_idx] = support_64[idxs]

    ped_mat = np.zeros((2, 8), dtype=np.float64)
    ped_sup = np.zeros((2, 8), dtype=np.int64)
    for r_idx, gkey in enumerate(["p", "p+"]):
        idxs = ROAD_USER_GROUPS[gkey]
        ped_mat[r_idx] = aps_64[idxs]
        ped_sup[r_idx] = support_64[idxs]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.5), gridspec_kw={"height_ratios": [4, 2.2]})

    im1 = ax1.imshow(veh_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(12))
    ax1.set_xticklabels(veh_trajs, fontsize=9.5, fontweight="bold")
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(["Car (C)", "Car Group (C+)", "Two-Wheeler (K/B)", "Two-Wheeler Grp (K+/B+)"], fontsize=9.5, fontweight="bold")
    ax1.set_title("Vehicle & Two-Wheeler Atomic Activities (48 Classes: AP / [support])", fontweight="bold")
    for r in range(4):
        for c in range(12):
            v = veh_mat[r, c]
            s = veh_sup[r, c]
            txt = f"{v:.2f}\n(n={s})" if s > 0 else "-\n(n=0)"
            ax1.text(c, r, txt, ha="center", va="center", fontsize=8, color="white" if v > 0.55 else "black")
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.02, label="AP")

    im2 = ax2.imshow(ped_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(8))
    ax2.set_xticklabels(ped_trajs, fontsize=9.5, fontweight="bold")
    ax2.set_yticks(range(2))
    ax2.set_yticklabels(["Pedestrian (P)", "Pedestrian Grp (P+)"], fontsize=9.5, fontweight="bold")
    ax2.set_title("Pedestrian Crosswalk Atomic Activities (16 Classes: AP / [support])", fontweight="bold")
    for r in range(2):
        for c in range(8):
            v = ped_mat[r, c]
            s = ped_sup[r, c]
            txt = f"{v:.2f}\n(n={s})" if s > 0 else "-\n(n=0)"
            ax2.text(c, r, txt, ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 else "black")
    fig.colorbar(im2, ax=ax2, fraction=0.02, pad=0.02, label="AP")

    plt.suptitle("Per-Class TACO Atomic Activity AP Grid (Paper Table 10 Format)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_slot_attention_diagnostics(
    slot_summary: Dict[str, float],
    per_slot_rows: List[Dict[str, Any]],
    ego_conf_mat: np.ndarray,
    grad_ablation: Dict[str, float],
    save_path: str,
) -> None:
    """Chart 4: Slot Attention Pos vs Neg contrast, FG Token Claim, Fisher vs AP scatter, Ego & Gradients."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # (a) Per-Slot Positive vs Negative Mean Attention
    ax = axes[0, 0]
    s_ids = [int(r["slot_id"]) for r in per_slot_rows]
    pos_m = [float(r["pos_attn_mean"]) if np.isfinite(float(r.get("pos_attn_mean", np.nan))) else 0.0 for r in per_slot_rows]
    neg_m = [float(r["neg_attn_mean"]) if np.isfinite(float(r.get("neg_attn_mean", np.nan))) else 0.0 for r in per_slot_rows]
    w = 0.42
    x = np.arange(len(s_ids))
    ax.bar(x - w / 2, pos_m, width=w, color="#2ca02c", label="Positive Clips (Active)")
    ax.bar(x + w / 2, neg_m, width=w, color="#d62728", alpha=0.85, label="Negative Clips (L_neg target=0)")
    ax.set_title("Per-Slot Mean Attention: Active vs Absent Clips", fontweight="bold")
    ax.set_xlabel("Slot ID")
    ax.set_ylabel("Mean Attention Weight (attn_ori)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # (b) Slot Representation Separability (Fisher) vs Presence AP
    ax = axes[0, 1]
    fish_vals = [float(r["slot_pos_neg_fisher"]) for r in per_slot_rows if np.isfinite(float(r.get("slot_pos_neg_fisher", np.nan))) and np.isfinite(float(r.get("presence_ap", np.nan)))]
    ap_vals = [float(r["presence_ap"]) for r in per_slot_rows if np.isfinite(float(r.get("slot_pos_neg_fisher", np.nan))) and np.isfinite(float(r.get("presence_ap", np.nan)))]
    grp_cols_map = {"car": "#1f77b4", "bike": "#ff7f0e", "ped": "#2ca02c"}
    pt_cols = [grp_cols_map.get(str(r["road_user_group"]), "#555") for r in per_slot_rows if np.isfinite(float(r.get("slot_pos_neg_fisher", np.nan))) and np.isfinite(float(r.get("presence_ap", np.nan)))]
    if fish_vals:
        ax.scatter(fish_vals, ap_vals, c=pt_cols, s=55, alpha=0.85, edgecolors="black", linewidth=0.5)
        for r in per_slot_rows:
            fv = float(r.get("slot_pos_neg_fisher", np.nan))
            av = float(r.get("presence_ap", np.nan))
            if np.isfinite(fv) and np.isfinite(av):
                ax.annotate(str(r["slot_id"]), (fv, av), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_title("Slot Vector Fisher Ratio (Pos vs Neg) vs Presence AP", fontweight="bold")
    ax.set_xlabel("Slot Vector Fisher Ratio (Higher = Cleaner Pos/Neg Separation)")
    ax.set_ylabel("Slot Presence AP")
    ax.grid(alpha=0.25)

    # (c) Multi-Task Gradient Cosine Similarities & FG Token Claim
    ax = axes[1, 0]
    g_keys = [
        ("Actor vs Attn\n(conv3d)", "grad_cos_actor_vs_attn_conv3d"),
        ("L_neg vs L_bg\n(conv3d)", "grad_cos_neg_vs_bg_conv3d"),
        ("Actor vs Attn\n(Backbone)", "grad_cos_actor_vs_attn_backbone"),
        ("Actor vs Ego\n(Backbone)", "grad_cos_actor_vs_ego_backbone"),
    ]
    g_lbls = [k[0] for k in g_keys]
    g_vals = [grad_ablation.get(k[1], np.nan) for k in g_keys]
    g_plot = [v if np.isfinite(v) else 0.0 for v in g_vals]
    g_cols = ["#2ca02c" if v >= 0 else "#d62728" for v in g_plot]
    bars = ax.bar(g_lbls, g_plot, color=g_cols, edgecolor="black", linewidth=0.6, width=0.55)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(-0.1, color="#d62728", ls="--", lw=0.9, alpha=0.6, label="Conflict Threshold (-0.1)")
    for b, raw_v in zip(bars, g_vals):
        txt = f"{raw_v:+.3f}" if np.isfinite(raw_v) else "N/A"
        y_off = 0.03 if (np.isfinite(raw_v) and raw_v >= 0) else -0.07
        ax.text(b.get_x() + b.get_width() / 2, (raw_v if np.isfinite(raw_v) else 0.0) + y_off, txt, ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("Multi-Task Gradient Cosine Similarity (Harmony vs Conflict)", fontweight="bold")
    ax.set_ylabel("Cosine Similarity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (d) Ego-Vehicle Confusion Matrix (4x4 row-normalized %)
    ax = axes[1, 1]
    if ego_conf_mat.sum() > 0:
        row_s = np.maximum(ego_conf_mat.sum(axis=1, keepdims=True), 1.0)
        pct = ego_conf_mat / row_s * 100.0
        im = ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=100.0)
        short_ego = ["Z1-Z1\n(Wait)", "Z1-Z2\n(Right)", "Z1-Z3\n(Str.)", "Z1-Z4\n(Left)"][:ego_conf_mat.shape[0]]
        ax.set_xticks(range(len(short_ego)))
        ax.set_yticks(range(len(short_ego)))
        ax.set_xticklabels(short_ego, fontsize=9)
        ax.set_yticklabels(short_ego, fontsize=9)
        ax.set_xlabel("Predicted Ego Action")
        ax.set_ylabel("GT Ego Action")
        for r in range(len(short_ego)):
            for c in range(len(short_ego)):
                v = pct[r, c]
                ax.text(c, r, f"{v:.1f}%\n({int(ego_conf_mat[r, c])})", ha="center", va="center",
                        fontsize=8, color="white" if v > 55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of GT")
        ax.set_title(f"Ego-Vehicle Confusion Matrix (Acc={grad_ablation.get('ego_acc_pct', 0):.1f}%)", fontweight="bold")
    else:
        ax.axis("off")

    plt.suptitle("Slot Attention Competition, Separability, Gradient Harmony & Ego Branch", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_visual_spatiotemporal_inspection(vis_sample: Dict[str, Any], save_path: str) -> None:
    """Chart 5: 4-Keyframe Spatiotemporal Visual Inspection (RGB, BG Mask vs BG Slot, Backbone PCA, Pos & Neg Slots)."""
    frames = vis_sample["frames_rgb"]     # (T, H, W, 3) uint8
    bg_seg = vis_sample["bg_seg"]         # (4, Hm, Wm) float
    attn_3d = vis_sample["attn_ori_3d"]   # (S_all, T, h, w) float
    bb4_pca = vis_sample["bb4_pca"]       # (T, h, w, 3) float
    pos_slots = vis_sample["pos_slots"]   # list of (slot_id, slot_name, score)
    neg_slot = vis_sample["top_neg_slot"] # (slot_id, slot_name, max_attn)
    has_bg = vis_sample["has_bg_slot"]

    T, H, W, _ = frames.shape
    t_idxs = [0, T // 4, T // 2, (3 * T) // 4]
    n_rows = 4 + min(2, len(pos_slots)) + (1 if neg_slot is not None else 0)

    fig, axes = plt.subplots(n_rows, 4, figsize=(18, 2.7 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for col, ti in enumerate(t_idxs):
        rgb = frames[ti]
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"RGB Frame t={ti}", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        # Row 1: GT Background Mask (overlay)
        m_idx = min(col, bg_seg.shape[0] - 1)
        gt_bg_up = cv2.resize(bg_seg[m_idx].astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        axes[1, col].imshow(rgb, alpha=0.55)
        axes[1, col].imshow(gt_bg_up, cmap="Purples", alpha=0.55, vmin=0.0, vmax=1.0)
        axes[1, col].set_title(f"GT BG Mask M_bg (t={ti})" if col == 0 else f"t={ti}", fontsize=9.5)
        axes[1, col].axis("off")

        # Row 2: Predicted BG Slot Attention (or Backbone L2 if no BG slot)
        if has_bg:
            bg_a = cv2.resize(attn_3d[-1, ti].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            axes[2, col].imshow(rgb, alpha=0.55)
            axes[2, col].imshow(bg_a, cmap="magma", alpha=0.60, vmin=0.0, vmax=1.0)
            axes[2, col].set_title(f"Pred BG Slot Attn (t={ti})" if col == 0 else f"mean={bg_a.mean():.2f}", fontsize=9.5)
        else:
            axes[2, col].imshow(rgb)
        axes[2, col].axis("off")

        # Row 3: Backbone block4 PCA-RGB
        pca_up = cv2.resize(bb4_pca[ti].astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        axes[3, col].imshow(pca_up)
        axes[3, col].set_title("Backbone block4 PCA-RGB" if col == 0 else f"t={ti}", fontsize=9.5)
        axes[3, col].axis("off")

        # Row 4..: Top-2 Positive Action Slots
        row_cursor = 4
        for p_idx in range(min(2, len(pos_slots))):
            s_id, s_name, s_prob = pos_slots[p_idx]
            sa_map = cv2.resize(attn_3d[s_id, ti].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            axes[row_cursor, col].imshow(rgb, alpha=0.55)
            axes[row_cursor, col].imshow(sa_map, cmap="jet", alpha=0.60, vmin=0.0, vmax=max(0.4, float(attn_3d[s_id].max())))
            if col == 0:
                axes[row_cursor, col].set_title(f"POS Slot {s_id}: {s_name} (p={s_prob:.2f})", fontsize=9, fontweight="bold", color="#0b6623")
            else:
                axes[row_cursor, col].set_title(f"max={sa_map.max():.2f}", fontsize=9)
            axes[row_cursor, col].axis("off")
            row_cursor += 1

        # Last row: Top-1 Negative Slot (worst false-alarm attention)
        if neg_slot is not None:
            ns_id, ns_name, _ = neg_slot
            na_map = cv2.resize(attn_3d[ns_id, ti].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            axes[row_cursor, col].imshow(rgb, alpha=0.55)
            axes[row_cursor, col].imshow(na_map, cmap="hot", alpha=0.60, vmin=0.0, vmax=max(0.25, float(attn_3d[ns_id].max())))
            if col == 0:
                axes[row_cursor, col].set_title(f"NEG Slot {ns_id} (worst FA): {ns_name}", fontsize=9, fontweight="bold", color="#a30000")
            else:
                axes[row_cursor, col].set_title(f"max={na_map.max():.2f}", fontsize=9)
            axes[row_cursor, col].axis("off")

    gt_txt = ", ".join(vis_sample["gt_active_names"][:6])
    plt.suptitle(
        f"Spatiotemporal Dissection | {vis_sample['scenario_key']} | Ego={vis_sample['ego_gt_name']} | GT=[{gt_txt}]",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close()


def _plot_slot_similarity_and_single_group(
    q_sim: np.ndarray,
    per_slot_rows: List[Dict[str, Any]],
    is_reduced_head: bool,
    save_path: str,
) -> None:
    """Chart 6: Query Cosine Similarity Matrix + Single-vs-Group Disambiguation across 32 Paired Slots."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))

    # (a) Query Cosine Similarity Matrix (detects slot query collapse / trajectory correlation)
    ax = axes[0]
    im = ax.imshow(q_sim, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_title("Learned Action Query Cosine Similarity Matrix (q_i . q_j)", fontweight="bold")
    ax.set_xlabel("Action Slot Index")
    ax.set_ylabel("Action Slot Index")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cosine Similarity")

    # (b) Single vs Group AP & Cardinality Disambiguation (for ReduceAllocatedHead)
    ax = axes[1]
    if is_reduced_head and len(per_slot_rows) == 32:
        s_names = [str(r["slot_name"]) for r in per_slot_rows]
        pres_ap = [float(r["presence_ap"]) if np.isfinite(float(r.get("presence_ap", np.nan))) else 0.0 for r in per_slot_rows]
        sg_acc = [float(r["single_vs_group_acc_pct"]) / 100.0 if np.isfinite(float(r.get("single_vs_group_acc_pct", np.nan))) else 0.0 for r in per_slot_rows]
        y = np.arange(len(s_names))
        ax.barh(y - 0.18, pres_ap, height=0.36, color="#1f77b4", label="Presence AP (Single OR Group)")
        ax.barh(y + 0.18, sg_acc, height=0.36, color="#2ca02c", alpha=0.85, label="Single-vs-Group Acc (when Present)")
        ax.set_yticks(y)
        ax.set_yticklabels(s_names, fontsize=7.2)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Score [0, 1]")
        ax.set_title("32 Paired Slots: Trajectory Presence AP vs Single/Group Acc", fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
    else:
        s_ids = [int(r["slot_id"]) for r in per_slot_rows]
        q_norms = [float(r["q_norm"]) for r in per_slot_rows]
        ax.bar(s_ids, q_norms, color="#4c78a8")
        ax.set_title("Action Slot Query L2 Norm ||q_s||_2", fontweight="bold")
        ax.set_xlabel("Slot ID")
        ax.set_ylabel("||q_s||_2")
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _generate_action_slot_dashboard(
    out_dir: str,
    overall: Dict[str, float],
    comp_rows: List[Dict[str, object]],
    slot_summary: Dict[str, float],
    grad_ablation: Dict[str, float],
    per_slot_rows: List[Dict[str, Any]],
) -> None:
    """Generate interactive HTML dashboard mirroring VisDrone's dashboard style."""
    comp_headers = "".join(f"<th>{html.escape(k)}</th>" for k in comp_rows[0].keys())
    comp_body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>"
        for r in comp_rows
    )

    slot_items = "".join(
        f"<div class='kpi'><div class='lbl'>{html.escape(k)}</div><div class='val'>{v:.4f}</div></div>"
        for k, v in slot_summary.items()
        if isinstance(v, (int, float)) and np.isfinite(v)
    )
    grad_items = "".join(
        f"<div class='kpi'><div class='lbl'>{html.escape(k)}</div><div class='val'>{v:.4f}</div></div>"
        for k, v in grad_ablation.items()
        if isinstance(v, (int, float)) and np.isfinite(v)
    )

    ps_headers = "".join(f"<th>{html.escape(k)}</th>" for k in per_slot_rows[0].keys()) if per_slot_rows else ""
    ps_body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>"
        for r in per_slot_rows
    )

    chart_files = [
        ("1. Component-by-Component Spatiotemporal Progression", "chart_01_component_progression.png"),
        ("2. TACO 6-Group, Topology, Concurrency & Ablation Summary", "chart_02_group_and_topology_map.png"),
        ("3. Per-Class TACO Atomic Activity AP Grid (Paper Table 10)", "chart_03_per_class_ap_heatmap.png"),
        ("4. Slot Attention Competition, Separability, Gradients & Ego Matrix", "chart_04_slot_attention_diagnostics.png"),
        ("5. Visual Spatiotemporal Dissection (RGB, BG Slot, Backbone PCA, Pos/Neg Slots)", "chart_05_visual_spatiotemporal_inspection.png"),
        ("6. Query Similarity & Paired Single-vs-Group Disambiguation", "chart_06_slot_similarity_and_single_group.png"),
    ]
    charts_html = "".join(
        f"<div class='card'><h3>{html.escape(title)}</h3><img src='{fname}' style='max-width:100%;'></div>"
        for title, fname in chart_files
        if os.path.isfile(os.path.join(out_dir, fname))
    )

    html_str = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Action-Slot Component Validation Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f5f7fa; color: #222; }}
  h1, h2 {{ color: #1f3a60; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: #fff; padding: 14px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .kpi .lbl {{ font-size: 11px; color: #666; text-transform: uppercase; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #1f3a60; margin-top: 4px; }}
  .card {{ background: #fff; padding: 18px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); margin-bottom: 24px; overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  th, td {{ border: 1px solid #e1e5eb; padding: 6px 9px; text-align: right; }}
  th {{ background: #1f3a60; color: #fff; text-align: center; }}
  td:first-child, td:nth-child(2) {{ text-align: left; font-weight: 600; }}
  tr:nth-child(even) {{ background: #f9fbfd; }}
</style>
</head>
<body>
  <h1>Action-Slot Component-by-Component Validation (TACO)</h1>
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Actor mAP (64 cls)</div><div class="val">{overall['mAP']:.4f}</div></div>
    <div class="kpi"><div class="lbl">mAP C / K(B) / P</div><div class="val">{overall['mAP_c']:.3f} / {overall['mAP_b']:.3f} / {overall['mAP_p']:.3f}</div></div>
    <div class="kpi"><div class="lbl">mAP C+ / K+(B+) / P+</div><div class="val">{overall['mAP_c_plus']:.3f} / {overall['mAP_b_plus']:.3f} / {overall['mAP_p_plus']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Micro F1 / Macro F1</div><div class="val">{overall['micro_f1']:.3f} / {overall['macro_f1']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Ego Acc / Macro F1</div><div class="val">{grad_ablation.get('ego_acc_pct', 0):.1f}% / {grad_ablation.get('ego_macro_f1', 0):.3f}</div></div>
    <div class="kpi"><div class="lbl">BG Slot IoU / Dice</div><div class="val">{slot_summary.get('bg_slot_iou', 0):.3f} / {slot_summary.get('bg_slot_dice', 0):.3f}</div></div>
    <div class="kpi"><div class="lbl">Pos/Neg Attn Ratio</div><div class="val">{slot_summary.get('pos_neg_attn_ratio', 0):.2f}x</div></div>
    <div class="kpi"><div class="lbl">Uniform-Attn &Delta;mAP</div><div class="val">{grad_ablation.get('ablation_uniform_attn_delta_mAP', 0):+.4f}</div></div>
    <div class="kpi"><div class="lbl">Time-Reverse &Delta;mAP</div><div class="val">{grad_ablation.get('ablation_time_reversed_delta_mAP', 0):+.4f}</div></div>
    <div class="kpi"><div class="lbl">Latency / Clip FPS</div><div class="val">{overall['latency_ms']:.1f} ms ({overall['frames_per_sec']:.1f} FPS)</div></div>
    <div class="kpi"><div class="lbl">Total Params</div><div class="val">{overall['params_total_m']:.2f}M</div></div>
  </div>
  <h2>Slot Attention Diagnostics (L_bg, L_neg, Competition, Geometry)</h2>
  <div class="kpi-grid">{slot_items}</div>
  <h2>Spatiotemporal Gradients, Ego &amp; Counterfactual Ablations</h2>
  <div class="kpi-grid">{grad_items}</div>
  <div class="card">
    <h2>Component-by-Component Breakdown</h2>
    <table><thead><tr>{comp_headers}</tr></thead><tbody>{comp_body}</tbody></table>
  </div>
  <div class="card">
    <h2>Per-Slot Diagnostics</h2>
    <table><thead><tr>{ps_headers}</tr></thead><tbody>{ps_body}</tbody></table>
  </div>
  {charts_html}
</body>
</html>"""
    with open(os.path.join(out_dir, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(html_str)


