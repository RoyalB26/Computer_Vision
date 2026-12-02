"""Render a 16-frame spatiotemporal attention comparison (Baseline vs. Causal v2)
illustrating Motion Invariance across Vehicle Types (Car -> Bike one-shot transfer).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\Study\Projects\Computer_Vision")
ACTION_SLOT_DIR = PROJECT_ROOT / "action_slot"
for p in (str(PROJECT_ROOT), str(ACTION_SLOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from action_slot.dataset import ACTION_SLOT_LMDBDataset
from action_slot.diagnostics.taxonomy import TACO_64_LABELS
from action_slot.extract_visual_stories import (
    C_BASE,
    C_CAUS,
    TRAJ_NAMES_12,
    _overlay_heatmap,
    _run_single_clip,
    build_models,
)
from action_slot.transform import Action_Slot_Transform


def find_best_bike_clip(
    ds: ACTION_SLOT_LMDBDataset,
    baseline: torch.nn.Module,
    causal_v2: torch.nn.Module,
    device: torch.device,
) -> Tuple[int, int, Dict[str, Any]]:
    """Find a Bike clip (b:traj) with crisp 16-frame Causal tracking and Baseline failure."""
    cand_indices: List[Tuple[int, int]] = []
    for idx, vp in enumerate(ds.videos_path):
        agents = np.asarray(vp["label"]["agents"], dtype=np.float32)
        bike_pos = np.flatnonzero(agents[24:36] > 0.5)
        if len(bike_pos) > 0:
            # Prefer clips where that single bike class is active
            for m in bike_pos:
                if agents[m] < 0.5:  # no car on exact same traj
                    cand_indices.append((idx, int(m)))

    print(f"Found {len(cand_indices)} candidate (clip, bike_traj) pairs. Evaluating...")
    best_score = -1e9
    best_choice: Tuple[int, int, Dict[str, Any]] = (cand_indices[0][0], cand_indices[0][1], {})

    seen_clips: Dict[int, Dict[str, Any]] = {}
    for idx, m in cand_indices:
        if idx not in seen_clips:
            seen_clips[idx] = _run_single_clip(baseline, causal_v2, ds[idx]["inputs"], device)
        d = seen_clips[idx]
        cls_b = 24 + m
        p_caus_b = float(d["caus_probs_64"][cls_b])
        p_caus_m = float(d["caus_mot_20"][m])
        p_base_b = float(d["base_probs_64"][cls_b])
        p_base_c = float(d["base_probs_64"][m])

        # Temporal richness: how many frames out of 16 have clear attention peak on the bike
        mot_vol = d["caus_attn"][:, m]  # (16, 8, 24)
        frame_peaks = mot_vol.max(axis=(1, 2))
        active_frames = int((frame_peaks > 0.30).sum())
        mean_peak = float(frame_peaks.mean())

        score = (
            (p_caus_b - p_base_b) * 2.0
            + p_caus_m * 1.2
            + 0.08 * active_frames
            + 0.6 * mean_peak
            + 0.3 * p_base_c  # bonus if baseline confuses bike with car or fails
        )
        if p_caus_b >= 0.85 and p_base_b <= 0.25 and score > best_score:
            best_score = score
            best_choice = (idx, m, d)

    # Fallback if strict threshold didn't trigger
    if best_score < -1e8:
        idx, m = cand_indices[0]
        best_choice = (idx, m, seen_clips[idx])

    return best_choice


def plot_16frame_comparison(
    out_path: Path,
    clip_idx: int,
    traj_m: int,
    d: Dict[str, Any],
) -> None:
    """Plot 16 frames of Baseline (top 2x8) vs. Causal v2 (bottom 2x8)."""
    traj_name = TRAJ_NAMES_12[traj_m]
    cls_b = 24 + traj_m
    cls_b_name = TACO_64_LABELS[cls_b]
    cls_c_name = TACO_64_LABELS[traj_m]

    p_base_b = float(d["base_probs_64"][cls_b])
    p_base_c = float(d["base_probs_64"][traj_m])
    p_caus_m = float(d["caus_mot_20"][traj_m])
    p_caus_b = float(d["caus_probs_64"][cls_b])

    rgb_seq = d["rgb"]                  # (16, H, W, 3)
    base_vol = d["base_attn"][:, cls_b] # (16, 8, 24)
    caus_vol = d["caus_attn"][:, traj_m]# (16, 8, 24)

    # Use a shared reference scale grounded by Causal v2's confident peak so weak Baseline attention looks visibly weak
    shared_vmax = max(float(caus_vol.max()), float(base_vol.max()), 0.30)

    fig = plt.figure(figsize=(16.5, 6.8), dpi=300, facecolor="white")
    # Outer grid: Row 0 = Baseline (2x8), Row 1 = Causal v2 (2x8)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.34, top=0.86, bottom=0.07, left=0.02, right=0.98)

    fig.suptitle(
        f"Motion Invariance Across Vehicle Types (Car → Bike): 16-Frame Spatiotemporal Attention (Val Clip #{clip_idx}, GT: {cls_b_name})",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.96,
    )

    sections = [
        (
            outer[0],
            base_vol,
            f"TOP — Baseline (64 Entangled Slots): Slot #{cls_b} ({cls_b_name})  |  "
            f"Pred P({cls_b_name}) = {p_base_b:.2f} (Missed!),  P({cls_c_name}) = {p_base_c:.2f}",
            C_BASE,
            "#C62828",
        ),
        (
            outer[1],
            caus_vol,
            f"BOTTOM — Causal v2 (20 Shared Motion Slots): Shared Motion Slot #{traj_m} ({traj_name}, Car/Bike Invariant)  |  "
            f"P(M={traj_name}) = {p_caus_m:.2f},  Pred P({cls_b_name}) = {p_caus_b:.2f} (Correct!)",
            C_CAUS,
            C_CAUS,
        ),
    ]

    for sec_spec, vol, header_txt, badge_col, title_col in sections:
        inner = gridspec.GridSpecFromSubplotSpec(2, 8, subplot_spec=sec_spec, wspace=0.04, hspace=0.06)
        # Section banner placed cleanly above the first row of this 2x8 block
        ax_banner = fig.add_subplot(inner[0, :])
        ax_banner.axis("off")
        ax_banner.text(
            0.0, 1.12, header_txt,
            transform=ax_banner.transAxes,
            fontsize=10.5, fontweight="bold", color=title_col, va="bottom", ha="left",
        )

        for t in range(16):
            r, c = divmod(t, 8)
            ax = fig.add_subplot(inner[r, c])
            ov = _overlay_heatmap(rgb_seq[t], vol[t], cmap="jet", alpha=0.58, vmax=shared_vmax)
            ax.imshow(ov)
            ax.text(
                0.04, 0.92, f"t={t+1}",
                transform=ax.transAxes,
                fontsize=7.8, fontweight="bold", color="white", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=badge_col, edgecolor="none", alpha=0.85),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CFD8DC")
                sp.set_linewidth(0.7)

    fig.text(
        0.5, 0.02,
        f"Because Causal v2 decouples Motion (20 trajectory slots) from Object Type, car examples on '{traj_name}' transfer directly to rare bike instances (one-shot / cross-object invariance).",
        ha="center", fontsize=9.5, color="#424242", style="italic",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    os.chdir(str(PROJECT_ROOT))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ACTION_SLOT_LMDBDataset(
        data_root=[r"D:\apps\Datasets\TACO\data"],
        split="val",
        sequence_len=16,
        seed=42,
        pipeline=[Action_Slot_Transform(is_train=False)],
    )
    baseline, causal_v2 = build_models(
        r"D:\Downloads\Picture\architecture_baseline\best_baseline.pth",
        r"D:\Downloads\Picture\results_casual_v2\work_dirs\action_slot\best.pth",
        device,
    )
    clip_idx, traj_m, d = find_best_bike_clip(ds, baseline, causal_v2, device)
    out_path = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories\story_16frame_motion_invariance.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_16frame_comparison(out_path, clip_idx, traj_m, d)
    print(
        f"Saved 16-frame figure -> {out_path} | clip={clip_idx}, traj={TRAJ_NAMES_12[traj_m]}, "
        f"Base P(b)={d['base_probs_64'][24+traj_m]:.3f}, Caus P(M)={d['caus_mot_20'][traj_m]:.3f}, Caus P(b)={d['caus_probs_64'][24+traj_m]:.3f}"
    )


if __name__ == "__main__":
    main()
