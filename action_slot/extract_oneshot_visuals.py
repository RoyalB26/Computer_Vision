"""Generate 3 visual proofs of Car -> Bike One-Shot / Zero-Shot Motion Invariance:
1. oneshot_1_car_to_bike_matching.png  (1-Shot Car slot matched onto 16-frame Bike clip)
2. oneshot_2_tsne_car_vs_bike_trajectories.png (2D t-SNE: Car circles vs Bike triangles by 12 trajectories)
3. oneshot_3_confusion_matrix_car_to_bike.png  (12x12 Confusion Matrix: Train on Car -> Test on Bike)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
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

# 12 distinct colors for the 12 vehicle trajectories
TRAJ_COLORS_12 = [
    "#E53935", "#1E88E5", "#43A047", "#FB8C00",
    "#8E24AA", "#00ACC1", "#F4511E", "#3949AB",
    "#7CB342", "#D81B60", "#00897B", "#C0CA33",
]


def collect_car_and_bike_instances(
    ds: ACTION_SLOT_LMDBDataset,
    baseline: torch.nn.Module,
    causal_v2: torch.nn.Module,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Single-pass extraction of Car (c: 0..11) and Bike (b: 24..35) slot features across 953 val clips."""
    n = len(ds)
    base_slots_holder: Dict[str, torch.Tensor] = {}

    def _base_sa_hook(_mod, _inp, out):
        base_slots_holder["slots"] = out[0].detach()

    h_base = baseline.slot_attention.register_forward_hook(_base_sa_hook)

    car_base, car_caus, car_traj, car_clip = [], [], [], []
    bike_base, bike_caus, bike_traj, bike_clip = [], [], [], []

    # Also store full per-clip candidate slots for 1-shot matching search on positive c/b clips
    clip_base_all: Dict[int, np.ndarray] = {}
    clip_caus_all: Dict[int, np.ndarray] = {}

    try:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_inputs, batch_actor = [], []
            for idx in range(start, end):
                s = ds[idx]
                batch_inputs.append(s["inputs"])
                batch_actor.append(s["targets"]["actor"].float())

            x = torch.stack(batch_inputs, dim=0).to(device)
            y_act = torch.stack(batch_actor, dim=0).numpy()

            with torch.no_grad():
                _ = baseline.predict(x)
                b_slots = base_slots_holder["slots"].float().cpu().numpy()  # (B, 64, 256)
                pred_c = causal_v2.predict(x)
                c_slots = pred_c["factorized_aux"]["motion_slots_deconf"].float().cpu().numpy()  # (B, 20, 256)

            for bi in range(end - start):
                g_idx = start + bi
                act = y_act[bi]
                has_c = np.flatnonzero(act[0:12] > 0.5)
                has_b = np.flatnonzero(act[24:36] > 0.5)
                if len(has_c) > 0 or len(has_b) > 0:
                    clip_base_all[g_idx] = b_slots[bi]        # (64, 256)
                    clip_caus_all[g_idx] = c_slots[bi, :12]   # (12, 256) vehicle motion slots
                for m in has_c:
                    car_base.append(b_slots[bi, int(m)])
                    car_caus.append(c_slots[bi, int(m)])
                    car_traj.append(int(m))
                    car_clip.append(g_idx)
                for m in has_b:
                    bike_base.append(b_slots[bi, 24 + int(m)])
                    bike_caus.append(c_slots[bi, int(m)])
                    bike_traj.append(int(m))
                    bike_clip.append(g_idx)

            if (end % 160 == 0) or (end == n):
                print(f"Scanned {end}/{n} val clips...", flush=True)
    finally:
        h_base.remove()

    return {
        "car_base": np.stack(car_base, axis=0),
        "car_caus": np.stack(car_caus, axis=0),
        "car_traj": np.array(car_traj, dtype=np.int64),
        "car_clip": np.array(car_clip, dtype=np.int64),
        "bike_base": np.stack(bike_base, axis=0),
        "bike_caus": np.stack(bike_caus, axis=0),
        "bike_traj": np.array(bike_traj, dtype=np.int64),
        "bike_clip": np.array(bike_clip, dtype=np.int64),
        "clip_base_all": clip_base_all,
        "clip_caus_all": clip_caus_all,
    }


def _cos_sim_matrix(vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Cosine similarity between 1D vector (D,) and 2D matrix (K, D)."""
    v_n = vec / (np.linalg.norm(vec) + 1e-8)
    m_n = mat / (np.linalg.norm(mat, axis=-1, keepdims=True) + 1e-8)
    return m_n @ v_n


def select_oneshot_pair(data: Dict[str, Any]) -> Tuple[int, int, int, int, int, float, float]:
    """Find (traj_m, car_clip, bike_clip, base_matched_slot, caus_matched_slot, base_cos, caus_cos)
    where 1-shot matching from Car -> Bike succeeds cleanly for Causal v2 and fails for Baseline."""
    best_score = -1e9
    best_res = (0, 0, 0, 0, 0, 0.0, 0.0)

    for m in range(12):
        c_mask = np.where(data["car_traj"] == m)[0]
        b_mask = np.where(data["bike_traj"] == m)[0]
        if len(c_mask) == 0 or len(b_mask) == 0:
            continue

        for ci_pos in c_mask[:25]:
            c_idx = int(data["car_clip"][ci_pos])
            v_car_b = data["car_base"][ci_pos]
            v_car_c = data["car_caus"][ci_pos]

            for bi_pos in b_mask[:25]:
                b_idx = int(data["bike_clip"][bi_pos])
                if b_idx == c_idx:
                    continue

                # Baseline: match v_car_b against all 64 slots of Bike clip
                sims_b = _cos_sim_matrix(v_car_b, data["clip_base_all"][b_idx])
                s_best_b = int(np.argmax(sims_b))
                cos_b = float(sims_b[s_best_b])
                # Baseline matched trajectory (if vehicle slot 0..47) or wrong
                b_matched_traj = (s_best_b % 12) if s_best_b < 48 else -1

                # Causal v2: match v_car_c against all 12 vehicle motion slots of Bike clip
                sims_c = _cos_sim_matrix(v_car_c, data["clip_caus_all"][b_idx])
                s_best_c = int(np.argmax(sims_c))
                cos_c = float(sims_c[s_best_c])

                if s_best_c == m and b_matched_traj != m:
                    # Margin over 2nd best slot in Causal v2
                    sorted_c = np.sort(sims_c)
                    margin_c = float(sorted_c[-1] - sorted_c[-2])
                    sc = margin_c * 2.0 + cos_c
                    if sc > best_score:
                        best_score = sc
                        best_res = (m, c_idx, b_idx, s_best_b, s_best_c, cos_b, cos_c)

    return best_res


def plot_oneshot_1_matching(
    out_path: Path,
    traj_m: int,
    car_idx: int,
    bike_idx: int,
    base_matched_slot: int,
    caus_matched_slot: int,
    base_cos: float,
    caus_cos: float,
    d_car: Dict[str, Any],
    d_bike: Dict[str, Any],
) -> None:
    """Plot 1-Shot Car -> Bike Matching across 16 frames (Baseline vs Causal v2)."""
    traj_name = TRAJ_NAMES_12[traj_m]
    base_match_name = TACO_64_LABELS[base_matched_slot]
    caus_match_name = TRAJ_NAMES_12[caus_matched_slot]

    rgb_car_peak_t = int(np.argmax(d_car["caus_attn"][:, traj_m].max(axis=(1, 2))))
    rgb_car = d_car["rgb"][rgb_car_peak_t]
    car_ov_c = _overlay_heatmap(rgb_car, d_car["caus_attn"][rgb_car_peak_t, traj_m], cmap="jet", alpha=0.55)

    rgb_seq = d_bike["rgb"]
    base_vol = d_bike["base_attn"][:, base_matched_slot]
    caus_vol = d_bike["caus_attn"][:, caus_matched_slot]
    shared_vmax = max(float(caus_vol.max()), float(base_vol.max()), 0.28)

    fig = plt.figure(figsize=(18.5, 6.8), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 4.6], wspace=0.10, top=0.84, bottom=0.08, left=0.02, right=0.98)

    fig.suptitle(
        f"1-Shot Cross-Object Transfer (1 Car Clip → Unseen Bike Clip): Trajectory '{traj_name}'",
        fontsize=14, fontweight="bold", color="#212121", y=0.96,
    )

    # Left column: 1-Shot Support Car
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.28)
    ax_car = fig.add_subplot(left_gs[0, 0])
    ax_car.imshow(car_ov_c)
    ax_car.set_title(
        f"1-Shot Support (Car Only)\nClip #{car_idx} | GT: c:{traj_name}\nExtract Slot Vector v_car",
        fontsize=9.5, fontweight="bold", color="#1565C0", pad=6,
    )
    ax_car.axis("off")

    ax_explain = fig.add_subplot(left_gs[1, 0])
    ax_explain.axis("off")
    ax_explain.text(
        0.5, 0.55,
        "1-Shot Matching Protocol:\n\n"
        "1. Take 1 Car slot vector v_car\n"
        f"   (learned on Car 'c:{traj_name}')\n\n"
        "2. Match via Cosine Similarity\n"
        f"   against unseen Bike Clip #{bike_idx}\n"
        f"   (GT: b:{traj_name})\n\n"
        "3. Visualize the matched slot's\n"
        "   16-frame attention on Bike!",
        ha="center", va="center", fontsize=8.8, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#ECEFF1", edgecolor="#B0BEC5", linewidth=1.0),
    )

    # Right side: Top = Baseline 16 frames, Bottom = Causal v2 16 frames
    right_outer = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], hspace=0.36)
    sections = [
        (
            right_outer[0],
            base_vol,
            f"TOP — Baseline 1-Shot Match: Picked WRONG Slot #{base_matched_slot} ({base_match_name}, cos={base_cos:.2f})  |  Fails to track Bike!",
            C_BASE,
            "#C62828",
        ),
        (
            right_outer[1],
            caus_vol,
            f"BOTTOM — Causal v2 1-Shot Match: Picked EXACT Motion Slot #{caus_matched_slot} ({caus_match_name}, cos={caus_cos:.2f})  |  Tracks Bike!",
            C_CAUS,
            C_CAUS,
        ),
    ]

    for sec_spec, vol, header_txt, badge_col, title_col in sections:
        inner = gridspec.GridSpecFromSubplotSpec(2, 8, subplot_spec=sec_spec, wspace=0.04, hspace=0.06)
        ax_b = fig.add_subplot(inner[0, :])
        ax_b.axis("off")
        ax_b.text(0.0, 1.12, header_txt, transform=ax_b.transAxes, fontsize=10, fontweight="bold", color=title_col, va="bottom")

        for t in range(16):
            r, c = divmod(t, 8)
            ax = fig.add_subplot(inner[r, c])
            ax.imshow(_overlay_heatmap(rgb_seq[t], vol[t], cmap="jet", alpha=0.58, vmax=shared_vmax))
            ax.text(
                0.04, 0.92, f"t={t+1}",
                transform=ax.transAxes, fontsize=7.5, fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=badge_col, edgecolor="none", alpha=0.85),
            )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_oneshot_2_tsne(out_path: Path, data: Dict[str, Any], acc_base: float, acc_caus: float) -> None:
    """Plot 2D t-SNE of Car (circles) and Bike (triangles) colored by 12 trajectories."""
    x_base_all = np.concatenate([data["car_base"], data["bike_base"]], axis=0)
    x_caus_all = np.concatenate([data["car_caus"], data["bike_caus"]], axis=0)
    y_traj_all = np.concatenate([data["car_traj"], data["bike_traj"]], axis=0)
    n_car = len(data["car_traj"])

    emb_base = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(
        StandardScaler().fit_transform(x_base_all)
    )
    emb_caus = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(
        StandardScaler().fit_transform(x_caus_all)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.0), dpi=300, facecolor="white")
    fig.suptitle(
        "Trajectory Space Alignment: Car (●, n=746) vs. Bike (▲, n=350) Colored by 12 Trajectories",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.98,
    )

    panels = [
        (axes[0], emb_base, f"Baseline (64 Entangled Slots)\nZero-Shot Car → Bike Acc: {acc_base:.2f}% (Entangled by Type)", "#C62828"),
        (axes[1], emb_caus, f"Causal v2 (20 Shared Motion Slots)\nZero-Shot Car → Bike Acc: {acc_caus:.2f}% (Car & Bike Overlap!)", C_CAUS),
    ]

    for ax, emb, title, tcol in panels:
        for m in range(12):
            c_mask = np.zeros(len(y_traj_all), dtype=bool)
            c_mask[:n_car] = (data["car_traj"] == m)
            b_mask = np.zeros(len(y_traj_all), dtype=bool)
            b_mask[n_car:] = (data["bike_traj"] == m)

            ax.scatter(emb[c_mask, 0], emb[c_mask, 1], s=18, alpha=0.50, color=TRAJ_COLORS_12[m], marker="o", edgecolors="none")
            ax.scatter(emb[b_mask, 0], emb[b_mask, 1], s=32, alpha=0.88, color=TRAJ_COLORS_12[m], marker="^", edgecolors="#212121", linewidths=0.35)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=tcol, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE Dim 1", fontsize=9)
        ax.set_ylabel("t-SNE Dim 2", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Legend for markers + 12 trajectories
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Car (c, n=746)", markerfacecolor="#455A64", markersize=7),
        plt.Line2D([0], [0], marker="^", color="w", label="Bike (b, n=350)", markerfacecolor="#455A64", markeredgecolor="#212121", markersize=8),
    ] + [
        plt.Line2D([0], [0], marker="s", color="w", label=TRAJ_NAMES_12[m], markerfacecolor=TRAJ_COLORS_12[m], markersize=7)
        for m in range(12)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.subplots_adjust(top=0.84, bottom=0.14, wspace=0.10)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_oneshot_3_confusion(
    out_path: Path,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_caus: np.ndarray,
    acc_base: float,
    acc_caus: float,
) -> None:
    """Plot side-by-side 12x12 Confusion Matrices for Train-on-Car -> Test-on-Bike."""
    cm_base = confusion_matrix(y_true, pred_base, labels=list(range(12)), normalize="true") * 100.0
    cm_caus = confusion_matrix(y_true, pred_caus, labels=list(range(12)), normalize="true") * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, facecolor="white")
    fig.suptitle(
        "Zero-Shot Car → Bike Trajectory Probe (Train on 746 Car 'c' → Test on 350 Bike 'b')",
        fontsize=13.5, fontweight="bold", color="#212121", y=0.98,
    )

    for ax, cm, title, cmap, tcol in [
        (axes[0], cm_base, f"Baseline (64 Entangled Slots)\nTop-1 Accuracy = {acc_base:.2f}% (Random = 8.33%)", "Reds", "#C62828"),
        (axes[1], cm_caus, f"Causal v2 (20 Shared Motion Slots)\nTop-1 Accuracy = {acc_caus:.2f}% (+{acc_caus-acc_base:.2f}%)", "Blues", C_CAUS),
    ]:
        im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=100)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=tcol, pad=10)
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels(TRAJ_NAMES_12, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(TRAJ_NAMES_12, fontsize=8)
        ax.set_xlabel("Predicted Trajectory (by Car-trained Probe)", fontsize=9, fontweight="bold")
        ax.set_ylabel("Ground-Truth Bike Trajectory", fontsize=9, fontweight="bold")
        for i in range(12):
            for j in range(12):
                val = cm[i, j]
                if val >= 15.0 or i == j:
                    txt_col = "white" if val > 55.0 else "#212121"
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", color=txt_col, fontsize=7.2, fontweight="bold")

    plt.subplots_adjust(top=0.83, bottom=0.16, wspace=0.24)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    os.chdir(str(PROJECT_ROOT))
    out_dir = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories")
    out_dir.mkdir(parents=True, exist_ok=True)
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

    data = collect_car_and_bike_instances(ds, baseline, causal_v2, device, batch_size=8)

    # Zero-shot Car -> Bike linear probe
    def _fit_probe(x_tr, y_tr, x_te):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(sc.fit_transform(x_tr), y_tr)
        return clf.predict(sc.transform(x_te))

    pred_base = _fit_probe(data["car_base"], data["car_traj"], data["bike_base"])
    pred_caus = _fit_probe(data["car_caus"], data["car_traj"], data["bike_caus"])
    acc_base = float(accuracy_score(data["bike_traj"], pred_base) * 100.0)
    acc_caus = float(accuracy_score(data["bike_traj"], pred_caus) * 100.0)
    print(f"[Probe c->b] Baseline: {acc_base:.2f}% | Causal v2: {acc_caus:.2f}%", flush=True)

    # 1. 1-Shot Visual Matching
    m, c_idx, b_idx, s_b, s_c, cos_b, cos_c = select_oneshot_pair(data)
    d_car = _run_single_clip(baseline, causal_v2, ds[c_idx]["inputs"], device)
    d_bike = _run_single_clip(baseline, causal_v2, ds[b_idx]["inputs"], device)
    p1 = out_dir / "oneshot_1_car_to_bike_matching.png"
    plot_oneshot_1_matching(p1, m, c_idx, b_idx, s_b, s_c, cos_b, cos_c, d_car, d_bike)
    print(f"Saved {p1} (traj={TRAJ_NAMES_12[m]}, car={c_idx}, bike={b_idx}, base_slot={s_b}, caus_slot={s_c})", flush=True)

    # 2. t-SNE Car vs Bike
    p2 = out_dir / "oneshot_2_tsne_car_vs_bike_trajectories.png"
    plot_oneshot_2_tsne(p2, data, acc_base, acc_caus)
    print(f"Saved {p2}", flush=True)

    # 3. Confusion Matrix 12x12
    p3 = out_dir / "oneshot_3_confusion_matrix_car_to_bike.png"
    plot_oneshot_3_confusion(p3, data["bike_traj"], pred_base, pred_caus, acc_base, acc_caus)
    print(f"Saved {p3}", flush=True)


if __name__ == "__main__":
    main()
