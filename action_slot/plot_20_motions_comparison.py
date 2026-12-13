"""Generate 20 side-by-side 16-frame comparison PNGs (one per Motion m=0..19):
Top 16 frames: Baseline (64 entangled slots) using the exact GT class slot.
Bottom 16 frames: Causal v2 (20 shared motion slots) using Motion Slot m.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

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
    ALL_TRAJ_20,
    C_BASE,
    C_CAUS,
    _overlay_heatmap,
    _run_single_clip,
    build_models,
)
from action_slot.transform import Action_Slot_Transform


def get_motion_classes(m: int) -> List[int]:
    """Return the 64-class indices belonging to motion slot m (0..19)."""
    if m < 12:
        return [m, 12 + m, 24 + m, 36 + m]
    pm = m - 12
    return [48 + pm, 56 + pm]


@torch.no_grad()
def scan_all_val_clips(
    ds: ACTION_SLOT_LMDBDataset,
    baseline: torch.nn.Module,
    causal_v2: torch.nn.Module,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, np.ndarray]:
    """Fast batched scan over all val clips to get probabilities and attention peak curves."""
    n = len(ds)
    gt_list, bp_list, cp_list, cm_list, peaks_list = [], [], [], [], []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_inputs, batch_actor = [], []
        for idx in range(start, end):
            s = ds[idx]
            batch_inputs.append(s["inputs"])
            batch_actor.append(s["targets"]["actor"].float())
        x = torch.stack(batch_inputs, dim=0).to(device)
        gt_list.append(torch.stack(batch_actor, dim=0).numpy())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_b = baseline.predict(x)
            pred_c = causal_v2.predict(x)

        bp_list.append(torch.sigmoid(pred_b["actor"].float()).cpu().numpy())
        cp_list.append(torch.sigmoid(pred_c["actor"].float()).cpu().numpy())
        cm_list.append(torch.sigmoid(pred_c["factorized_aux"]["motion_logits"].float()).cpu().numpy())
        # Attention peak per frame per slot: (B, 20, 16)
        c_attn = pred_c["attn"][:, :, :20].float().amax(dim=(3, 4)).permute(0, 2, 1).cpu().numpy()
        peaks_list.append(c_attn)

        if end % 160 == 0 or end == n:
            print(f"  Scanned {end}/{n} val clips...", flush=True)

    return {
        "gt_64": np.concatenate(gt_list, axis=0),
        "base_probs": np.concatenate(bp_list, axis=0),
        "caus_probs": np.concatenate(cp_list, axis=0),
        "caus_mot": np.concatenate(cm_list, axis=0),
        "caus_peaks": np.concatenate(peaks_list, axis=0),
    }


def plot_single_motion_16frame(
    out_path: Path,
    m: int,
    clip_idx: int,
    cls_gt: int,
    d: Dict[str, Any],
) -> None:
    """Render 16 frames of Baseline (GT slot cls_gt) vs. Causal v2 (Motion slot m)."""
    traj_name = ALL_TRAJ_20[m]
    cls_name = TACO_64_LABELS[cls_gt]
    fam_tag = "Vehicle" if m < 12 else "Pedestrian"

    p_base = float(d["base_probs_64"][cls_gt])
    p_caus_m = float(d["caus_mot_20"][m])
    p_caus_cls = float(d["caus_probs_64"][cls_gt])

    rgb_seq = d["rgb"]                      # (16, H, W, 3)
    base_vol = d["base_attn"][:, cls_gt]    # (16, 8, 24)
    caus_vol = d["caus_attn"][:, m]         # (16, 8, 24)
    shared_vmax = max(float(caus_vol.max()), float(base_vol.max()), 0.28)

    fig = plt.figure(figsize=(16.5, 6.8), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.34, top=0.86, bottom=0.07, left=0.02, right=0.98)

    fig.suptitle(
        f"Motion #{m:02d} ({fam_tag}: {traj_name}) — GT: {cls_name} (Val Clip #{clip_idx})",
        fontsize=14, fontweight="bold", color="#212121", y=0.96,
    )

    base_status_col = "#2E7D32" if p_base >= 0.5 else "#C62828"
    caus_status_col = C_CAUS if p_caus_cls >= 0.5 else "#E65100"

    sections = [
        (
            outer[0],
            base_vol,
            f"TOP — Baseline (64 Entangled Slots): GT Slot #{cls_gt} ({cls_name})  |  Pred P({cls_name}) = {p_base:.2f}",
            C_BASE,
            base_status_col,
        ),
        (
            outer[1],
            caus_vol,
            f"BOTTOM — Causal v2 (20 Shared Motion Slots): Motion Slot #{m} ({traj_name})  |  "
            f"P(M={traj_name}) = {p_caus_m:.2f},  Pred P({cls_name}) = {p_caus_cls:.2f}",
            C_CAUS,
            caus_status_col,
        ),
    ]

    for sec_spec, vol, header_txt, badge_col, title_col in sections:
        inner = gridspec.GridSpecFromSubplotSpec(2, 8, subplot_spec=sec_spec, wspace=0.04, hspace=0.06)
        ax_b = fig.add_subplot(inner[0, :])
        ax_b.axis("off")
        ax_b.text(0.0, 1.12, header_txt, transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", color=title_col, va="bottom")

        for t in range(16):
            r, c = divmod(t, 8)
            ax = fig.add_subplot(inner[r, c])
            ax.imshow(_overlay_heatmap(rgb_seq[t], vol[t], cmap="jet", alpha=0.58, vmax=shared_vmax))
            ax.text(
                0.04, 0.92, f"t={t+1}",
                transform=ax.transAxes, fontsize=7.8, fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=badge_col, edgecolor="none", alpha=0.85),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CFD8DC")
                sp.set_linewidth(0.7)

    fig.text(
        0.5, 0.02,
        f"Shared color scale (vmax={shared_vmax:.2f}). Baseline uses its dedicated GT class slot #{cls_gt}; Causal v2 uses shared trajectory slot #{m}.",
        ha="center", fontsize=9.2, color="#424242", style="italic",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    os.chdir(str(PROJECT_ROOT))
    out_dir = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\motion_20_comparison")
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

    print("Scanning all 953 val clips for globally best representative per motion...", flush=True)
    scan = scan_all_val_clips(ds, baseline, causal_v2, device, batch_size=8)
    gt = scan["gt_64"]
    bp = scan["base_probs"]
    cp = scan["caus_probs"]
    cm = scan["caus_mot"]
    peaks = scan["caus_peaks"]

    summary: List[Dict[str, Any]] = []
    for m in range(20):
        traj_name = ALL_TRAJ_20[m]
        cls_ids = get_motion_classes(m)
        best_sc = -1e9
        best_pair = None

        for cls_gt in cls_ids:
            pos_clips = np.flatnonzero(gt[:, cls_gt] > 0.5)
            for idx in pos_clips:
                p_b = float(bp[idx, cls_gt])
                p_cm = float(cm[idx, m])
                p_cc = float(cp[idx, cls_gt])
                pk = peaks[idx, m]
                active_f = int((pk > 0.25).sum())
                mean_pk = float(pk.mean())
                n_act = int(gt[idx].sum())
                sc = (
                    p_cm * 1.5
                    + p_cc * 2.0
                    + 0.08 * active_f
                    + 0.5 * mean_pk
                    + 0.35 * (p_cc - p_b)
                    - 0.05 * max(0, n_act - 2)
                )
                if sc > best_sc:
                    best_sc = sc
                    best_pair = (int(idx), int(cls_gt))

        if best_pair is None:
            print(f"[WARN] Motion #{m:02d} ({traj_name}) has 0 positive clips!", flush=True)
            continue

        idx, cls_gt = best_pair
        d = _run_single_clip(baseline, causal_v2, ds[idx]["inputs"], device)
        out_path = out_dir / f"motion_{m:02d}_{traj_name}.png"
        plot_single_motion_16frame(out_path, m, idx, cls_gt, d)

        rec = {
            "motion_idx": m,
            "traj_name": traj_name,
            "clip_idx": idx,
            "gt_cls_idx": cls_gt,
            "gt_cls_name": TACO_64_LABELS[cls_gt],
            "base_prob": round(float(d["base_probs_64"][cls_gt]), 4),
            "caus_motion_prob": round(float(d["caus_mot_20"][m]), 4),
            "caus_cls_prob": round(float(d["caus_probs_64"][cls_gt]), 4),
            "file": str(out_path),
        }
        summary.append(rec)
        print(
            f"Saved {out_path.name} | Clip #{idx} | GT={rec['gt_cls_name']} | "
            f"Base={rec['base_prob']:.2f} vs Caus(M={rec['caus_motion_prob']:.2f}, Cls={rec['caus_cls_prob']:.2f})",
            flush=True,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE! Generated {len(summary)} motion comparison figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
