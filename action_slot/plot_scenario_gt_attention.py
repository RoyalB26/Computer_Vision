"""Plot 16-frame attention maps (Baseline GT slot vs. Causal v2 Motion slot)
for every non-ego ground truth listed in a TACO scenario's retrieve_gt.txt.
"""
from __future__ import annotations

import argparse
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
from PIL import Image
import torch

PROJECT_ROOT = Path(r"D:\Study\Projects\Computer_Vision")
ACTION_SLOT_DIR = PROJECT_ROOT / "action_slot"
for p in (str(PROJECT_ROOT), str(ACTION_SLOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from action_slot.diagnostics.taxonomy import TACO_64_LABELS
from action_slot.extract_visual_stories import (
    ALL_TRAJ_20,
    C_BASE,
    C_CAUS,
    _overlay_heatmap,
    _run_single_clip,
    build_models,
)


def parse_retrieve_gt(gt_path: Path) -> List[Tuple[str, int, int]]:
    """Parse retrieve_gt.txt into [(raw_line, cls_gt, motion_m)] excluding ego/non-actor lines."""
    label_to_idx = {lbl.lower(): i for i, lbl in enumerate(TACO_64_LABELS)}
    parsed: List[Tuple[str, int, int]] = []
    for raw in gt_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        low = s.lower()
        if low in label_to_idx:
            cls_gt = label_to_idx[low]
            m = (cls_gt % 12) if cls_gt < 48 else (12 + (cls_gt - 48) % 8)
            parsed.append((s, cls_gt, m))
        else:
            print(f"[Skip non-actor/ego line] '{s}'", flush=True)
    return parsed


def load_middle_16frames(rgb_front_dir: Path, seq_len: int = 16) -> Tuple[torch.Tensor, List[str]]:
    """Sample the middle strided 16-frame clip matching TACO val sampling."""
    files = sorted([f for f in rgb_front_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not files:
        raise FileNotFoundError(f"No RGB images found in {rgb_front_dir}")

    n_files = len(files)
    clips: List[List[Path]] = []
    if n_files >= 50:
        step = max(1, n_files // seq_len)
        for start in range(min(50, n_files)):
            if start + (seq_len - 1) * step >= n_files:
                break
            clips.append([files[start + k * step] for k in range(seq_len)])
    if not clips:
        if n_files >= seq_len:
            step = max(1, n_files // seq_len)
            clips.append([files[k * step] for k in range(seq_len)])
        else:
            idxs = np.linspace(0, n_files - 1, seq_len).round().astype(int).tolist()
            clips.append([files[i] for i in idxs])

    chosen = clips[len(clips) // 2]
    frames = []
    for p in chosen:
        img = Image.open(p).convert("RGB").resize((768, 256), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)  # (256, 768, 3)
        frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    tensor_16 = torch.stack(frames, dim=0)  # (16, 3, 256, 768) uint8 RGB
    return tensor_16, [p.name for p in chosen]


def plot_gt_16frame(
    out_path: Path,
    scenario_name: str,
    m: int,
    cls_gt: int,
    d: Dict[str, Any],
) -> None:
    """Plot 16-frame Baseline (GT slot cls_gt) vs. Causal v2 (Motion slot m)."""
    traj_name = ALL_TRAJ_20[m]
    cls_name = TACO_64_LABELS[cls_gt]
    fam_tag = "Vehicle" if m < 12 else "Pedestrian"

    p_base = float(d["base_probs_64"][cls_gt])
    p_caus_m = float(d["caus_mot_20"][m])
    p_caus_cls = float(d["caus_probs_64"][cls_gt])

    rgb_seq = d["rgb"]
    base_vol = d["base_attn"][:, cls_gt]
    caus_vol = d["caus_attn"][:, m]
    shared_vmax = max(float(caus_vol.max()), float(base_vol.max()), 0.28)

    fig = plt.figure(figsize=(16.5, 6.8), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.34, top=0.86, bottom=0.07, left=0.02, right=0.98)

    fig.suptitle(
        f"Scenario {scenario_name} — GT: {cls_name} ({fam_tag}: {traj_name}, Motion Slot #{m:02d})",
        fontsize=14, fontweight="bold", color="#212121", y=0.96,
    )

    base_col = "#2E7D32" if p_base >= 0.5 else "#C62828"
    caus_col = C_CAUS if p_caus_cls >= 0.5 else "#E65100"

    sections = [
        (
            outer[0],
            base_vol,
            f"TOP — Baseline (64 Entangled Slots): GT Slot #{cls_gt} ({cls_name})  |  Pred P({cls_name}) = {p_base:.2f}",
            C_BASE,
            base_col,
        ),
        (
            outer[1],
            caus_vol,
            f"BOTTOM — Causal v2 (20 Shared Motion Slots): Motion Slot #{m} ({traj_name})  |  "
            f"P(M={traj_name}) = {p_caus_m:.2f},  Pred P({cls_name}) = {p_caus_cls:.2f}",
            C_CAUS,
            caus_col,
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
        f"Shared color scale (vmax={shared_vmax:.2f}). Baseline uses its GT class slot #{cls_gt}; Causal v2 uses shared trajectory slot #{m}.",
        ha="center", fontsize=9.2, color="#424242", style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 16-frame attention maps for all non-ego GT in retrieve_gt.txt.")
    parser.add_argument("--scenario-dir", default=r"D:\apps\Datasets\TACO\ap_Town03\i2\variant_scenario\5095")
    parser.add_argument("--out-dir", default=r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\scenario_5095_gt_attention")
    args = parser.parse_args()

    os.chdir(str(PROJECT_ROOT))
    scen_dir = Path(args.scenario_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_items = parse_retrieve_gt(scen_dir / "retrieve_gt.txt")
    print(f"Found {len(gt_items)} non-ego ground truth labels: {[g[0] for g in gt_items]}", flush=True)

    inputs_16, frame_names = load_middle_16frames(scen_dir / "rgb" / "front", seq_len=16)
    print(f"Sampled 16 frames ({frame_names[0]} .. {frame_names[-1]})", flush=True)

    baseline, causal_v2 = build_models(
        r"D:\Downloads\Picture\architecture_baseline\best_baseline.pth",
        r"D:\Downloads\Picture\results_casual_v2\work_dirs\action_slot\best.pth",
        device,
    )
    d = _run_single_clip(baseline, causal_v2, inputs_16, device)

    scen_label = f"{scen_dir.parent.parent.name}/{scen_dir.name}"
    summary: List[Dict[str, Any]] = []
    for idx, (raw_lbl, cls_gt, m) in enumerate(gt_items, start=1):
        cls_name = TACO_64_LABELS[cls_gt]
        safe_name = cls_name.replace(":", "_").replace("+", "_plus")
        out_path = out_dir / f"gt_{idx:02d}_{safe_name}.png"
        plot_gt_16frame(out_path, scen_label, m, cls_gt, d)
        rec = {
            "gt_index": idx,
            "raw_gt": raw_lbl,
            "cls_name": cls_name,
            "cls_idx": cls_gt,
            "motion_slot": m,
            "traj_name": ALL_TRAJ_20[m],
            "base_prob": round(float(d["base_probs_64"][cls_gt]), 4),
            "caus_motion_prob": round(float(d["caus_mot_20"][m]), 4),
            "caus_cls_prob": round(float(d["caus_probs_64"][cls_gt]), 4),
            "file": str(out_path),
        }
        summary.append(rec)
        print(
            f"Saved {out_path.name} | GT={cls_name} (slot m={m}) | "
            f"Base={rec['base_prob']:.2f} vs Caus(M={rec['caus_motion_prob']:.2f}, Cls={rec['caus_cls_prob']:.2f})",
            flush=True,
        )

    (out_dir / "summary.json").write_text(json.dumps({"scenario_dir": str(scen_dir), "frames": frame_names, "items": summary}, indent=2), encoding="utf-8")
    print(f"DONE! Saved {len(summary)} figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
