"""Fast targeted regeneration of oneshot_1_car_to_bike_matching.png using a verified pure-Bike clip."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\Study\Projects\Computer_Vision")
ACTION_SLOT_DIR = PROJECT_ROOT / "action_slot"
for p in (str(PROJECT_ROOT), str(ACTION_SLOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from action_slot.dataset import ACTION_SLOT_LMDBDataset
from action_slot.extract_oneshot_visuals import _cos_sim_matrix, plot_oneshot_1_matching
from action_slot.extract_visual_stories import TRAJ_NAMES_12, _run_single_clip, build_models
from action_slot.transform import Action_Slot_Transform


def extract_slots_for_indices(
    ds: ACTION_SLOT_LMDBDataset,
    baseline: torch.nn.Module,
    causal_v2: torch.nn.Module,
    device: torch.device,
    indices: List[int],
) -> Dict[int, Dict[str, Any]]:
    """Run Baseline and Causal v2 only on selected clip indices."""
    base_slots_holder: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, out):
        base_slots_holder["slots"] = out[0].detach()

    h = baseline.slot_attention.register_forward_hook(_hook)
    out: Dict[int, Dict[str, Any]] = {}
    try:
        for idx in indices:
            s = ds[idx]
            x = s["inputs"].unsqueeze(0).to(device)
            with torch.no_grad():
                _ = baseline.predict(x)
                b_slots = base_slots_holder["slots"][0].float().cpu().numpy()  # (64, 256)
                pred_c = causal_v2.predict(x)
                c_slots = pred_c["factorized_aux"]["motion_slots_deconf"][0, :12].float().cpu().numpy()  # (12, 256)
            d = _run_single_clip(baseline, causal_v2, s["inputs"], device)
            d["b_slots"] = b_slots
            d["c_slots"] = c_slots
            out[idx] = d
    finally:
        h.remove()
    return out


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

    # 1. Find pure-bike query clips (NO cars c/c+ at all in the clip if possible, or none on same traj)
    bike_cands: List[Tuple[int, int, int]] = []  # (priority, clip_idx, m)
    car_cands_by_m: Dict[int, List[int]] = {m: [] for m in range(12)}

    for idx, vp in enumerate(ds.videos_path):
        agents = np.asarray(vp["label"]["agents"], dtype=np.float32)
        total_cars = int(agents[0:24].sum())
        total_act = int(agents.sum())
        for m in range(12):
            if agents[24 + m] > 0.5 and agents[m] < 0.5 and agents[12 + m] < 0.5:
                # Higher priority if known clean foreground (#150, #677) or zero cars in entire clip
                prio = 0
                if idx in (150, 677):
                    prio += 100
                if total_cars == 0:
                    prio += 50
                if total_act <= 2:
                    prio += 10
                bike_cands.append((prio, idx, m))
            if agents[m] > 0.5 and agents[24 + m] < 0.5 and agents[36 + m] < 0.5 and len(car_cands_by_m[m]) < 6:
                car_cands_by_m[m].append(idx)

    bike_cands.sort(key=lambda t: (-t[0], t[1]))
    top_bikes = bike_cands[:15]
    needed_indices = sorted(
        {b_idx for _, b_idx, _ in top_bikes}
        | {c_idx for _, _, m in top_bikes for c_idx in car_cands_by_m[m]}
    )
    print(f"Evaluating {len(needed_indices)} targeted clips (top bikes: {[(i, TRAJ_NAMES_12[m]) for _, i, m in top_bikes[:6]]})...")
    cache = extract_slots_for_indices(ds, baseline, causal_v2, device, needed_indices)

    best_score = -1e9
    best_cfg = None
    for prio, b_idx, m in top_bikes:
        db = cache[b_idx]
        mot_vol = db["caus_attn"][:, m]
        active_frames = int((mot_vol.max(axis=(1, 2)) > 0.30).sum())
        p_caus_b = float(db["caus_probs_64"][24 + m])
        p_base_b = float(db["base_probs_64"][24 + m])
        if p_caus_b < 0.70:
            continue

        for c_idx in car_cands_by_m[m]:
            dc = cache[c_idx]
            if float(dc["caus_probs_64"][m]) < 0.85:
                continue
            v_car_b = dc["b_slots"][m]
            v_car_c = dc["c_slots"][m]

            sims_b = _cos_sim_matrix(v_car_b, db["b_slots"])
            s_best_b = int(np.argmax(sims_b))
            cos_b = float(sims_b[s_best_b])
            b_matched_traj = (s_best_b % 12) if s_best_b < 48 else -1

            sims_c = _cos_sim_matrix(v_car_c, db["c_slots"])
            s_best_c = int(np.argmax(sims_c))
            cos_c = float(sims_c[s_best_c])

            if s_best_c == m and b_matched_traj != m:
                sorted_c = np.sort(sims_c)
                margin_c = float(sorted_c[-1] - sorted_c[-2])
                sc = prio * 0.05 + margin_c * 2.0 + cos_c + 0.08 * active_frames + (p_caus_b - p_base_b)
                if sc > best_score:
                    best_score = sc
                    best_cfg = (m, c_idx, b_idx, s_best_b, s_best_c, cos_b, cos_c)

    if best_cfg is None:
        raise RuntimeError("No valid 1-shot pair found in top candidates.")

    m, c_idx, b_idx, s_b, s_c, cos_b, cos_c = best_cfg
    out_path = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories\oneshot_1_car_to_bike_matching.png")
    plot_oneshot_1_matching(out_path, m, c_idx, b_idx, s_b, s_c, cos_b, cos_c, cache[c_idx], cache[b_idx])
    print(
        f"Updated {out_path} | traj={TRAJ_NAMES_12[m]}, car=#{c_idx}, bike=#{b_idx} "
        f"(agents_sum={int(ds.videos_path[b_idx]['label']['agents'].count(1))}), "
        f"base_slot={s_b} (cos={cos_b:.3f}), caus_slot={s_c} (cos={cos_c:.3f})"
    )


if __name__ == "__main__":
    main()
