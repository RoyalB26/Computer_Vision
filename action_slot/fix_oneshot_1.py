"""Generate oneshot_1_car_to_bike_matching.png on verified foreground Car (#80) -> Bike (#150) pair."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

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

    m, c_idx, b_idx = 3, 80, 150
    cache = extract_slots_for_indices(ds, baseline, causal_v2, device, [c_idx, b_idx])
    dc, db = cache[c_idx], cache[b_idx]

    sims_b = _cos_sim_matrix(dc["b_slots"][m], db["b_slots"])
    s_b = int(np.argmax(sims_b))
    cos_b = float(sims_b[s_b])

    sims_c = _cos_sim_matrix(dc["c_slots"][m], db["c_slots"])
    s_c = int(np.argmax(sims_c))
    cos_c = float(sims_c[s_c])

    out_path = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories\oneshot_1_car_to_bike_matching.png")
    plot_oneshot_1_matching(out_path, m, c_idx, b_idx, s_b, s_c, cos_b, cos_c, dc, db)
    print(
        f"Updated {out_path} | traj={TRAJ_NAMES_12[m]}, car=#{c_idx}, bike=#{b_idx}, "
        f"base_slot={s_b} (cos={cos_b:.3f}), caus_slot={s_c} (cos={cos_c:.3f})"
    )


if __name__ == "__main__":
    main()
