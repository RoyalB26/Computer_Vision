from __future__ import annotations

import os
import sys
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Set, Tuple

import numpy as np

# Add project root to sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from action_slot.diagnostics.taxonomy import TACO_64_LABELS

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

    # 1. Cross-binding set X_i: (o1 -> d2), (o2 -> d1) within same object type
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

    # 2. Origin-matched control set C_i: same src, dst not in any GT dst for that prefix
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

    # 3. Type-swap set S_i: swap object prefix while keeping GT direction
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


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    arr_binary = np.zeros((3, 64), dtype=np.int64)
    arr_binary[0, [0, 1, 5]] = 1
    arr_binary[1, [0]] = 1  # single-activity clip (tests empty cross-binding / type-swap)
    arr_binary[2, [0, 24]] = 1  # car + bike (tests type_swap_fa)
    score = rng.random((3, 64))
    score[:, 3] = 0.6
    score[:, 6] = 0.3
    print(compute_taco_cross_error_metrics(scores_64=score, targets_64=arr_binary))
