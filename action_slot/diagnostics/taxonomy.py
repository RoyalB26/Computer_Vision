"""TACO-64 taxonomy, topology classification, and slot-to-class mappings."""
from __future__ import annotations

from typing import Dict, List, Tuple

from action_slot.metrics.taco_labels import TACO_ACTOR_LABELS

# =============================================================================
# 1. TACO TAXONOMY, TOPOLOGY & SLOT-TO-CLASS MAPPINGS
# =============================================================================

TACO_64_LABELS: List[str] = list(TACO_ACTOR_LABELS[:64])

# Canonical TACO 4 ego-vehicle action classes (Paper Fig. 8 & Appendix A)
TACO_EGO_4_LABELS: List[str] = [
    "Z1-Z1:E (Wait/Slow)",
    "Z1-Z2:E (Right)",
    "Z1-Z3:E (Straight)",
    "Z1-Z4:E (Left)",
]

# Road-user groups matching Paper Table 2 (note: codebase uses 'b'/'b+' for two-wheeler 'K'/'K+')
ROAD_USER_GROUPS: Dict[str, List[int]] = {
    "c": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("c:")],
    "c+": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("c+:")],
    "b": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("b:")],
    "b+": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("b+:")],
    "p": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("p:")],
    "p+": [i for i, n in enumerate(TACO_64_LABELS) if n.startswith("p+:")],
}

# Paired 32-slot mapping used by ReduceAllocatedHead (single_cls_idx, group_cls_idx, slot_name, group_key)
REDUCED_SLOT_PAIRS: List[Tuple[int, int, str, str]] = (
    [(i, i + 12, f"c/c+:{TACO_64_LABELS[i].split(':')[1]}", "car") for i in range(12)]
    + [(24 + i, 36 + i, f"b/b+:{TACO_64_LABELS[24 + i].split(':')[1]}", "bike") for i in range(12)]
    + [(48 + i, 56 + i, f"p/p+:{TACO_64_LABELS[48 + i].split(':')[1]}", "ped") for i in range(8)]
)


def _build_reverse_direction_map() -> Dict[int, int]:
    """Map each TACO class (e.g. 'c:z1-z2') to its exact opposite trajectory ('c:z2-z1')."""
    name_to_idx = {n: i for i, n in enumerate(TACO_64_LABELS)}
    rev_map: Dict[int, int] = {}
    for i, name in enumerate(TACO_64_LABELS):
        prefix, traj = name.split(":")
        src, dst = traj.split("-")
        rev_name = f"{prefix}:{dst}-{src}"
        if rev_name in name_to_idx:
            rev_map[i] = name_to_idx[rev_name]
    return rev_map


REVERSE_DIR_MAP: Dict[int, int] = _build_reverse_direction_map()


def _classify_topology(class_name: str) -> Tuple[str, str]:
    """Return (origin_zone_bucket, maneuver_bucket) for a TACO atomic activity class."""
    prefix, traj = class_name.split(":")
    src, dst = traj.split("-")

    # Distance / Origin zone relative to ego vehicle at Z1
    if src in ("z1", "c1", "c4"):
        origin = "near_ego"
    elif src in ("z3", "c2", "c3"):
        origin = "far_opposite"
    else:
        origin = "lateral"

    # Maneuver type in right-hand traffic intersection
    if prefix in ("p", "p+"):
        maneuver = "crosswalk"
    elif traj in ("z1-z3", "z3-z1", "z2-z4", "z4-z2"):
        maneuver = "straight"
    elif traj in ("z1-z2", "z2-z3", "z3-z4", "z4-z1"):
        maneuver = "right_turn"
    else:
        maneuver = "left_turn"
    return origin, maneuver


COMPONENT_ORDER: List[str] = [
    "backbone.block0 (Stem //2)",
    "backbone.block1 (ResStage1 //4)",
    "backbone.block2 (ResStage2 //8)",
    "backbone.block3 (ResStage3 //16)",
    "backbone.block4 (ResStage4 //32)",
    "proj.conv3d (192->256)",
    "proj.conv3d_ego (192->128)",
    "slot.pe_3d (SoftPosEmbed3D)",
    "slot.token_mlp (FC1->FC2)",
    "slot.keys (to_k)",
    "slot.values (to_v)",
    "slot.slots_pre_ffn (Attn Out)",
    "slot.slots_post_ffn (FFN Out)",
    "head.actor (Logits)",
    "head.ego (Logits)",
]


