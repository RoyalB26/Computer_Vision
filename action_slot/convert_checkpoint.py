"""Convert original Action-Slot checkpoints to the refactored ActionSlotModel state_dict format."""

import argparse
from collections import OrderedDict
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from loss import ActionSlotLoss
from action_slot.model import ActionSlotModel


def _load_raw_state_dict(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    """Load checkpoint file on CPU and extract its state_dict mapping."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)}")


def convert_state_dict(
    raw_sd: Dict[str, torch.Tensor],
    num_actor_class: int = 64,
    num_slots: int = 64,
    bce_pos_weight: float = 10.0,
) -> Tuple[OrderedDict, Optional[torch.Tensor], Dict[str, Any]]:
    """Remap keys and buffers from an original Action-Slot checkpoint to ActionSlotModel.

    Args:
        raw_sd: State dictionary loaded from the original Action-Slot checkpoint.
        num_actor_class: Number of actor classes configured in the refactored model.
        num_slots: Number of foreground slots configured in the refactored model.
        bce_pos_weight: Positive class weight used by ActionSlotLoss.

    Returns:
        Tuple of (converted state_dict, original slot buffer tensor if present, conversion stats).
    """
    converted_sd: OrderedDict = OrderedDict()
    orig_slots: Optional[torch.Tensor] = None
    remapped_backbone_keys = 0

    for key, value in raw_sd.items():
        clean_key = key[7:] if key.startswith("module.") else key

        if clean_key == "slot_attention.slots":
            orig_slots = value.detach().cpu()
            continue

        if clean_key.startswith("resnet."):
            new_key = "backbone.blocks." + clean_key[len("resnet."):]
            remapped_backbone_keys += 1
        else:
            new_key = clean_key

        converted_sd[new_key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value

    if orig_slots is not None:
        dim = orig_slots.shape[-1]
        # Set mu=0 and sigma=1 so (mu + sigma * slots_eps) reproduces orig_slots identically
        converted_sd["slot_attention.slots_mu"] = torch.zeros((1, 1, dim), dtype=orig_slots.dtype)
        converted_sd["slot_attention.slots_sigma"] = torch.ones((1, 1, dim), dtype=orig_slots.dtype)
        converted_sd["slot_attention.slots_eps"] = orig_slots.clone()

    loss_fn = ActionSlotLoss(
        num_actor_class=num_actor_class,
        attention_res=(8, 24),
        bce_pos_weight=bce_pos_weight,
        num_slots=num_slots,
    )
    added_loss_keys = []
    for k, v in loss_fn.state_dict().items():
        full_key = f"loss_fn.{k}"
        if full_key not in converted_sd:
            converted_sd[full_key] = v.detach().cpu()
            added_loss_keys.append(full_key)

    stats = {
        "remapped_backbone_keys": remapped_backbone_keys,
        "slot_converted": orig_slots is not None,
        "slot_shape": tuple(orig_slots.shape) if orig_slots is not None else None,
        "added_loss_keys": added_loss_keys,
        "total_keys": len(converted_sd),
    }
    return converted_sd, orig_slots, stats


def verify_converted_state_dict(
    converted_sd: OrderedDict,
    orig_slots: Optional[torch.Tensor],
    num_actor_class: int,
    num_slots: int,
) -> None:
    """Instantiate ActionSlotModel and verify strict state_dict loading and exact slot equivalence."""
    if orig_slots is not None:
        dim = orig_slots.shape[-1]
        bg_slot = orig_slots.shape[1] == num_slots + 1
    else:
        dim = 256
        bg_slot = True

    model = ActionSlotModel(
        num_ego_class=4,
        num_actor_class=num_actor_class,
        num_slots=num_slots,
        slot_dim=dim,
        ego_c=128,
        bg_slot=bg_slot,
        pretrained_backbone=False,
        unfreeze_all=True,
    )
    model.load_state_dict(converted_sd, strict=True)

    if orig_slots is not None:
        reconstructed = (
            model.slot_attention.slots_mu
            + model.slot_attention.slots_sigma * model.slot_attention.slots_eps
        )
        assert torch.equal(reconstructed, orig_slots), (
            "Reconstructed slots do not exactly match original slot_attention.slots!"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert original Action-Slot checkpoint to refactored ActionSlotModel format."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to original checkpoint (.pth/.pt)")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to save converted checkpoint (default: <input_dir>/<input_stem>_converted.pth)",
    )
    parser.add_argument("--num-actor-class", type=int, default=64, help="Number of actor classes")
    parser.add_argument("--num-slots", type=int, default=64, help="Number of foreground slots")
    parser.add_argument("--bce-pos-weight", type=float, default=10.0, help="BCE positive weight")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify converted checkpoint loads into ActionSlotModel with strict=True",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {input_path}")

    output_path = (
        Path(args.output).resolve()
        if args.output
        else input_path.with_name(f"{input_path.stem}_converted.pth")
    )

    raw_sd = _load_raw_state_dict(input_path)
    converted_sd, orig_slots, stats = convert_state_dict(
        raw_sd,
        num_actor_class=args.num_actor_class,
        num_slots=args.num_slots,
        bce_pos_weight=args.bce_pos_weight,
    )

    print(f"Input checkpoint : {input_path}")
    print(f"Remapped keys    : {stats['remapped_backbone_keys']} (resnet.* -> backbone.blocks.*)")
    if stats["slot_converted"]:
        print(
            f"Slot equivalence : converted slot_attention.slots {stats['slot_shape']} -> "
            "slots_mu (0) + slots_sigma (1) * slots_eps"
        )
    else:
        print("Slot equivalence : slot_attention.slots not found in checkpoint")
    print(f"Added loss_fn    : {stats['added_loss_keys']}")
    print(f"Total state keys : {stats['total_keys']}")

    if args.verify:
        verify_converted_state_dict(
            converted_sd,
            orig_slots=orig_slots,
            num_actor_class=args.num_actor_class,
            num_slots=args.num_slots,
        )
        print("Verification     : PASSED (strict=True load_state_dict & exact slot equivalence)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": converted_sd}, output_path)
    print(f"Saved converted  : {output_path}")


if __name__ == "__main__":
    main()
