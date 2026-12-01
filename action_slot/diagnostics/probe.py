"""Model checkpoint loader and forward-hook component probe for ActionSlotModel."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from action_slot.model import ActionSlotModel

# =============================================================================
# 2. MODEL LOADING & COMPONENT PROBE
# =============================================================================

def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
    else:
        sd = ckpt
    if hasattr(sd, "state_dict"):
        sd = sd.state_dict()
    if not isinstance(sd, dict):
        raise ValueError("Unsupported checkpoint format; expected state_dict mapping.")
    # Strip DDP / Accelerate 'module.' prefix if present
    cleaned = {}
    for k, v in sd.items():
        if k.startswith("module."):
            cleaned[k[7:]] = v
        else:
            cleaned[k] = v
    return cleaned


def load_action_slot_model(
    weights_path: Optional[str],
    device: torch.device,
    model_cfg: Optional[Dict[str, Any]] = None,
    seq_len: int = 16,
) -> Tuple[ActionSlotModel, bool, bool]:
    """Instantiate ActionSlotModel (supporting 32-slot ReduceAllocatedHead and 64-slot Allocated_Head)
    and optionally load checkpoint weights.

    Returns:
        (model, is_reduced_head, has_bg_slot)
    """
    cfg = dict(model_cfg or {})
    sd: Optional[Dict[str, torch.Tensor]] = None

    if weights_path and weights_path.lower() != "none":
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        sd = _extract_state_dict(ckpt)

        # Auto-infer architecture dimensions from state_dict when available
        if "slot_attention.slots_eps" in sd:
            total_slots = int(sd["slot_attention.slots_eps"].shape[1])
            cfg["slot_dim"] = int(sd["slot_attention.slots_eps"].shape[2])
            if total_slots in (33, 65):
                cfg["num_slots"] = total_slots - 1
                cfg["bg_slot"] = True
            else:
                cfg["num_slots"] = total_slots
                cfg["bg_slot"] = False
        if "conv3d_ego.2.weight" in sd:
            cfg["ego_c"] = int(sd["conv3d_ego.2.weight"].shape[0])
        if "head.fc_ego.1.weight" in sd:
            cfg["num_ego_class"] = int(sd["head.fc_ego.1.weight"].shape[0])

    num_ego_class = int(cfg.get("num_ego_class", 4))
    num_actor_class = int(cfg.get("num_actor_class", 64))
    num_slots = int(cfg.get("num_slots", 32))
    slot_dim = int(cfg.get("slot_dim", 256))
    ego_c = int(cfg.get("ego_c", 128))
    bg_slot = bool(cfg.get("bg_slot", True))
    res3d = tuple(cfg.get("resolution3d", (seq_len, 8, 24)))
    dropout = float(cfg.get("dropout", 0.5))

    use_pretrained_bb = (sd is None) and bool(cfg.get("pretrained_backbone", True))
    model = ActionSlotModel(
        num_ego_class=num_ego_class,
        num_actor_class=num_actor_class,
        num_slots=num_slots,
        slot_dim=slot_dim,
        ego_c=ego_c,
        bg_slot=bg_slot,
        resolution3d=res3d,
        dropout=dropout,
        pretrained_backbone=use_pretrained_bb,
        pretrained_backbone_path=cfg.get("pretrained_backbone_path", None),
        finetune_last_n_stages=cfg.get("finetune_last_n_stages", 2),
    )

    # Detect if checkpoint uses 64-slot Allocated_Head (1 logit per slot) instead of ReduceAllocatedHead (3 logits)
    is_reduced_head = True
    if sd is not None and "head.fc_actor.0.1.weight" in sd:
        head_out_dim = int(sd["head.fc_actor.0.1.weight"].shape[0])
        if head_out_dim == 1 and num_slots == num_actor_class:
            is_reduced_head = False
            model.head = Allocated_Head(
                in_channel=slot_dim,
                num_ego_classes=num_ego_class,
                num_actor_classes=num_actor_class,
                ego_channel=ego_c,
            )

    if sd is not None:
        # Filter shape-mismatched keys gracefully (e.g. if evaluating partial/experimental checkpoints)
        model_sd = model.state_dict()
        compat_sd = {}
        shape_mismatch = []
        for k, v in sd.items():
            if k in model_sd:
                if model_sd[k].shape == v.shape:
                    compat_sd[k] = v
                else:
                    shape_mismatch.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
        missing, unexpected = model.load_state_dict(compat_sd, strict=False)
        print(
            f"[Load] ActionSlotModel ({'ReduceAllocatedHead 32x3' if is_reduced_head else 'Allocated_Head 64x1'}, "
            f"slots={num_slots}{'+BG' if bg_slot else ''}) from {weights_path}\n"
            f"       loaded={len(compat_sd)}, missing={len(missing)}, unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)}"
        )
        if shape_mismatch:
            print(f"  [Warn] Shape mismatches (first 5): {shape_mismatch[:5]}")
    else:
        print(
            f"[Init] ActionSlotModel ({'ReduceAllocatedHead 32x3' if is_reduced_head else 'Allocated_Head 64x1'}, "
            f"slots={num_slots}{'+BG' if bg_slot else ''}) without checkpoint (pretrained_backbone={use_pretrained_bb})"
        )

    return model.to(device).eval(), is_reduced_head, bg_slot


class ActionSlotComponentProbe:
    """Attaches forward hooks across X3D Backbone, Projection/Ego, SlotAttention internals, and Heads."""

    def __init__(self, model: ActionSlotModel):
        self.model = model
        self.features: Dict[str, torch.Tensor] = {}
        self.sa_cache: Dict[str, torch.Tensor] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _make_out_hook(self, name: str, store: Optional[Dict[str, torch.Tensor]] = None):
        target_dict = self.features if store is None else store

        def hook(_mod, _inp, out):
            if isinstance(out, (tuple, list)):
                out = out[0]
            target_dict[name] = out.detach()
        return hook

    def _register_hooks(self):
        # 1. X3D-M backbone blocks (0..4)
        bb_names = [
            "backbone.block0 (Stem //2)",
            "backbone.block1 (ResStage1 //4)",
            "backbone.block2 (ResStage2 //8)",
            "backbone.block3 (ResStage3 //16)",
            "backbone.block4 (ResStage4 //32)",
        ]
        for idx, blk in enumerate(self.model.backbone.blocks):
            if idx < len(bb_names):
                self.handles.append(blk.register_forward_hook(self._make_out_hook(bb_names[idx])))

        # 2. Spatiotemporal projection & Ego branch
        self.handles.append(self.model.conv3d.register_forward_hook(self._make_out_hook("proj.conv3d (192->256)")))
        if getattr(self.model, "conv3d_obj", None) is not None:
            self.handles.append(self.model.conv3d_obj.register_forward_hook(self._make_out_hook("conv3d_obj", self.sa_cache)))
        if self.model.conv3d_ego is not None:
            self.handles.append(self.model.conv3d_ego.register_forward_hook(self._make_out_hook("proj.conv3d_ego (192->128)")))
        if self.model.pool_ego is not None:
            self.handles.append(self.model.pool_ego.register_forward_hook(self._make_out_hook("ego_pooled", self.sa_cache)))

        # 3. Slot Attention internals
        sa = self.model.slot_attention

        def _pe_hook(_mod, inp, out):
            self.sa_cache["pe_in"] = inp[0].detach()
            self.sa_cache["pe_out"] = out.detach()
            self.features["slot.pe_3d (SoftPosEmbed3D)"] = out.detach().permute(0, 4, 1, 2, 3)

        self.handles.append(sa.pe.register_forward_hook(_pe_hook))

        def _token_mlp_hook(_mod, _inp, out):
            self.sa_cache["token_mlp"] = out.detach()
            self.features["slot.token_mlp (FC1->FC2)"] = out.detach()

        self.handles.append(sa.FC2.register_forward_hook(_token_mlp_hook))
        self.handles.append(sa.to_k.register_forward_hook(self._make_out_hook("k", self.sa_cache)))
        self.handles.append(sa.to_v.register_forward_hook(self._make_out_hook("v", self.sa_cache)))
        self.handles.append(sa.to_q.register_forward_hook(self._make_out_hook("q", self.sa_cache)))

        def _pre_ffn_hook(_mod, inp, _out):
            self.sa_cache["slots_pre_ffn"] = inp[0].detach()
            self.features["slot.slots_pre_ffn (Attn Out)"] = inp[0].detach()

        self.handles.append(sa.norm_pre_ff.register_forward_hook(_pre_ffn_hook))
        self.handles.append(sa.fc2.register_forward_hook(self._make_out_hook("ffn_delta", self.sa_cache)))

        def _sa_out_hook(_mod, _inp, out):
            slots_out, attn_ori = out
            self.sa_cache["slots_post_ffn"] = slots_out.detach()
            self.sa_cache["attn_ori_raw"] = attn_ori.detach()
            self.features["slot.slots_post_ffn (FFN Out)"] = slots_out.detach()

        self.handles.append(sa.register_forward_hook(_sa_out_hook))

        # 4. Classification Head
        def _head_hook(_mod, _inp, out):
            pred_ego, pred_actor = out[:2]
            if pred_actor is not None:
                self.features["head.actor (Logits)"] = pred_actor.detach()
                self.sa_cache["pred_actor_raw"] = pred_actor.detach()
            if pred_ego is not None:
                self.features["head.ego (Logits)"] = pred_ego.detach()
                self.sa_cache["pred_ego_raw"] = pred_ego.detach()

        self.handles.append(self.model.head.register_forward_hook(_head_hook))

    def clear(self):
        self.features.clear()
        self.sa_cache.clear()

    def remove(self):
        for hd in self.handles:
            hd.remove()
        self.handles.clear()


