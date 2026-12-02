"""Strict Zero-Shot Car-Only -> Bike Motion Transfer Experiment.

Trains Causal v2 (ActionSlotModel with use_factorized_motion=True) from scratch
(Kinetics-pretrained X3D-M backbone; fresh SlotAttention, ContextDeconfounder, MotionHead)
using ONLY pure-Car training clips (zero Bike pixels seen) and ONLY Motion +
Grounding + Ego + Causal Deconfounding losses (no loss_actor, no loss_obj_cond).
Evaluates Motion mAP@12 on Pure-Car Val vs. Strict Zero-Shot Pure-Bike Val.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(r"D:\Study\Projects\Computer_Vision")
ACTION_SLOT_DIR = PROJECT_ROOT / "action_slot"
for p in (str(PROJECT_ROOT), str(ACTION_SLOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from action_slot.dataset import ACTION_SLOT_LMDBDataset
from action_slot.diagnostics.taxonomy import TACO_64_LABELS
from action_slot.extract_visual_stories import C_BLUE, C_CAUS, C_ORANGE, TRAJ_NAMES_12, _overlay_heatmap
from action_slot.model import ActionSlotModel
from action_slot.transform import Action_Slot_Transform


def collate_taco(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Collate only the tensors needed for training/evaluation."""
    return {
        "inputs": torch.stack([b["inputs"] for b in batch], dim=0),
        "actor": torch.stack([b["targets"]["actor"].float() for b in batch], dim=0),
        "ego": torch.stack([b["targets"]["ego"].long() for b in batch], dim=0),
        "bg_seg": torch.stack([b["targets"]["bg_seg"].float() for b in batch], dim=0),
    }


def filter_pure_splits(ds: ACTION_SLOT_LMDBDataset) -> Tuple[List[int], List[int]]:
    """Return (pure_car_indices, pure_bike_indices) from ds.videos_path metadata."""
    pure_car, pure_bike = [], []
    for idx, vp in enumerate(ds.videos_path):
        agents = np.asarray(vp["label"]["agents"], dtype=np.float32)
        has_car = agents[0:24].sum() > 0.5
        has_bike = agents[24:48].sum() > 0.5
        if has_car and not has_bike:
            pure_car.append(idx)
        elif has_bike and not has_car:
            pure_bike.append(idx)
    return pure_car, pure_bike


class StrictMotionCausalLoss(nn.Module):
    """Pure 12-vehicle-motion + Slot grounding + Ego + Causal Deconfound loss (no object-type labels)."""

    def __init__(self, pos_weight_val: float = 4.0) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.ones(12) * pos_weight_val)
        self.ego_ce = nn.CrossEntropyLoss()

    def forward(
        self,
        pred: Dict[str, Any],
        actor: torch.Tensor,
        ego: torch.Tensor,
        bg_seg: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        aux = pred["factorized_aux"]
        bsz = actor.shape[0]

        # 12 vehicle trajectories: collapse [c, c+, b, b+] -> binary presence (B, 12)
        y_veh = actor[:, 0:48].reshape(bsz, 4, 12).transpose(1, 2).float()
        y_mot_veh = (y_veh.max(dim=-1).values > 0.5).float()  # (B, 12)

        with torch.amp.autocast("cuda", enabled=False):
            mot_logits = aux["motion_logits"][:, :12].float()
            loss_motion = F.binary_cross_entropy_with_logits(
                mot_logits, y_mot_veh, pos_weight=self.pos_weight.to(mot_logits.device)
            )

            loss_ego = 0.5 * self.ego_ce(pred["ego"].float(), ego)

            # Slot attention grounding (upsample 8x24 -> 32x96)
            attn = pred["attn"].float()  # (B, 16, 21, 8, 24)
            b, l, n, h, w = attn.shape
            attn_up = F.interpolate(attn.reshape(-1, 1, h, w), size=(32, 96), mode="bilinear", align_corners=False)
            attn_up = attn_up.reshape(b, l, n, 32, 96)

            veh_attn = attn_up[:, :, :12].clamp(1e-6, 1.0 - 1e-6)  # (B, 16, 12, 32, 96)
            absent_mask = (y_mot_veh < 0.5).view(b, 1, 12, 1, 1).expand(b, l, 12, 32, 96)
            if absent_mask.any():
                loss_attn = F.binary_cross_entropy(veh_attn[absent_mask], torch.zeros_like(veh_attn[absent_mask]))
            else:
                loss_attn = veh_attn.sum() * 0.0

            bg_attn = attn_up[:, ::4, 20].clamp(1e-6, 1.0 - 1e-6)  # (B, 4, 32, 96)
            bg_target = bg_seg.float().reshape(b, 4, 32, 96).clamp(0.0, 1.0)
            loss_bg_attn = 0.5 * F.binary_cross_entropy(bg_attn, bg_target)

            # Causal Deconfounding regularizers
            bg_cf = aux["bg_cf_logits"][:, :12].float()
            loss_cf = 0.1 * F.binary_cross_entropy_with_logits(bg_cf, torch.zeros_like(bg_cf))

            mot_deconf = aux["motion_slots_deconf"][:, :12].float()
            s_bg_det = aux["s_bg_detached"].float().unsqueeze(1)
            loss_orth = 0.1 * F.cosine_similarity(mot_deconf, s_bg_det, dim=-1).pow(2).mean()

            p_mot = torch.sigmoid(mot_logits)
            neg_mot = y_mot_veh < 0.5
            loss_ego_var = p_mot.sum() * 0.0
            if bsz >= 2:
                diff_ego = ego.unsqueeze(1) != ego.unsqueeze(0)
                upper = torch.triu(torch.ones((bsz, bsz), dtype=torch.bool, device=p_mot.device), diagonal=1)
                valid = (diff_ego & upper).unsqueeze(-1) & (neg_mot.unsqueeze(1) & neg_mot.unsqueeze(0))
                if valid.any():
                    loss_ego_var = 0.2 * (p_mot.unsqueeze(1) - p_mot.unsqueeze(0)).pow(2)[valid].mean()

            total = loss_motion + loss_ego + loss_attn + loss_bg_attn + loss_cf + loss_orth + loss_ego_var

        return {
            "total": total,
            "motion": loss_motion.detach(),
            "ego": loss_ego.detach(),
            "attn": loss_attn.detach(),
            "bg_attn": loss_bg_attn.detach(),
            "cf": loss_cf.detach(),
            "orth": loss_orth.detach(),
            "ego_var": loss_ego_var.detach(),
        }


@torch.no_grad()
def evaluate_motion_map(
    model: ActionSlotModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute Motion mAP@12 and per-trajectory APs on a dataset loader."""
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x = batch["inputs"].to(device, non_blocking=True)
        actor = batch["actor"]
        bsz = actor.shape[0]
        y_veh = actor[:, 0:48].reshape(bsz, 4, 12).transpose(1, 2).float()
        y_mot = (y_veh.max(dim=-1).values > 0.5).float().numpy()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict(x)
        p_mot = torch.sigmoid(pred["factorized_aux"]["motion_logits"][:, :12].float()).cpu().numpy()
        ys.append(y_mot)
        ps.append(p_mot)

    y_all = np.concatenate(ys, axis=0)
    p_all = np.concatenate(ps, axis=0)
    per_traj = {}
    aps = []
    for m in range(12):
        sup = int(y_all[:, m].sum())
        if sup > 0:
            ap = float(average_precision_score(y_all[:, m], p_all[:, m]) * 100.0)
            aps.append(ap)
        else:
            ap = float("nan")
        per_traj[TRAJ_NAMES_12[m]] = {"ap": round(ap, 2) if not np.isnan(ap) else None, "support": sup}

    return {
        "mAP_12": round(float(np.mean(aps)), 2),
        "n_clips": int(len(y_all)),
        "per_traj": per_traj,
    }


def plot_zeroshot_metrics(out_path: Path, history: List[Dict[str, Any]], best_car: Dict[str, Any], best_bike: Dict[str, Any], best_ep: int) -> None:
    """Plot Epoch Curves + Per-Trajectory AP@12 (In-Domain Car vs Zero-Shot Bike)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300, facecolor="white")
    fig.suptitle(
        f"Strict Zero-Shot Car-Only → Bike Motion Transfer (Best Car-Val Epoch {best_ep}: Car {best_car['mAP_12']:.1f}% vs. Unseen Bike {best_bike['mAP_12']:.1f}%)",
        fontsize=13, fontweight="bold", color="#212121", y=0.98,
    )

    eps = [h["epoch"] for h in history]
    car_maps = [h["car_mAP_12"] for h in history]
    bike_maps = [h["bike_mAP_12"] for h in history]

    ax0 = axes[0]
    ax0.plot(eps, car_maps, marker="o", linewidth=2.4, color=C_BLUE, label="In-Domain Pure-Car Val (n=497)")
    ax0.plot(eps, bike_maps, marker="^", linewidth=2.4, color=C_CAUS, label="Zero-Shot Pure-Bike Val (n=319, Unseen!)")
    for e, cm, bm in zip(eps, car_maps, bike_maps):
        ax0.text(e, cm + 1.5, f"{cm:.1f}", ha="center", fontsize=8, color=C_BLUE, fontweight="bold")
        ax0.text(e, bm - 3.8, f"{bm:.1f}", ha="center", fontsize=8, color=C_CAUS, fontweight="bold")
    ax0.set_ylim(0, 102)
    ax0.set_xlabel("Training Epoch (Pure-Car Clips Only)", fontsize=9.5, fontweight="bold")
    ax0.set_ylabel("Motion mAP@12 (%)", fontsize=9.5, fontweight="bold")
    ax0.set_title("Learning Curve: Motion Transfer Without Ever Seeing Bikes", fontsize=10.5, fontweight="bold")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = axes[1]
    x = np.arange(12)
    w = 0.36
    c_aps = [best_car["per_traj"][t]["ap"] or 0.0 for t in TRAJ_NAMES_12]
    b_aps = [best_bike["per_traj"][t]["ap"] or 0.0 for t in TRAJ_NAMES_12]
    ax1.bar(x - w / 2, c_aps, width=w, color=C_BLUE, label=f"Pure-Car Val (Mean {best_car['mAP_12']:.1f}%)")
    ax1.bar(x + w / 2, b_aps, width=w, color=C_CAUS, label=f"Zero-Shot Bike Val (Mean {best_bike['mAP_12']:.1f}%)")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(TRAJ_NAMES_12, rotation=40, ha="right", fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("AP@12 (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Per-Trajectory Breakdown at Best Car-Val Checkpoint", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.subplots_adjust(top=0.84, bottom=0.16, wspace=0.22)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


@torch.no_grad()
def plot_zeroshot_bike_16frame(
    out_path: Path,
    model: ActionSlotModel,
    val_ds: ACTION_SLOT_LMDBDataset,
    pure_bike_indices: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Select a clean Pure-Bike val clip with strong tracking and plot all 16 frames."""
    model.eval()
    best_sc = -1e9
    best_info = None

    for idx in pure_bike_indices[:120]:
        s = val_ds[idx]
        actor = s["targets"]["actor"].numpy()
        bike_m_list = [m for m in range(12) if actor[24 + m] > 0.5]
        if not bike_m_list:
            continue
        x = s["inputs"].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict(x)
        p_mot = torch.sigmoid(pred["factorized_aux"]["motion_logits"][0, :12].float()).cpu().numpy()
        attn = pred["attn"][0].float().cpu().numpy()  # (16, 21, 8, 24)

        for m in bike_m_list:
            pm = float(p_mot[m])
            if pm < 0.70:
                continue
            vol = attn[:, m]
            peaks = vol.max(axis=(1, 2))
            active_f = int((peaks > 0.25).sum())
            # Prefer clips with single bike class active and clear moving hotspot
            sc = pm * 2.0 + 0.12 * active_f + float(peaks.mean()) + (0.4 if actor.sum() <= 2 else 0.0)
            if sc > best_sc:
                best_sc = sc
                rgb = s["inputs"].float().div(255.0).permute(0, 2, 3, 1).numpy()
                best_info = (idx, m, pm, vol, rgb)

    if best_info is None:
        raise RuntimeError("Could not find a high-confidence pure-Bike clip for visualization.")

    clip_idx, m, pm, vol, rgb = best_info
    traj_name = TRAJ_NAMES_12[m]
    vmax = max(float(vol.max()), 0.25)

    fig = plt.figure(figsize=(16.5, 4.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 8, wspace=0.04, hspace=0.08, top=0.82, bottom=0.08, left=0.02, right=0.98)
    fig.suptitle(
        f"Strict Zero-Shot Tracking on Unseen Pure-Bike Clip #{clip_idx} (Trained ONLY on Cars!): "
        f"Motion Slot #{m} ({traj_name}) | P(M={traj_name}) = {pm:.2f}",
        fontsize=12.5, fontweight="bold", color=C_CAUS, y=0.95,
    )

    for t in range(16):
        r, c = divmod(t, 8)
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(_overlay_heatmap(rgb[t], vol[t], cmap="jet", alpha=0.58, vmax=vmax))
        ax.text(
            0.04, 0.92, f"t={t+1}",
            transform=ax.transAxes, fontsize=7.8, fontweight="bold", color="white", va="top",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=C_CAUS, edgecolor="none", alpha=0.85),
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.text(
        0.5, 0.02,
        f"Model trained from scratch on 1,065 Pure-Car clips with Motion-only supervision — zero Bike clips & zero object-class labels used.",
        ha="center", fontsize=9.5, color="#424242", style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return {"clip_idx": int(clip_idx), "traj_name": traj_name, "prob_motion": round(pm, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Zero-Shot Car-Only -> Bike experiment.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-interval", type=int, default=3)
    parser.add_argument("--out-dir", default=r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\zeroshot_car_only")
    args = parser.parse_args()

    os.chdir(str(PROJECT_ROOT))
    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ACTION_SLOT_LMDBDataset(
        data_root=[r"D:\apps\Datasets\TACO\data"],
        split="train",
        sequence_len=16,
        seed=42,
        pipeline=[Action_Slot_Transform(is_train=False)],
    )
    val_ds = ACTION_SLOT_LMDBDataset(
        data_root=[r"D:\apps\Datasets\TACO\data"],
        split="val",
        sequence_len=16,
        seed=42,
        pipeline=[Action_Slot_Transform(is_train=False)],
    )

    car_train_idx, _ = filter_pure_splits(train_ds)
    car_val_idx, bike_val_idx = filter_pure_splits(val_ds)
    print(
        f"[Strict Splits] Pure-Car Train: {len(car_train_idx)} | Pure-Car Val: {len(car_val_idx)} | "
        f"Pure-Bike Zero-Shot Val: {len(bike_val_idx)}",
        flush=True,
    )

    train_loader = DataLoader(
        Subset(train_ds, car_train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_taco,
    )
    car_val_loader = DataLoader(
        Subset(val_ds, car_val_idx),
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_taco,
    )
    bike_val_loader = DataLoader(
        Subset(val_ds, bike_val_idx),
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_taco,
    )

    model = ActionSlotModel(
        num_ego_class=4,
        num_actor_class=64,
        num_slots=20,
        slot_dim=256,
        ego_c=128,
        bg_slot=True,
        dropout=0.5,
        factorized_dropout=0.5,
        unfreeze_all=True,
        pretrained_backbone=True,
        use_factorized_motion=True,
        use_gpu_augment=True,
        shared_motion_head=False,
        use_world_tube_geom=False,
        factorized_obj_head=False,
    ).to(device)
    model.init_weights()

    criterion = StrictMotionCausalLoss(pos_weight_val=4.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.07)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    history: List[Dict[str, Any]] = []
    best_car_map = -1.0
    best_ep = 0
    best_car_res: Dict[str, Any] = {}
    best_bike_res: Dict[str, Any] = {}
    best_ckpt = out_dir / "best_car_only.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"total": 0.0, "motion": 0.0, "attn": 0.0, "bg_attn": 0.0, "ego": 0.0}
        steps = len(train_loader)

        for step, batch in enumerate(train_loader, start=1):
            x = batch["inputs"].to(device, non_blocking=True)
            actor = batch["actor"].to(device, non_blocking=True)
            ego = batch["ego"].to(device, non_blocking=True)
            bg_seg = batch["bg_seg"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model._encode_predictions(x)
                losses = criterion(pred, actor, ego, bg_seg)
                loss_scaled = losses["total"] / args.accum

            loss_scaled.backward()
            if (step % args.accum == 0) or (step == steps):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for k in running:
                running[k] += float(losses[k].item())

        scheduler.step()
        avg_loss = {k: round(v / steps, 4) for k, v in running.items()}
        dt = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{args.epochs}] ({dt:.1f}s) | lr={optimizer.param_groups[0]['lr']:.5f} | "
            f"loss={avg_loss['total']:.4f} (mot={avg_loss['motion']:.4f}, attn={avg_loss['attn']:.4f}, bg={avg_loss['bg_attn']:.4f})",
            flush=True,
        )

        if (epoch % args.eval_interval == 0) or (epoch == args.epochs):
            car_res = evaluate_motion_map(model, car_val_loader, device)
            bike_res = evaluate_motion_map(model, bike_val_loader, device)
            history.append({
                "epoch": epoch,
                "train_loss": avg_loss,
                "car_mAP_12": car_res["mAP_12"],
                "bike_mAP_12": bike_res["mAP_12"],
            })
            print(
                f"  -> [Eval Ep {epoch}] Pure-Car Val mAP@12: {car_res['mAP_12']:.2f}% | "
                f"Strict Zero-Shot Pure-Bike Val mAP@12: {bike_res['mAP_12']:.2f}%",
                flush=True,
            )
            # Select strictly by In-Domain Pure-Car Val mAP@12 (no peeking at Bike!)
            if car_res["mAP_12"] > best_car_map:
                best_car_map = car_res["mAP_12"]
                best_ep = epoch
                best_car_res = car_res
                best_bike_res = bike_res
                torch.save({"epoch": epoch, "state_dict": model.state_dict()}, best_ckpt)

    # Load best Car-only checkpoint for final visual proof
    ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    p_metrics = out_dir / "zeroshot_1_metrics.png"
    plot_zeroshot_metrics(p_metrics, history, best_car_res, best_bike_res, best_ep)
    p_16f = out_dir / "zeroshot_2_bike_16frame.png"
    vis_info = plot_zeroshot_bike_16frame(p_16f, model, val_ds, bike_val_idx, device)

    results = {
        "splits": {
            "pure_car_train": len(car_train_idx),
            "pure_car_val": len(car_val_idx),
            "pure_bike_val_zeroshot": len(bike_val_idx),
        },
        "best_car_val_epoch": best_ep,
        "best_pure_car_val": best_car_res,
        "strict_zeroshot_pure_bike_val": best_bike_res,
        "history": history,
        "vis_bike_16frame": vis_info,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE! Best Ep={best_ep} | Pure-Car={best_car_res['mAP_12']:.2f}% | Zero-Shot Pure-Bike={best_bike_res['mAP_12']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
