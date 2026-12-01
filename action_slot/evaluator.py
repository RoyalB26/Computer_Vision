"""Centralized ActionSlot component evaluator registered in BaseModel EVALUATORS."""
from __future__ import annotations

import csv
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from BaseModel.core import EVALUATORS, BaseComponentEvaluator
from action_slot.diagnostics.metrics import (
    _compute_pca_rgb_gpu,
    _compute_uniform_attn_ablation_logits,
    _get_slot_gt_info,
    compute_fisher_and_cos_sep,
    compute_taco_cross_error_metrics,
    compute_taco_multilabel_metrics,
    measure_multitask_gradient_conflict,
    measure_slot_attention_clip_metrics,
    measure_spatiotemporal_component_metrics,
)
from action_slot.diagnostics.probe import ActionSlotComponentProbe
from action_slot.diagnostics.taxonomy import REDUCED_SLOT_PAIRS, TACO_64_LABELS, TACO_EGO_4_LABELS
from action_slot.diagnostics.visualization import (
    _generate_action_slot_dashboard,
    _plot_component_progression,
    _plot_group_and_topology_map,
    _plot_per_class_ap_heatmap,
    _plot_slot_attention_diagnostics,
    _plot_slot_similarity_and_single_group,
    _plot_visual_spatiotemporal_inspection,
)
from action_slot.model_parts.heads import ReduceAllocatedHead


@EVALUATORS.register_module()
class ActionSlotEvaluator(BaseComponentEvaluator):
    """Component-by-component evaluator for ActionSlotModel (TACO/OATS/nuScenes).

    Implements the standard BaseComponentEvaluator lifecycle:
      setup -> register_probes -> evaluate_sample -> run_ablations
      -> summarize_metrics -> render_reports -> cleanup_probes.
    """

    def __init__(
        self,
        model: nn.Module,
        dataset: Any,
        device: torch.device,
        output_dir: str = "work_dirs/action_slot/eval_components",
        max_samples: Optional[int] = None,
        run_ablations: bool = True,
        cfg: Optional[Dict[str, Any]] = None,
        threshold: float = 0.5,
        attn_thresh: float = 0.2,
        grad_samples: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            dataset=dataset,
            device=device,
            output_dir=output_dir,
            max_samples=max_samples,
            run_ablations=run_ablations,
            cfg=cfg,
            **kwargs,
        )
        self.threshold = threshold
        self.attn_thresh = attn_thresh
        self.grad_samples = grad_samples

    def setup(self) -> None:
        """Initialize component metadata, parameter counts, and metric accumulators."""
        self.is_reduced_head = type(getattr(self.model, "head", None)).__name__ == "ReduceAllocatedHead"
        self.has_bg_slot = bool(getattr(self.model, "bg_slot", True))
        self.S_act = int(getattr(self.model, "num_slots", 32))

        sa = self.model.slot_attention
        self.comp_modules: Dict[str, Optional[nn.Module]] = {
            "backbone.block0 (Stem //2)": self.model.backbone.blocks[0],
            "backbone.block1 (ResStage1 //4)": self.model.backbone.blocks[1],
            "backbone.block2 (ResStage2 //8)": self.model.backbone.blocks[2],
            "backbone.block3 (ResStage3 //16)": self.model.backbone.blocks[3],
            "backbone.block4 (ResStage4 //32)": self.model.backbone.blocks[4],
            "conv3d (Proj 256)": self.model.conv3d,
            "pe_2d + pe_3d (PosEmbed)": getattr(self.model, "pe_3d", None),
            "slot_attention.mlp (Tokens)": getattr(sa, "mlp", None),
            "slot_attention (Final Slots)": sa,
            "head (Classifier)": self.model.head,
        }
        self.component_order = list(self.comp_modules.keys())

        def _count_params(m: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        self.p_total = _count_params(self.model) / 1e6
        self.p_backbone = _count_params(self.model.backbone) / 1e6
        self.p_slot = _count_params(self.model.slot_attention) / 1e6
        self.p_head = _count_params(self.model.head) / 1e6

        comp_metric_keys = [
            "fg_bg_contrast", "motion_energy", "motion_fg_bg_ratio",
            "spatial_decorr", "temporal_decorr", "l2_mean", "act_sparsity_pct",
        ]
        self.comp_acc: Dict[str, Dict[str, List[float]]] = {
            c: {k: [] for k in comp_metric_keys} for c in self.component_order
        }
        self.slot_acc: Dict[str, List[float]] = {}
        self.all_scores_64: List[np.ndarray] = []
        self.all_targets_64: List[np.ndarray] = []
        self.all_scores_unif_64: List[np.ndarray] = []
        self.ego_logits_list: List[np.ndarray] = []
        self.ego_targets_list: List[np.ndarray] = []
        self.ego_feats_list: List[np.ndarray] = []
        self.slot_vecs_list: List[np.ndarray] = []
        self.slot_present_list: List[np.ndarray] = []
        self.vis_sample: Optional[Dict[str, Any]] = None
        self.total_ms = 0.0
        self.processed = 0
        self.seq_len = 16

    def register_probes(self) -> None:
        """Attach forward hooks to inspect intermediate ActionSlotModel components."""
        self.probe = ActionSlotComponentProbe(self.model)

    def cleanup_probes(self) -> None:
        """Remove all registered forward hooks."""
        if hasattr(self, "probe") and self.probe is not None:
            self.probe.remove()

    def _unpack_sample(self, sample: Any):
        """Extract (video_tensor, actor_gt_64, ego_gt, bg_seg) from dataset sample."""
        if isinstance(sample, dict) and "inputs" in sample and "targets" in sample:
            x = sample["inputs"].unsqueeze(0).to(self.device)
            tgt = sample["targets"]
            actor_gt_64 = tgt["actor"].float().cpu().numpy()
            ego_gt = int(tgt["ego"].item()) if torch.is_tensor(tgt["ego"]) else int(tgt["ego"])
            bg_seg = tgt["bg_seg"].to(self.device).float()
            return x, actor_gt_64, ego_gt, bg_seg
        if isinstance(sample, dict):
            x_t = sample.get("videos", sample.get("video"))
            x = x_t.unsqueeze(0).to(self.device)
            actor_gt_64 = sample["actor"].float().cpu().numpy()
            ego_gt = int(sample["ego"].item()) if torch.is_tensor(sample["ego"]) else int(sample["ego"])
            bg_seg = sample["bg_seg"].unsqueeze(0).to(self.device).float()
            return x, actor_gt_64, ego_gt, bg_seg
        x, actor_t, ego_t, bg_t = sample
        return (
            x.unsqueeze(0).to(self.device),
            actor_t.float().cpu().numpy(),
            int(ego_t.item()) if torch.is_tensor(ego_t) else int(ego_t),
            bg_t.unsqueeze(0).to(self.device).float(),
        )

    @torch.no_grad()
    def evaluate_sample(self, idx: int, sample: Any) -> None:
        """Run forward pass on one video clip and accumulate component diagnostics."""
        x, actor_gt_64, ego_gt, bg_seg = self._unpack_sample(sample)

        self.seq_len = int(x.shape[2])
        self.probe.clear()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = self.model.predict(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.total_ms += (time.perf_counter() - t0) * 1000.0
        self.processed += 1

        actor_t = pred.get("actor", pred.get("actor_logits"))
        actor_logits_64 = actor_t[0].float()
        probs_64 = torch.sigmoid(actor_logits_64).detach().cpu().numpy()
        self.all_scores_64.append(probs_64)
        self.all_targets_64.append(actor_gt_64[:64])

        if "ego" in pred and pred["ego"] is not None:
            self.ego_logits_list.append(pred["ego"][0].float().detach().cpu().numpy())
            self.ego_targets_list.append(ego_gt)
        if "ego_feat" in self.probe.features:
            ef = self.probe.features["ego_feat"][0].float().mean(dim=(1, 2, 3)).detach().cpu().numpy()
            self.ego_feats_list.append(ef)

        # Level 1 & 2: Spatiotemporal component metrics
        for cname in self.component_order:
            feat = self.probe.features.get(cname)
            if feat is not None and feat.ndim == 5:
                m = measure_spatiotemporal_component_metrics(feat, bg_seg, tuple(feat.shape[2:]))
                for k, v in m.items():
                    if np.isfinite(v):
                        self.comp_acc[cname].setdefault(k, []).append(v)

        # Level 3: Slot attention diagnostics
        conv3d_feat = self.probe.features.get("conv3d (Proj 256)")
        if conv3d_feat is not None:
            sm = measure_slot_attention_clip_metrics(
                model=self.model,
                sa_cache=self.probe.sa_cache,
                conv3d_feat=conv3d_feat,
                actor_gt_64=actor_gt_64,
                bg_seg=bg_seg,
                attn_thresh=self.attn_thresh,
            )
            for k, v in sm.items():
                if np.isfinite(v):
                    self.slot_acc.setdefault(k, []).append(v)

        if "slots_final" in self.probe.sa_cache:
            slots_np = self.probe.sa_cache["slots_final"][0, :self.S_act].float().detach().cpu().numpy()
            slot_pos_np, _ = _get_slot_gt_info(actor_gt_64, self.S_act, self.is_reduced_head)
            self.slot_vecs_list.append(slots_np)
            self.slot_present_list.append(slot_pos_np.astype(np.int64))

        # Level 5a: Uniform-Attention counterfactual ablation
        if self.run_ablations_flag:
            self.all_scores_unif_64.append(
                _compute_uniform_attn_ablation_logits(self.model, self.probe.sa_cache, self.is_reduced_head)
            )

        # Capture first clip for visual inspection chart
        if idx == 0:
            bb4 = self.probe.features.get("backbone.block4 (ResStage4 //32)")
            bb4_pca = None
            if bb4 is not None and bb4.ndim == 5:
                bb4_0 = bb4[0].float()
                bb4_pca = np.stack([_compute_pca_rgb_gpu(bb4_0[:, t]).cpu().numpy() for t in range(bb4_0.shape[1])], axis=0)
            attn = self.probe.sa_cache.get("attn")
            attn_np = attn[0].float().detach().cpu().numpy() if attn is not None else None
            slot_pos_np, _ = _get_slot_gt_info(actor_gt_64, self.S_act, self.is_reduced_head)
            pos_ids = np.where(slot_pos_np)[0].tolist()
            top_pos = []
            for s_id in pos_ids[:2]:
                s_name = REDUCED_SLOT_PAIRS[s_id][2] if (self.is_reduced_head and self.S_act == 32) else TACO_64_LABELS[s_id]
                top_pos.append((s_id, s_name))
            self.vis_sample = {
                "frames": x[0].float().detach().cpu().numpy(),
                "bg_seg": bg_seg[0, 0].float().detach().cpu().numpy(),
                "bb4_pca": bb4_pca,
                "attn": attn_np,
                "pos_slots": top_pos,
                "has_bg_slot": self.has_bg_slot,
            }

        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1} clips...")

    def run_ablations(self) -> Dict[str, Any]:
        """Run Time-Reversed counterfactual ablation and Multi-Task Gradient Conflict."""
        all_scores_rev_64: List[np.ndarray] = []
        num_samples = len(self.dataset) if self.max_samples is None else min(len(self.dataset), self.max_samples)

        with torch.no_grad():
            for idx in range(num_samples):
                sample = self.dataset[idx]
                x, _, _, _ = self._unpack_sample(sample)
                pred_rev = self.model.predict(torch.flip(x, dims=[1]))
                actor_rev_t = pred_rev.get("actor", pred_rev.get("actor_logits"))
                all_scores_rev_64.append(torch.sigmoid(actor_rev_t[0].float()).detach().cpu().numpy())

        self.probe.remove()
        grad_acc: Dict[str, List[float]] = {}
        n_grad = min(self.grad_samples, num_samples)
        for idx in range(n_grad):
            sample = self.dataset[idx]
            x, actor_gt_64, ego_gt, bg_seg = self._unpack_sample(sample)
            target_dict = {
                "actor": torch.from_numpy(actor_gt_64).to(self.device),
                "ego": torch.tensor(ego_gt, device=self.device, dtype=torch.long),
                "bg_seg": bg_seg,
            }
            gm = measure_multitask_gradient_conflict(
                model=self.model,
                video_t=x,
                target_dict=target_dict,
                is_reduced_head=self.is_reduced_head,
                device=self.device,
            )
            for k, v in gm.items():
                if np.isfinite(v):
                    grad_acc.setdefault(k, []).append(v)

        grad_conflicts = {k: round(float(np.mean(v)), 4) for k, v in grad_acc.items() if v}
        return {
            "all_scores_rev_64": all_scores_rev_64,
            "grad_conflicts": grad_conflicts,
        }

    def summarize_metrics(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate end-to-end mAP, component progression, slot stats, and ablations."""
        scores_arr = np.stack(self.all_scores_64, axis=0)
        targets_arr = np.stack(self.all_targets_64, axis=0)
        overall, per_class_rows, aps_64 = compute_taco_multilabel_metrics(
            scores_arr, targets_arr, threshold=self.threshold
        )
        overall.update(compute_taco_cross_error_metrics(scores_arr, targets_arr))

        overall["latency_ms"] = round(self.total_ms / max(self.processed, 1), 2)
        overall["clips_per_sec"] = round(1000.0 / max(overall["latency_ms"], 1e-6), 2)
        overall["frames_per_sec"] = round(overall["clips_per_sec"] * self.seq_len, 1)
        overall["params_total_m"] = round(self.p_total, 2)
        overall["params_backbone_M"] = round(self.p_backbone, 2)
        overall["params_slot_M"] = round(self.p_slot, 2)
        overall["params_head_M"] = round(self.p_head, 2)

        comp_rows: List[Dict[str, Any]] = []
        for cname in self.component_order:
            row: Dict[str, Any] = {"component": cname}
            for k, vals in self.comp_acc[cname].items():
                row[k] = round(float(np.mean(vals)), 4) if vals else float("nan")
            comp_rows.append(row)

        slot_summary: Dict[str, float] = {
            k: round(float(np.mean(v)), 4) for k, v in self.slot_acc.items() if len(v) > 0
        }

        if self.slot_vecs_list:
            q_static = self.model.slot_attention.slots_mu[0].float().detach()
            q_fg_n = F.normalize(q_static[:self.S_act], dim=-1, eps=1e-8)
            q_cos = q_fg_n @ q_fg_n.t()
            q_off = q_cos[~torch.eye(self.S_act, dtype=torch.bool, device=q_cos.device)]
            slot_summary["query_cos_sep"] = round(float(1.0 - q_off.mean().item()), 4)

            s_all = np.stack(self.slot_vecs_list, axis=0)
            p_all = np.stack(self.slot_present_list, axis=0)
            s_norm = s_all / (np.linalg.norm(s_all, axis=-1, keepdims=True) + 1e-8)
            cos_mats = np.einsum("nsd,ntd->nst", s_norm, s_norm)
            eye = np.eye(self.S_act, dtype=bool)[None, :, :]
            slot_summary["slot_cos_sep"] = round(float(1.0 - cos_mats[~eye].mean()), 4)
            slot_summary["slot_cross_vid_std"] = round(float(s_norm.std(axis=0).mean()), 4)
            slot_summary["slot_sim_matrix"] = cos_mats.mean(axis=0).tolist()

            s_vecs = s_all.reshape(-1, s_all.shape[-1])
            y_pres = p_all.reshape(-1)
            s_fish, s_cos_pn = compute_fisher_and_cos_sep(s_vecs, y_pres)
            slot_summary["slot_pos_neg_fisher"] = round(s_fish, 4)
            slot_summary["slot_pos_neg_cos_dist"] = round(s_cos_pn, 4)

            per_slot_ap: List[float] = []
            for s_id in range(self.S_act):
                y_s = p_all[:, s_id]
                if y_s.sum() == 0 or y_s.sum() == len(y_s):
                    per_slot_ap.append(float("nan"))
                else:
                    if self.is_reduced_head and self.S_act == 32:
                        c1, c2, _, _ = REDUCED_SLOT_PAIRS[s_id]
                        sc_s = np.maximum(scores_arr[:, c1], scores_arr[:, c2])
                    elif self.S_act == 20:
                        if s_id < 12:
                            cls_ids = [s_id, 12 + s_id, 24 + s_id, 36 + s_id]
                        else:
                            p_id = s_id - 12
                            cls_ids = [48 + p_id, 56 + p_id]
                        sc_s = scores_arr[:, cls_ids].max(axis=1)
                    else:
                        sc_s = scores_arr[:, s_id]
                    per_slot_ap.append(float(average_precision_score(y_s, sc_s)))
            valid_sap = [x for x in per_slot_ap if np.isfinite(x)]
            slot_summary["slot_presence_mAP"] = round(float(np.mean(valid_sap)), 4) if valid_sap else 0.0

        grad_ablation: Dict[str, Any] = dict(ablation_results.get("grad_conflicts", {}))
        grad_ablation["ablation_normal_mAP"] = overall["mAP"]

        if self.all_scores_unif_64:
            unif_arr = np.stack(self.all_scores_unif_64, axis=0)
            unif_overall, _, _ = compute_taco_multilabel_metrics(unif_arr, targets_arr, threshold=self.threshold)
            grad_ablation["ablation_uniform_attn_mAP"] = unif_overall["mAP"]
            grad_ablation["ablation_uniform_attn_delta_mAP"] = round(overall["mAP"] - unif_overall["mAP"], 4)

        all_scores_rev_64 = ablation_results.get("all_scores_rev_64", [])
        if all_scores_rev_64:
            rev_arr = np.stack(all_scores_rev_64, axis=0)
            rev_overall, _, _ = compute_taco_multilabel_metrics(rev_arr, targets_arr, threshold=self.threshold)
            grad_ablation["ablation_time_reversed_mAP"] = rev_overall["mAP"]
            grad_ablation["ablation_time_reversed_delta_mAP"] = round(overall["mAP"] - rev_overall["mAP"], 4)

        if self.ego_logits_list:
            ego_logits_arr = np.stack(self.ego_logits_list, axis=0)
            ego_gt_arr = np.array(self.ego_targets_list, dtype=np.int64)
            ego_pr_arr = np.argmax(ego_logits_arr, axis=1)
            grad_ablation["ego_acc_pct"] = round(float((ego_pr_arr == ego_gt_arr).mean() * 100.0), 2)
            grad_ablation["ego_macro_f1"] = round(float(f1_score(ego_gt_arr, ego_pr_arr, average="macro", zero_division=0)), 4)
            if self.ego_feats_list:
                ef_arr = np.stack(self.ego_feats_list, axis=0)
                ef_fish, _ = compute_fisher_and_cos_sep(ef_arr, ego_gt_arr)
                grad_ablation["ego_feat_fisher"] = round(ef_fish, 4)

        return {
            "overall": overall,
            "per_class_rows": per_class_rows,
            "aps_64": aps_64,
            "comp_rows": comp_rows,
            "slot_summary": slot_summary,
            "grad_ablation": grad_ablation,
        }

    def render_reports(self, summary: Dict[str, Any]) -> None:
        """Export CSV tables, PNG diagnostic charts, and HTML dashboard."""
        overall = summary["overall"]
        per_class_rows = summary["per_class_rows"]
        aps_64 = summary["aps_64"]
        comp_rows = summary["comp_rows"]
        slot_summary = summary["slot_summary"]
        grad_ablation = summary["grad_ablation"]

        def _write_csv(fname: str, rows: List[Dict[str, Any]]) -> None:
            if not rows:
                return
            with open(os.path.join(self.output_dir, fname), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        _write_csv("component_breakdown.csv", comp_rows)
        _write_csv("per_class_ap.csv", per_class_rows)
        slot_csv = {k: v for k, v in slot_summary.items() if not isinstance(v, list)}
        _write_csv("slot_attention_summary.csv", [slot_csv])
        _write_csv("overall_summary.csv", [{**overall, **grad_ablation}])

        _plot_component_progression(comp_rows, os.path.join(self.output_dir, "chart_01_component_progression.png"))
        _plot_group_and_topology_map(overall, grad_ablation, os.path.join(self.output_dir, "chart_02_group_topology_map.png"))
        _plot_per_class_ap_heatmap(aps_64, per_class_rows, os.path.join(self.output_dir, "chart_03_per_class_ap_heatmap.png"))
        if self.vis_sample is not None and "frames_rgb" in self.vis_sample:
            _plot_visual_spatiotemporal_inspection(self.vis_sample, os.path.join(self.output_dir, "chart_05_visual_spatiotemporal_inspection.png"))

        _generate_action_slot_dashboard(
            out_dir=self.output_dir,
            overall=overall,
            comp_rows=comp_rows,
            slot_summary=slot_summary,
            grad_ablation=grad_ablation,
            per_slot_rows=[],
        )

        print("\n" + "=" * 84)
        print("ACTION-SLOT COMPONENT VALIDATION SUMMARY:")
        print(f"  Actor mAP (64 cls / active)    : {overall['mAP']:.4f} / {overall['mAP_active_classes']:.4f} ({overall['active_classes']}/64 active)")
        print(f"  Group mAP (C / K(B) / P)       : {overall['mAP_c']:.4f} / {overall['mAP_b']:.4f} / {overall['mAP_p']:.4f}")
        print(f"  Group mAP (C+ / K+(B+) / P+)   : {overall['mAP_c_plus']:.4f} / {overall['mAP_b_plus']:.4f} / {overall['mAP_p_plus']:.4f}")
        print(f"  Single vs Group mAP            : {overall['mAP_single']:.4f} vs {overall['mAP_group']:.4f}")
        print(f"  Topology (Near/Lat/Far) mAP    : {overall['mAP_near_ego']:.4f} / {overall['mAP_lateral']:.4f} / {overall['mAP_far_opposite']:.4f}")
        print(f"  Multi-label Micro/Macro F1     : {overall['micro_f1']:.4f} / {overall['macro_f1']:.4f} (opt thr={overall['best_micro_f1_thr']:.2f} -> {overall['best_micro_f1']:.4f}) | ECE: {overall['ece']:.4f}")
        print(f"  Cross-Binding FA/Ratio/AUC/Swap: {overall.get('cross_binding_fa', float('nan')):.4f} / {overall.get('cross_binding_ratio', float('nan')):.2f}x / {overall.get('binding_auc', float('nan')):.4f} / {overall.get('type_swap_fa', float('nan')):.4f}")
        print(f"  Ego Acc / Macro F1 / Fisher    : {grad_ablation.get('ego_acc_pct', 0):.2f}% / {grad_ablation.get('ego_macro_f1', 0):.4f} / {grad_ablation.get('ego_feat_fisher', 0):.3f}")
        print(f"  Uniform-Attn Ablation mAP      : {grad_ablation.get('ablation_normal_mAP', 0):.4f} -> {grad_ablation.get('ablation_uniform_attn_mAP', 0):.4f} (slot loc gain: {grad_ablation.get('ablation_uniform_attn_delta_mAP', 0):+.4f})")
        if "ablation_time_reversed_mAP" in grad_ablation:
            print(f"  Time-Reversed Ablation mAP     : {grad_ablation['ablation_normal_mAP']:.4f} -> {grad_ablation['ablation_time_reversed_mAP']:.4f} (motion drop: {grad_ablation['ablation_time_reversed_delta_mAP']:+.4f})")
        print(f"  Output saved                   : {os.path.abspath(self.output_dir)}")
        print("=" * 84)
