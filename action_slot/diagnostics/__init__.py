"""Modular diagnostics package for Action-Slot component validation."""
from .taxonomy import (
    TACO_64_LABELS,
    TACO_EGO_4_LABELS,
    ROAD_USER_GROUPS,
    REDUCED_SLOT_PAIRS,
    _build_reverse_direction_map,
    _classify_topology,
)
from .probe import ActionSlotComponentProbe, load_action_slot_model
from .metrics import (
    measure_spatiotemporal_component_metrics,
    measure_slot_attention_clip_metrics,
    _compute_uniform_attn_ablation_logits,
    measure_multitask_gradient_conflict,
    compute_binary_ece,
    compute_fisher_and_cos_sep,
    compute_taco_multilabel_metrics,
    compute_taco_cross_error_metrics,
    _compute_pca_rgb_gpu,
    _align_bg_mask_3d,
)
from .visualization import (
    _plot_component_progression,
    _plot_group_and_topology_map,
    _plot_per_class_ap_heatmap,
    _plot_slot_attention_diagnostics,
    _plot_visual_spatiotemporal_inspection,
    _plot_slot_similarity_and_single_group,
    _generate_action_slot_dashboard,
)
