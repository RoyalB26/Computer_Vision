"""Build the 13-slide English PowerPoint deck from [LR]Report.pptx template."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TEMPLATE_PATH = Path(r"D:\Downloads\Picture\[LR]Report.pptx")
OUT_PPTX = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\Causal_Motion_Slot_Report.pptx")
ASSETS_DIR = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\slide_assets")
VISUAL_STORIES_DIR = Path(r"D:\Study\Projects\Computer_Vision\work_dirs\action_slot\visual_stories")

# Theme colors from [LR]Report.pptx
HEX_BLUE = "#4285F4"
HEX_TEAL = "#0097A7"
HEX_ORANGE = "#FF8F00"
HEX_ORANGE_LT = "#FFF3E0"
HEX_BLUE_LT = "#E8F0FE"
HEX_TEAL_LT = "#E0F7FA"
HEX_SLATE = "#78909C"
HEX_SLATE_LT = "#ECEFF1"
HEX_DARK = "#212121"
HEX_GRAY = "#595959"
HEX_RED = "#D32F2F"
HEX_RED_LT = "#FFEBEE"
HEX_GREEN = "#2E7D32"

RGB_BLUE = RGBColor(0x42, 0x85, 0xF4)
RGB_TEAL = RGBColor(0x00, 0x97, 0xA7)
RGB_ORANGE = RGBColor(0xFF, 0x8F, 0x00)
RGB_ORANGE_BG = RGBColor(0xFF, 0xF3, 0xE0)
RGB_BLUE_BG = RGBColor(0xE8, 0xF0, 0xFE)
RGB_TEAL_BG = RGBColor(0xE0, 0xF7, 0xFA)
RGB_SLATE = RGBColor(0x78, 0x90, 0x9C)
RGB_SLATE_BG = RGBColor(0xF5, 0xF7, 0xF9)
RGB_DARK = RGBColor(0x21, 0x21, 0x21)
RGB_GRAY = RGBColor(0x59, 0x59, 0x59)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_RED = RGBColor(0xD3, 0x2F, 0x2F)
RGB_RED_BG = RGBColor(0xFF, 0xEB, 0xEE)
RGB_BORDER = RGBColor(0xCF, 0xD8, 0xDC)


def _box(ax, x, y, w, h, text, fc, ec, tc=HEX_DARK, fs=10, bold=True, radius=0.04, lw=1.6):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, family="Arial")


def _arrow(ax, x1, y1, x2, y2, col=HEX_DARK, lw=1.8, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13, linewidth=lw, color=col,
        linestyle=ls, connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def generate_assets() -> Dict[str, Path]:
    """Generate clean 300-DPI figures for theory & architecture slides."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Slide 4: Confounder vs Intervention do(X)
    p4 = ASSETS_DIR / "fig_s4_confounder_do.png"
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.0), dpi=300, facecolor="white")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Left: Observational Confounding
    ax = axes[0]
    ax.set_title("Observational: Confounded\n(Spurious Association)", fontsize=10.5, fontweight="bold", color=HEX_RED, pad=6)
    _box(ax, 0.34, 0.72, 0.32, 0.16, "Confounder Z\n(Common Cause)", HEX_ORANGE_LT, HEX_ORANGE, fs=9)
    _box(ax, 0.08, 0.22, 0.30, 0.18, "Variable X\n(e.g., Context)", HEX_BLUE_LT, HEX_BLUE, fs=9)
    _box(ax, 0.62, 0.22, 0.30, 0.18, "Outcome Y\n(Target)", HEX_TEAL_LT, HEX_TEAL, fs=9)
    _arrow(ax, 0.42, 0.71, 0.26, 0.42, col=HEX_ORANGE, lw=2.0)
    _arrow(ax, 0.58, 0.71, 0.74, 0.42, col=HEX_ORANGE, lw=2.0)
    _arrow(ax, 0.40, 0.31, 0.60, 0.31, col=HEX_RED, lw=1.8, ls="--")
    ax.text(0.50, 0.11, "P(Y | X) mixes true link\nwith spurious path X <- Z -> Y", ha="center", va="center",
            fontsize=8.5, color=HEX_RED, style="italic")

    # Right: Intervention do(X = x)
    ax = axes[1]
    ax.set_title("Interventional: do(X = x)\n(Graph Surgery)", fontsize=10.5, fontweight="bold", color=HEX_TEAL, pad=6)
    _box(ax, 0.34, 0.72, 0.32, 0.16, "Confounder Z\n(Disconnected)", HEX_SLATE_LT, HEX_SLATE, tc=HEX_GRAY, fs=9)
    _box(ax, 0.08, 0.22, 0.30, 0.18, "do(X = x)\n(Intervened)", HEX_ORANGE_LT, HEX_ORANGE, fs=9)
    _box(ax, 0.62, 0.22, 0.30, 0.18, "Outcome Y\nP(Y | do(X))", HEX_TEAL_LT, HEX_TEAL, fs=9)
    _arrow(ax, 0.42, 0.71, 0.26, 0.42, col="#CFD8DC", lw=1.4, ls=":")
    ax.text(0.32, 0.57, "X", fontsize=14, fontweight="bold", color=HEX_RED, ha="center", va="center")
    _arrow(ax, 0.58, 0.71, 0.74, 0.42, col=HEX_ORANGE, lw=1.8)
    _arrow(ax, 0.40, 0.31, 0.60, 0.31, col=HEX_TEAL, lw=2.2)
    ax.text(0.50, 0.11, "Sever incoming edge Z -> X;\nisolates direct causal effect", ha="center", va="center",
            fontsize=8.5, color=HEX_TEAL, style="italic")

    plt.tight_layout()
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s4"] = p4

    # 2. Slide 5: Entangled vs ICM/SMS Disentangled
    p5 = ASSETS_DIR / "fig_s5_icm_sms.png"
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.4), dpi=300, facecolor="white")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    ax.text(0.02, 0.88, "Non-Causal / Entangled Factorization: P(X1) P(X2|X1) P(X3|X1,X2)",
            fontsize=9.5, fontweight="bold", color=HEX_RED)
    _box(ax, 0.03, 0.48, 0.20, 0.26, "Domain Shift\n(New Town)", HEX_RED_LT, HEX_RED, tc=HEX_RED, fs=8.5)
    _box(ax, 0.32, 0.48, 0.18, 0.26, "Module 1\n(Affected)", HEX_RED_LT, HEX_RED, fs=8.5)
    _box(ax, 0.55, 0.48, 0.18, 0.26, "Module 2\n(Affected)", HEX_RED_LT, HEX_RED, fs=8.5)
    _box(ax, 0.78, 0.48, 0.18, 0.26, "Module 3\n(Affected)", HEX_RED_LT, HEX_RED, fs=8.5)
    for tx in (0.41, 0.64, 0.87):
        _arrow(ax, 0.24, 0.61, tx, 0.74, col=HEX_RED, lw=1.4, rad=-0.22)
    ax.text(0.50, 0.18, "A single environment change corrupts ALL conditional terms simultaneously.",
            ha="center", fontsize=8.5, color=HEX_GRAY, style="italic")

    ax = axes[1]
    ax.text(0.02, 0.88, "ICM + Sparse Mechanism Shift: P(X1,...,Xn) = Prod P(Xi | PAi)",
            fontsize=9.5, fontweight="bold", color=HEX_TEAL)
    _box(ax, 0.03, 0.48, 0.20, 0.26, "Domain Shift\n(Sparse)", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_ORANGE, fs=8.5)
    _box(ax, 0.32, 0.48, 0.18, 0.26, "Context Z\n(Shifted)", HEX_ORANGE_LT, HEX_ORANGE, fs=8.5)
    _box(ax, 0.55, 0.48, 0.18, 0.26, "Motion M\n(Invariant)", HEX_TEAL_LT, HEX_TEAL, tc=HEX_TEAL, fs=8.5)
    _box(ax, 0.78, 0.48, 0.18, 0.26, "Object O\n(Invariant)", HEX_TEAL_LT, HEX_TEAL, tc=HEX_TEAL, fs=8.5)
    _arrow(ax, 0.24, 0.61, 0.31, 0.61, col=HEX_ORANGE, lw=2.2)
    ax.text(0.50, 0.18, "Only the local context mechanism shifts; core physical modules remain reusable.",
            ha="center", fontsize=8.5, color=HEX_TEAL, style="italic")

    plt.tight_layout()
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s5"] = p5

    # 3. Slide 6: Causal Representation Learning Pipeline (Fig 2 concept)
    p6 = ASSETS_DIR / "fig_s6_crl_pipeline.png"
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("From High-Dimensional Pixels to Modular Causal Variables", fontsize=10.5, fontweight="bold", color=HEX_DARK, pad=6)

    _box(ax, 0.03, 0.52, 0.20, 0.30, "Unknown\nCausal World\n(S1 ... Sn)", HEX_SLATE_LT, HEX_SLATE, fs=8.5)
    _box(ax, 0.28, 0.52, 0.18, 0.30, "Raw Video X\n= G(S1..Sn)\n(Entangled)", HEX_BLUE_LT, HEX_BLUE, fs=8.5)
    _box(ax, 0.51, 0.52, 0.21, 0.30, "Modular Encoder\n(Slot Attention\n+ Augments)", HEX_ORANGE_LT, HEX_ORANGE, fs=8.5)
    _box(ax, 0.77, 0.55, 0.20, 0.11, "Causal Var S_m", HEX_TEAL_LT, HEX_TEAL, fs=8)
    _box(ax, 0.77, 0.71, 0.20, 0.11, "Causal Var S_o", HEX_TEAL_LT, HEX_TEAL, fs=8)
    _box(ax, 0.77, 0.39, 0.20, 0.11, "Context S_bg", HEX_SLATE_LT, HEX_SLATE, fs=8)

    _arrow(ax, 0.24, 0.67, 0.27, 0.67, col=HEX_SLATE)
    _arrow(ax, 0.47, 0.67, 0.50, 0.67, col=HEX_BLUE)
    for ty in (0.76, 0.60, 0.44):
        _arrow(ax, 0.73, 0.67, 0.76, ty, col=HEX_TEAL)

    _box(ax, 0.03, 0.08, 0.94, 0.20, "Inductive Biases for Identifiability:\n1) Object-Centric Slots   2) SMS / Invariance across Contexts   3) Augmentations as Interventions",
         HEX_BLUE_LT, HEX_BLUE, tc=HEX_DARK, fs=8.0, bold=False)

    plt.tight_layout()
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s6"] = p6

    # 4. Slide 7: TACO Causal Graph (Fork + Collider + Pointer R_m)
    p7 = ASSETS_DIR / "fig_s7_taco_dag.png"
    fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=300, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("TACO Causal Graph: Fork Confounder + Video Collider", fontsize=10.5, fontweight="bold", color=HEX_DARK, pad=6)

    _box(ax, 0.04, 0.72, 0.36, 0.18, "Confounder Z\n(Town, Road, Ego, Static BG)", HEX_ORANGE_LT, HEX_ORANGE, fs=8.5)
    _box(ax, 0.04, 0.38, 0.24, 0.16, "Object O\n(c, c+, b, b+, p, p+)", HEX_BLUE_LT, HEX_BLUE, fs=8.5)
    _box(ax, 0.34, 0.38, 0.24, 0.16, "Motion M\n(20 Trajectories)", HEX_TEAL_LT, HEX_TEAL, fs=8.5)
    _box(ax, 0.16, 0.08, 0.34, 0.16, "Video X = g(O, M, Z)\n(Collider Opens Path!)", HEX_RED_LT, HEX_RED, tc=HEX_RED, fs=8.5)

    _box(ax, 0.65, 0.56, 0.31, 0.22, "Pointer R_m (A_m)\nSpatiotemporal Tube\nLinks O & M", HEX_TEAL_LT, HEX_TEAL, fs=8.5)
    _box(ax, 0.65, 0.16, 0.31, 0.24, "Deconfounded Joint\nP(O, M | X, do(¬Z))\n= P(M) · P(O | M)", HEX_BLUE_LT, HEX_BLUE, fs=8.5)

    _arrow(ax, 0.16, 0.71, 0.16, 0.55, col=HEX_ORANGE)
    _arrow(ax, 0.30, 0.71, 0.44, 0.55, col=HEX_ORANGE)
    _arrow(ax, 0.06, 0.71, 0.18, 0.25, col=HEX_ORANGE, rad=0.22)
    _arrow(ax, 0.18, 0.37, 0.26, 0.25, col=HEX_BLUE)
    _arrow(ax, 0.44, 0.37, 0.38, 0.25, col=HEX_TEAL)
    _arrow(ax, 0.51, 0.16, 0.72, 0.55, col=HEX_TEAL, rad=-0.18)
    _arrow(ax, 0.80, 0.55, 0.80, 0.41, col=HEX_BLUE, lw=2.2)

    plt.tight_layout()
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s7"] = p7

    # 5. Slide 9: Architecture Diff (Baseline vs Newly Added Causal Modules)
    p9 = ASSETS_DIR / "fig_s9_arch_diff.png"
    fig, ax = plt.subplots(figsize=(11.2, 3.6), dpi=300, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Legend pills at top
    _box(ax, 0.02, 0.86, 0.22, 0.10, "Baseline Backbone Flow", HEX_SLATE_LT, HEX_SLATE, tc=HEX_DARK, fs=8.5)
    _box(ax, 0.26, 0.86, 0.30, 0.10, "NEW Causal Modules (Added in v2)", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_ORANGE, fs=8.5)

    # Top main Baseline flow
    _box(ax, 0.02, 0.52, 0.12, 0.22, "Video X\n(16x256x768)\n+ GPU Aug", HEX_SLATE_LT, HEX_SLATE, fs=8)
    _box(ax, 0.17, 0.52, 0.12, 0.22, "X3D-M\nBackbone\n(B,192,16,8,24)", HEX_SLATE_LT, HEX_SLATE, fs=8)
    _box(ax, 0.32, 0.52, 0.13, 0.22, "conv3d (w/ PE)\n+ Ego Branch\n(conv3d_ego)", HEX_SLATE_LT, HEX_SLATE, fs=8)
    _box(ax, 0.48, 0.52, 0.15, 0.22, "Slot Attention\n20 Motion + 1 BG\n(was 64+1)", HEX_BLUE_LT, HEX_BLUE, fs=8)

    # Newly added orange modules
    _box(ax, 0.65, 0.58, 0.145, 0.20, "3. Context\nDeconfounder\n(S_bg + Ego)", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_DARK, fs=8)
    _box(ax, 0.31, 0.14, 0.16, 0.22, "1. conv3d_obj\n(NO PE) +\nAttn Pooling", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_DARK, fs=8)
    _box(ax, 0.51, 0.14, 0.16, 0.22, "2. Attention\nGeometry Enc.\n(4D -> 32D)", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_DARK, fs=8)
    _box(ax, 0.835, 0.28, 0.145, 0.40, "4. Factorized\nMotion x Obj\nHead\n(Log-Odds)\n-> 64 Logits", HEX_ORANGE_LT, HEX_ORANGE, tc=HEX_DARK, fs=8)

    _arrow(ax, 0.145, 0.63, 0.165, 0.63, col=HEX_SLATE)
    _arrow(ax, 0.295, 0.63, 0.315, 0.63, col=HEX_SLATE)
    _arrow(ax, 0.455, 0.63, 0.475, 0.63, col=HEX_BLUE)
    _arrow(ax, 0.633, 0.66, 0.648, 0.66, col=HEX_ORANGE, lw=2.0)
    _arrow(ax, 0.800, 0.66, 0.830, 0.56, col=HEX_ORANGE, lw=2.0)

    # Secondary arrows for conv3d_obj & Geom
    _arrow(ax, 0.23, 0.51, 0.31, 0.27, col=HEX_ORANGE, lw=1.6, rad=0.15)
    _arrow(ax, 0.55, 0.51, 0.44, 0.37, col=HEX_ORANGE, lw=1.6)
    _arrow(ax, 0.58, 0.51, 0.59, 0.37, col=HEX_ORANGE, lw=1.6)
    _arrow(ax, 0.475, 0.25, 0.72, 0.57, col=HEX_ORANGE, lw=1.6, rad=-0.12)
    _arrow(ax, 0.675, 0.25, 0.830, 0.40, col=HEX_ORANGE, lw=1.8)

    plt.tight_layout()
    fig.savefig(p9, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s9"] = p9

    # 6. Slide 11: Quantitative Results (953 Val Clips + M6 + do(Z))
    p11 = ASSETS_DIR / "fig_s11_quant_results.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8), dpi=300, facecolor="white", gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Overall + Per-Family mAP (953 clips)
    ax = axes[0]
    cats = ["Overall\n(64 cls)", "c\n(Car)", "b\n(Bike)", "p\n(Ped)", "c+\n(Car+)", "b+\n(Bike+)", "p+\n(Ped+)"]
    base_vals = [49.54, 49.58, 34.42, 48.87, 51.20, 57.29, 58.70]
    caus_vals = [58.24, 56.92, 44.24, 54.32, 63.13, 71.02, 58.63]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, base_vals, width=w, color=HEX_SLATE, label="Baseline (64 Slots)")
    b2 = ax.bar(x + w / 2, caus_vals, width=w, color=HEX_TEAL, label="Causal v2 (Factorized)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.5, color=HEX_GRAY)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=HEX_TEAL)
    ax.set_ylim(0, 82)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("mAP@50 (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Validation mAP on 953 Clips (Baseline vs. Causal v2)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Causal Robustness (M6 Confounder FA Gap & do(Z) Swap)
    ax = axes[1]
    sub_cats = ["Ego FA Gap\n(Lower Better)", "BG FA Gap\n(Lower Better)"]
    xb = np.arange(2)
    r1 = ax.bar(xb - w / 2, [0.0715, 0.0655], width=w, color=HEX_RED, label="Baseline")
    r2 = ax.bar(xb + w / 2, [0.0357, 0.0268], width=w, color=HEX_TEAL, label="Causal v2")
    for bar in r1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{bar.get_height():.4f}",
                ha="center", va="bottom", fontsize=8, color=HEX_RED)
    for bar, pct in zip(r2, ["-50%", "-59%"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{bar.get_height():.4f}\n({pct})",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color=HEX_TEAL)
    ax.set_ylim(0, 0.095)
    ax.set_xticks(xb)
    ax.set_xticklabels(sub_cats, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Mean Abs. False-Alarm Gap", fontsize=9, fontweight="bold")
    ax.set_title("M6 Confounder Sensitivity Drop", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(p11, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["s11"] = p11

    return paths


def _set_slide_header_and_num(slide, title_text: str, slide_num: int) -> None:
    """Update header title and slide number cleanly on a template slide."""
    for sh in slide.shapes:
        if sh.shape_type == 17:  # TEXT_BOX title
            sh.width = Inches(9.50)
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = title_text
            r.font.name = "Arial"
            r.font.size = Pt(18)
            r.font.bold = True
            r.font.color.rgb = RGB_WHITE
        elif sh.is_placeholder:
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = f"{slide_num}"
            r.font.name = "Arial"
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)


def add_content_slide_from_chrome(prs: Presentation, chrome_elements: list, title_text: str, slide_num: int):
    """Add a Blank-layout slide and attach clean template header/footer chrome."""
    new_slide = prs.slides.add_slide(prs.slide_layouts[11])
    for el in chrome_elements:
        new_slide.shapes._spTree.insert_element_before(copy.deepcopy(el), "p:extLst")
    _set_slide_header_and_num(new_slide, title_text, slide_num)
    return new_slide


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    bullets: List[Tuple[str, str]],
    accent_rgb: RGBColor = RGB_BLUE,
    bg_rgb: RGBColor = RGB_SLATE_BG,
    title_size: int = 12,
    body_size: int = 10,
) -> None:
    """Draw a rounded card with an accent header bar and clean bulleted body."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_rgb
    card.line.color.rgb = accent_rgb
    card.line.width = Pt(1.25)

    # Top accent strip inside card
    bar_h = 0.34
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(bar_h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()
    tf_bar = bar.text_frame
    tf_bar.word_wrap = True
    tf_bar.margin_left = Inches(0.12)
    tf_bar.margin_top = Inches(0.04)
    tf_bar.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = tf_bar.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = "Arial"
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = RGB_WHITE

    # Body textbox
    tb = slide.shapes.add_textbox(Inches(x + 0.10), Inches(y + bar_h + 0.06), Inches(w - 0.20), Inches(h - bar_h - 0.12))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.15
        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = "Arial"
            rl.font.size = Pt(body_size)
            rl.font.bold = True
            rl.font.color.rgb = RGB_DARK
        rb = p.add_run()
        rb.text = body
        rb.font.name = "Arial"
        rb.font.size = Pt(body_size)
        rb.font.color.rgb = RGB_DARK


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    """Insert image preserving exact aspect ratio centered within (x, y, max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), Inches(w), Inches(h))


def add_kpi_pill(slide, x: float, y: float, w: float, h: float, big_val: str, label: str, accent_rgb: RGBColor, bg_rgb: RGBColor) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = bg_rgb
    box.line.color.rgb = accent_rgb
    box.line.width = Pt(1.5)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = big_val
    r1.font.name = "Arial"
    r1.font.size = Pt(18)
    r1.font.bold = True
    r1.font.color.rgb = accent_rgb
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = "Arial"
    r2.font.size = Pt(9.5)
    r2.font.bold = True
    r2.font.color.rgb = RGB_DARK


def style_table_cell(cell, text: str, bg_rgb: RGBColor, fg_rgb: RGBColor = RGB_DARK, bold: bool = False, size: int = 10, align=PP_ALIGN.LEFT):
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg_rgb
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Arial"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = fg_rgb


def build_deck() -> Path:
    assets = generate_assets()
    prs = Presentation(str(TEMPLATE_PATH))
    # Snapshot clean Slide 3 chrome BEFORE populating Slide 3
    clean_chrome = [copy.deepcopy(sh._element) for sh in prs.slides[2].shapes]

    # --- Slide 1: Title Slide (reuse existing Slide 1) ---
    s1 = prs.slides[0]
    for sh in s1.shapes:
        if not sh.has_text_frame:
            continue
        if sh.name == "Google Shape;86;p15":
            sh.text_frame.paragraphs[0].runs[0].text = "Literature Review & Architecture Proposal"
        elif sh.name == "Google Shape;81;p15":
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "Causal Representation Learning for Domain-Invariant Traffic Activity Recognition"
            r.font.name = "Arial"
            r.font.size = Pt(28)
            r.font.bold = True
            r.font.color.rgb = RGB_DARK
        elif sh.name == "Google Shape;82;p15":
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "Selected Theory (Schölkopf et al., 2021) → Factorized Causal Motion-Slot (TACO)"
            r.font.name = "Arial"
            r.font.size = Pt(14)
            r.font.color.rgb = RGB_GRAY

    # --- Slide 2: Outline (reuse existing Slide 2) ---
    s2 = prs.slides[1]
    _set_slide_header_and_num(s2, "Outline", 2)

    add_card(
        s2, 0.45, 1.05, 2.85, 3.85,
        "Part I — Selected Theory",
        [
            ("Slides 3–6:", "Core concepts from Schölkopf et al. (2021) directly applied to our model."),
            ("• Beyond i.i.d.:", "Why statistical models fail under domain shift."),
            ("• SCM & Interventions:", "Confounders and do-calculus."),
            ("• ICM & SMS:", "Autonomous, sparse-shifting modules."),
            ("• Causal Rep. Learning:", "Slots & augmentations as interventions."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_BLUE_BG, title_size=13, body_size=10.5,
    )
    add_card(
        s2, 3.57, 1.05, 2.85, 3.85,
        "Part II — Causal Architecture",
        [
            ("Slides 7–10:", "Translating causal theory into Factorized Motion-Slot."),
            ("• TACO Causal Graph:", "Fork confounder Z + Video collider X."),
            ("• Motion × Object:", "20 shared trajectories + shared heads."),
            ("• Baseline Diff:", "4 causal modules added to ActionSlot."),
            ("• Core Ideas:", "Deconfounding, 4D geometry, Log-Odds."),
        ],
        accent_rgb=RGB_ORANGE, bg_rgb=RGB_ORANGE_BG, title_size=13, body_size=10.5,
    )
    add_card(
        s2, 6.70, 1.05, 2.85, 3.85,
        "Part III — Results & Proofs",
        [
            ("Slides 11–13:", "Baseline vs. Causal v2 on 953 TACO validation clips."),
            ("• Quantitative Gains:", "+8.70% mAP & 50–59% lower confounder gap."),
            ("• Visual Proof:", "Same-trajectory Car/Bike invariance & t-SNE alignment."),
            ("• Synthesis:", "Direct Theory-to-Practice mapping & takeaways."),
        ],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=13, body_size=10.5,
    )

    # --- Slide 3: Why Causality? Beyond i.i.d. Statistical Learning (reuse existing Slide 3) ---
    s3 = prs.slides[2]
    _set_slide_header_and_num(s3, "Part I — Why Causality? Beyond i.i.d. Statistical Learning", 3)

    add_card(
        s3, 0.35, 0.85, 4.45, 4.30,
        "Limits of i.i.d. Statistical Learning",
        [
            ("• Association ≠ Causation:", "Standard ML models approximate P(Y | X) and exploit any training-set correlation—including spurious context cues."),
            ("• Failure under Shift:", "When deployed in new environments (e.g., unseen towns, weather, or viewpoints), i.i.d. guarantees break down."),
            ("• OOD Objective:", "Minimize worst-case risk across interventional distributions P_G induced by environment shifts."),
            ("• Core Takeaway:", "Generalizing across domains requires modeling reusable causal mechanisms rather than pixel shortcuts."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_SLATE_BG, title_size=12.5, body_size=10.5,
    )
    # Native table on right (adapted from Paper Table I)
    tbl_shape = s3.shapes.add_table(4, 4, Inches(5.00), Inches(1.05), Inches(4.65), Inches(2.55))
    tbl = tbl_shape.table
    headers = ["Model Type", "i.i.d.", "OOD / do(·)", "Counterfactual"]
    rows_t1 = [
        ["Statistical", "Yes", "No", "No"],
        ["Causal Graphical", "Yes", "Yes", "No"],
        ["Structural Causal (SCM)", "Yes", "Yes", "Yes"],
    ]
    for c_i, h in enumerate(headers):
        style_table_cell(tbl.cell(0, c_i), h, RGB_BLUE, RGB_WHITE, bold=True, size=9.5, align=PP_ALIGN.CENTER)
    for r_i, row in enumerate(rows_t1, start=1):
        bg = RGB_TEAL_BG if r_i == 3 else (RGB_WHITE if r_i % 2 == 1 else RGB_SLATE_BG)
        for c_i, val in enumerate(row):
            col = RGB_TEAL if (r_i == 3 and val == "Yes") else (RGB_RED if val == "No" else RGB_DARK)
            style_table_cell(tbl.cell(r_i, c_i), val, bg, col, bold=(c_i == 0 or r_i == 3), size=9.5,
                             align=PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER)

    add_card(
        s3, 5.00, 3.80, 4.65, 1.35,
        "Causal OOD Risk Formulation (Schölkopf et al., Eq. 17)",
        [
            ("• Worst-Case Shift:", "R_OOD(g) = max_{P† ∈ P_G} E_{P†}[ loss(Y, g(X)) ] — robust models must stay accurate under allowed interventions."),
        ],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=11, body_size=10,
    )

    # --- Slide 4: SCMs, Confounders & Interventions ---
    s4 = add_content_slide_from_chrome(prs, clean_chrome, "Part I — Structural Causal Models, Confounders & Interventions", 4)
    add_card(
        s4, 0.35, 0.85, 4.35, 4.30,
        "Formal Language of Causality",
        [
            ("• Structural Causal Model (SCM):", "Each variable X_i := f_i(PA_i, U_i) is generated by a deterministic mechanism from its parents and independent noise U_i."),
            ("• Causal Factorization:", "Joint distribution decomposes cleanly into mechanisms: P(X_1..X_n) = Π_i P(X_i | PA_i)."),
            ("• Confounders (Fork):", "An unobserved/observed common cause (X <- Z -> Y) creates spurious statistical correlation without direct causation."),
            ("• Interventions & Counterfactuals:", "do(X = x) cuts incoming edges into X to isolate true effects; counterfactuals query hypothetical changes (e.g., pure-BG input)."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_SLATE_BG, title_size=12, body_size=10,
    )
    add_picture_fit(s4, assets["s4"], 4.82, 0.90, 4.85, 4.20)

    # --- Slide 5: ICM & SMS ---
    s5 = add_content_slide_from_chrome(prs, clean_chrome, "Part I — Independent Causal Mechanisms (ICM) & Sparse Mechanism Shift", 5)
    add_card(
        s5, 0.35, 0.85, 4.45, 2.05,
        "Independent Causal Mechanisms (ICM)",
        [
            ("• Autonomy:", "The generative process consists of autonomous modules P(X_i | PA_i) that neither inform nor influence one another."),
            ("• Modularity:", "Intervening on one mechanism (e.g., lighting or vehicle type) leaves other mechanisms invariant."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_BLUE_BG, title_size=12, body_size=10,
    )
    add_card(
        s5, 0.35, 3.05, 4.45, 2.10,
        "Sparse Mechanism Shift (SMS) Hypothesis",
        [
            ("• Localized Shifts:", "Real-world distribution shifts affect only a sparse subset of modules in the causal factorization."),
            ("• Practical Consequence:", "Entangled models break globally under shift; disentangled causal architectures preserve invariant modules."),
        ],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=12, body_size=10,
    )
    add_picture_fit(s5, assets["s5"], 4.92, 0.88, 4.75, 4.25)

    # --- Slide 6: Causal Representation Learning & Modular Inductive Biases ---
    s6 = add_content_slide_from_chrome(prs, clean_chrome, "Part I — Causal Representation Learning & Modular Inductive Biases", 6)
    add_card(
        s6, 0.35, 0.85, 4.35, 4.30,
        "From Raw Pixels to Reusable Modules",
        [
            ("• The CRL Challenge:", "Real-world video X = G(S_1..S_n) mixes causal variables at the pixel level—abstract variables S_i must be learned from raw data."),
            ("• Object-Centric Modularity:", "Slot-based representations decompose scenes into distinct entities that mirror physical modularity and permit separate interventions."),
            ("• Transferable Mechanisms:", "Sharing modular heads across tasks pools statistical strength instead of re-learning per context."),
            ("• Augmentations as Interventions:", "Geometry-preserving perturbations act as artificial interventions enforcing invariance to nuisance factors."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_SLATE_BG, title_size=12, body_size=10,
    )
    add_picture_fit(s6, assets["s6"], 4.82, 0.90, 4.85, 4.20)

    # --- Slide 7: TACO Problem Formulation & Causal Graph ---
    s7 = add_content_slide_from_chrome(prs, clean_chrome, "Part II — TACO Problem Formulation & Causal Graph", 7)
    add_card(
        s7, 0.35, 0.85, 4.35, 4.30,
        "Egocentric Traffic Activity Recognition",
        [
            ("• Input Clip:", "16 RGB frames X ∈ R^(B×16×3×256×768) from a front-facing ego camera."),
            ("• Weak Supervision Only:", "64 multi-label (O, M) atomic activities + 4 Ego actions + coarse BG mask; NO bounding boxes or tracking IDs."),
            ("• Fork Confounder Z:", "Town layout, road style, Ego maneuver, and static BG jointly bias object presence (Z -> O) and trajectory priors (Z -> M)."),
            ("• Video Collider X:", "Pixel rendering X = g(O, M, Z) opens paths between O, M, Z—entangling standard classifiers."),
        ],
        accent_rgb=RGB_ORANGE, bg_rgb=RGB_SLATE_BG, title_size=12, body_size=10,
    )
    add_picture_fit(s7, assets["s7"], 4.82, 0.90, 4.85, 4.20)

    # --- Slide 8: ICM-Guided Motion x Object Factorization ---
    s8 = add_content_slide_from_chrome(prs, clean_chrome, "Part II — ICM-Guided Motion × Object Factorization", 8)
    add_card(
        s8, 0.35, 0.85, 4.50, 2.75,
        "Baseline: 64 Entangled Class Slots",
        [
            ("• Isolated Learning:", "Allocates 64 separate slots (48 vehicle + 16 pedestrian), one per (Object, Motion) pair."),
            ("• Data Starvation:", "Rare combinations (e.g., bikes on uncommon trajectories) receive minimal training signal."),
            ("• Confounder Leakage:", "No separation between static background, ego motion, and local object appearance."),
        ],
        accent_rgb=RGB_SLATE, bg_rgb=RGB_SLATE_BG, title_size=12, body_size=10.5,
    )
    add_card(
        s8, 5.10, 0.85, 4.55, 2.75,
        "Causal v2: 20 Shared Motion Slots (ICM)",
        [
            ("• Motion Mechanism P(M):", "20 trajectory slots (12 vehicle + 8 pedestrian) invariant to object type and count."),
            ("• Object Mechanism P(O | M):", "Shared heads (veh_obj_head 4-way, ped_obj_head 2-way) conditioned on attention-pooled appearance."),
            ("• Spatiotemporal Pointer R_m:", "Slot attention mask links Motion and Object to the exact same actor without bboxes."),
        ],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=12, body_size=10.5,
    )
    add_kpi_pill(s8, 0.35, 3.85, 2.90, 1.25, "3–4× Data / Slot", "Car & Bike share 12 vehicle\nmotion slots (64 → 20 slots)", RGB_BLUE, RGB_BLUE_BG)
    add_kpi_pill(s8, 3.55, 3.85, 2.90, 1.25, "12× Sharing", "One veh_obj_head shared across\nall 12 vehicle trajectories", RGB_ORANGE, RGB_ORANGE_BG)
    add_kpi_pill(s8, 6.75, 3.85, 2.90, 1.25, "8× Sharing", "One ped_obj_head shared across\nall 8 crosswalk trajectories", RGB_TEAL, RGB_TEAL_BG)

    # --- Slide 9: Architecture Diff (Baseline vs Causal Motion-Slot) ---
    s9 = add_content_slide_from_chrome(prs, clean_chrome, "Part II — Architecture Diff: Baseline vs. Causal Motion-Slot", 9)
    add_picture_fit(s9, assets["s9"], 0.35, 0.78, 9.30, 2.95)
    # 4 concise callouts along the bottom
    diffs = [
        ("1. conv3d_obj (No PE)", "Position-free appearance branch pooled via slot attention.", RGB_ORANGE),
        ("2. 4D Geom Encoder", "Recovers mass, peak, area & temporal span per slot.", RGB_ORANGE),
        ("3. ContextDeconfounder", "Projects out global context U(S_bg, ego_x) via gated proj.", RGB_ORANGE),
        ("4. Factorized Head", "Computes P(M) & P(O|M) fused by exact Log-Odds.", RGB_TEAL),
    ]
    for i, (t, b, col) in enumerate(diffs):
        add_card(s9, 0.35 + i * 2.36, 3.82, 2.24, 1.38, t, [("", b)], accent_rgb=col, bg_rgb=RGB_SLATE_BG, title_size=10.5, body_size=9.2)

    # --- Slide 10: Core Causal Modules: Key Ideas ---
    s10 = add_content_slide_from_chrome(prs, clean_chrome, "Part II — Core Causal Modules: Key Ideas", 10)
    add_card(
        s10, 0.35, 0.88, 2.95, 4.25,
        "1. ContextDeconfounder",
        [
            ("Problem:", "Slot vectors absorb road/town background and ego turning cues (confounder Z), triggering false alarms."),
            ("Core Idea:", "Summarize context U from detached BG slot S_bg and Ego feature e, then subtract its gated projection from both Motion and Object slots."),
            ("Effect:", "Forces slot features orthogonal to static BG and suppresses ego-conditioned false positives."),
        ],
        accent_rgb=RGB_ORANGE, bg_rgb=RGB_ORANGE_BG, title_size=12, body_size=10,
    )
    add_card(
        s10, 3.52, 0.88, 2.95, 4.25,
        "2. 4D Attention Geometry",
        [
            ("Problem:", "Normalized attention pooling averages pixel features to sum=1, erasing object count and duration cues."),
            ("Core Idea:", "Extract 4 lightweight statistics directly from unnormalized attention volume: mean mass, peak intensity, active area, and temporal span."),
            ("Effect:", "Preserves spatial-temporal extent so the shared head cleanly separates single (c/b/p) from group+ (c+/b+/p+)."),
        ],
        accent_rgb=RGB_BLUE, bg_rgb=RGB_BLUE_BG, title_size=12, body_size=10,
    )
    add_card(
        s10, 6.70, 0.88, 2.95, 4.25,
        "3. Exact Log-Odds Fusion",
        [
            ("Problem:", "Multiplying probabilities directly causes numerical instability and vanishing gradients near 0 or 1."),
            ("Core Idea:", "Combine Motion logit a and Object logit b directly in log-odds space using -logsumexp(-a, -b, -(a+b)) so sigmoid equals P(M)·P(O|M)."),
            ("Effect:", "Exact probabilistic identity, NaN-free training, and Soft-AND gradients focusing on the weaker branch."),
        ],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=12, body_size=10,
    )

    # --- Slide 11: Quantitative Results on TACO Val (953 Clips) ---
    s11 = add_content_slide_from_chrome(prs, clean_chrome, "Part III — Quantitative Results on TACO Val (953 Clips)", 11)
    add_kpi_pill(s11, 0.35, 0.80, 2.95, 0.90, "49.54% → 58.24%", "Overall Joint mAP@50 (+8.70%)", RGB_TEAL, RGB_TEAL_BG)
    add_kpi_pill(s11, 3.52, 0.80, 2.95, 0.90, "+9.8% / +13.7%", "Rare Bike (b) & Bike+ (b+) Gains", RGB_ORANGE, RGB_ORANGE_BG)
    add_kpi_pill(s11, 6.70, 0.80, 2.95, 0.90, "58.2% → 58.4%", "Invariant under do(Z) Context Swap*", RGB_BLUE, RGB_BLUE_BG)
    add_picture_fit(s11, assets["s11"], 0.35, 1.76, 9.30, 3.10)

    tb_note = s11.shapes.add_textbox(Inches(0.35), Inches(4.92), Inches(9.30), Inches(0.32))
    p_note = tb_note.text_frame.paragraphs[0]
    r_note = p_note.add_run()
    r_note.text = "*Test 3a Latent Context Swap do(Z) on 953 clips: Ego Accuracy drops 90.1% → 28.6%, while Motion mAP (80.2% → 80.5%) & Joint mAP (58.2% → 58.4%) stay invariant."
    r_note.font.name = "Arial"
    r_note.font.size = Pt(8.5)
    r_note.font.italic = True
    r_note.font.color.rgb = RGB_GRAY

    # --- Slide 12: Visual Proof — Motion Invariance Across Vehicle Types ---
    s12 = add_content_slide_from_chrome(prs, clean_chrome, "Part III — Visual Proof: Motion Invariance Across Vehicle Types", 12)
    img_story1 = VISUAL_STORIES_DIR / "story1_icm_same_trajectory_car_vs_bike.png"
    img_tsne = VISUAL_STORIES_DIR / "oneshot_2_tsne_car_vs_bike_trajectories.png"

    add_card(
        s12, 0.35, 0.82, 4.55, 0.82,
        "Same Trajectory Slot Tracks Car & Bike",
        [("", "Motion Slot #3 (z2-z1) localizes both Car (#80) & Bike (#150); Baseline misses Bike (0.00 vs. 1.00).")],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=11, body_size=9.2,
    )
    add_card(
        s12, 5.10, 0.82, 4.55, 0.82,
        "Zero-Shot Car → Bike Alignment (30.0% → 95.1%)",
        [("", "Car (●, n=746) & Bike (▲, n=350) overlap per trajectory in Causal v2 vs. type-entangled Baseline.")],
        accent_rgb=RGB_ORANGE, bg_rgb=RGB_ORANGE_BG, title_size=11, body_size=9.2,
    )
    add_picture_fit(s12, img_story1, 0.35, 1.72, 4.55, 3.45)
    add_picture_fit(s12, img_tsne, 5.10, 1.72, 4.55, 3.45)

    # --- Slide 13: Theory-to-Practice Mapping & Takeaway ---
    s13 = add_content_slide_from_chrome(prs, clean_chrome, "Part III — Theory-to-Practice Mapping & Takeaway", 13)
    map_shape = s13.shapes.add_table(6, 3, Inches(0.35), Inches(0.82), Inches(9.30), Inches(3.40))
    mtbl = map_shape.table
    mtbl.columns[0].width = Inches(2.60)
    mtbl.columns[1].width = Inches(3.45)
    mtbl.columns[2].width = Inches(3.25)

    m_headers = ["Theory (Schölkopf et al., 2021)", "Realization in Causal Motion-Slot", "Observed Evidence (953 Val Clips)"]
    m_rows = [
        ["Independent Causal Mechanisms (ICM)", "20 Shared Motion Slots + Shared Object Heads bridged by attention R_m", "Overall mAP: 49.54% → 58.24% (+8.70%); Rare Bike+: 57.3% → 71.0%"],
        ["Reusable Modules across Domains/Tasks", "Trajectory mechanism shared across Car & Bike; position-free conv3d_obj", "Zero-shot Car → Bike probe: 30.00% → 95.14% (+65.14%)"],
        ["Confounder Removal & Interventions", "Dedicated BG Slot + ContextDeconfounder (S_bg, ego_x) + orth/cf/ego_var losses", "Ego FA Gap -50%; BG FA Gap -59%; do(Z) swap leaves mAP invariant"],
        ["Object-Centric Bottlenecks from Raw Video", "Slot Attention + 4D AttentionGeometryEncoder preserving scale & span", "Clean single vs. group+ separation; cardinality swap 38.0% → 26.3%"],
        ["Data Augmentation as Interventions", "Temporally consistent GPU ColorJitter, Grayscale & Random Erasing", "Robust local visual features without distorting motion geometry"],
    ]
    for c_i, h in enumerate(m_headers):
        style_table_cell(mtbl.cell(0, c_i), h, RGB_BLUE, RGB_WHITE, bold=True, size=9.8, align=PP_ALIGN.CENTER)
    for r_i, row in enumerate(m_rows, start=1):
        bg = RGB_WHITE if r_i % 2 == 1 else RGB_SLATE_BG
        for c_i, val in enumerate(row):
            style_table_cell(mtbl.cell(r_i, c_i), val, bg, RGB_DARK, bold=(c_i == 0), size=9.0)

    add_card(
        s13, 0.35, 4.32, 9.30, 0.90,
        "Key Takeaway & Ongoing Work",
        [("Summary:", "Embedding ICM & deconfounding into Slot Attention substantially improves accuracy, data efficiency, and intervention invariance. Next: pixel-level BG intervention & 3-factor World-Tube geometry.")],
        accent_rgb=RGB_TEAL, bg_rgb=RGB_TEAL_BG, title_size=10.5, body_size=9.2,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {len(prs.slides)}-slide presentation -> {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
