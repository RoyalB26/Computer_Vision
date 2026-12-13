#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Colab 1-Click Script: Train 3 Models Sequentially + Run 3-Checkpoint Ablation
# Usage in Colab cell:
#   !bash VisDrone_slot_deform_hr/train_all_colab.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "======================================================================"
echo "[1/4] Training Baseline (YOLOv11n) ..."
echo "======================================================================"
python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_baseline_colab.yaml

echo "======================================================================"
echo "[2/4] Training SAHI (YOLOv11n @ 640x640) ..."
echo "======================================================================"
python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_sahi_colab.yaml

echo "======================================================================"
echo "[3/4] Training Proposed (Slot-Guided Deformable HR) ..."
echo "======================================================================"
python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_proposed_colab.yaml

pick_ckpt() {
  local dir="$1"
  if [[ -f "${dir}/best.pth" ]]; then
    echo "${dir}/best.pth"
  elif [[ -f "${dir}/last.pth" ]]; then
    echo "${dir}/last.pth"
  else
    echo ""
  fi
}

BASE_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_baseline_colab")"
SAHI_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_sahi_colab")"
PROP_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_proposed_colab")"

echo "======================================================================"
echo "[4/4] Running 3-Checkpoint Ablation Evaluator ..."
echo "  - Baseline: ${BASE_CKPT}"
echo "  - SAHI:     ${SAHI_CKPT}"
echo "  - Proposed: ${PROP_CKPT}"
echo "======================================================================"

python VisDrone_slot_deform_hr/evaluator.py \
  --proposed-config VisDrone_slot_deform_hr/config_proposed_colab.yaml \
  --proposed-ckpt "${PROP_CKPT}" \
  --baseline-config VisDrone_slot_deform_hr/config_baseline_colab.yaml \
  --baseline-ckpt "${BASE_CKPT}" \
  --sahi-config VisDrone_slot_deform_hr/config_sahi_colab.yaml \
  --sahi-ckpt "${SAHI_CKPT}" \
  --out-dir "${REPO_ROOT}/work_dirs/ablation_paper_eval_colab"

echo "[DONE] All 3 models trained and ablation report saved to: work_dirs/ablation_paper_eval_colab"
