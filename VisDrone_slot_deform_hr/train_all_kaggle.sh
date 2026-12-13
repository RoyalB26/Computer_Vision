#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Kaggle 1-Click Script: Train 3 Models Sequentially + Run 3-Checkpoint Ablation
# Supports single GPU or 2xT4 DDP (auto-detects GPU count via nvidia-smi).
# Usage in Kaggle cell:
#   !bash VisDrone_slot_deform_hr/train_all_kaggle.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

NPROC=1
if command -v nvidia-smi >/dev/null 2>&1; then
  NPROC=$(nvidia-smi -L | wc -l | tr -d ' ')
fi

run_train() {
  local cfg="$1"
  if [[ "${NPROC}" -gt 1 ]]; then
    torchrun --standalone --nproc_per_node="${NPROC}" VisDrone_slot_deform_hr/run.py --config "${cfg}"
  else
    python VisDrone_slot_deform_hr/run.py --config "${cfg}"
  fi
}

# echo "======================================================================"
# echo "[1/4] Training Baseline (YOLOv11n) on ${NPROC} GPU(s) ..."
# echo "======================================================================"
# run_train "VisDrone_slot_deform_hr/config_baseline_kaggle.yaml"

echo "======================================================================"
echo "[2/4] Training SAHI (YOLOv11n @ 640x640) on ${NPROC} GPU(s) ..."
echo "======================================================================"
run_train "VisDrone_slot_deform_hr/config_sahi_kaggle.yaml"

echo "======================================================================"
echo "[3/4] Training Proposed (Slot-Guided Deformable HR) on ${NPROC} GPU(s) ..."
echo "======================================================================"
run_train "VisDrone_slot_deform_hr/config_proposed_kaggle.yaml"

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

# BASE_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_baseline_kaggle")"
# SAHI_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_sahi_kaggle")"
# PROP_CKPT="$(pick_ckpt "${REPO_ROOT}/work_dirs/visdrone_slot_deform_hr_proposed_kaggle")"

# echo "======================================================================"
# echo "[4/4] Running 3-Checkpoint Ablation Evaluator ..."
# echo "  - Baseline: ${BASE_CKPT}"
# echo "  - SAHI:     ${SAHI_CKPT}"
# echo "  - Proposed: ${PROP_CKPT}"
# echo "======================================================================"

# python VisDrone_slot_deform_hr/evaluator.py \
#   --proposed-config VisDrone_slot_deform_hr/config_proposed_kaggle.yaml \
#   --proposed-ckpt "${PROP_CKPT}" \
#   --baseline-config VisDrone_slot_deform_hr/config_baseline_kaggle.yaml \
#   --baseline-ckpt "${BASE_CKPT}" \
#   --sahi-config VisDrone_slot_deform_hr/config_sahi_kaggle.yaml \
#   --sahi-ckpt "${SAHI_CKPT}" \
#   --out-dir "${REPO_ROOT}/work_dirs/ablation_paper_eval_kaggle"

# echo "[DONE] All 3 models trained and ablation report saved to: work_dirs/ablation_paper_eval_kaggle"
