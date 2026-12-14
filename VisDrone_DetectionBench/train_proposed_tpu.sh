#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisDrone_DetectionBench — Dedicated TPU Training Script for Proposed Model
# (BenchSlotDeformHRYOLO11n on PyTorch/XLA TPU v3-8 / v5e-8 / Colab TPU)
#
# Usage:
#   bash VisDrone_DetectionBench/train_proposed_tpu.sh          # auto-detect kaggle/colab/local
#   bash VisDrone_DetectionBench/train_proposed_tpu.sh kaggle   # Kaggle TPU
#   bash VisDrone_DetectionBench/train_proposed_tpu.sh colab    # Colab TPU
#   bash VisDrone_DetectionBench/train_proposed_tpu.sh local    # Local CUDA/CPU dry-run
#
# Optional env vars:
#   EPOCHS=100
#   PRETRAINED="hf:dronefreak/visdrone-yolo11n"
#   EXTRA_ARGS="--cfg-options optimizer.lr=0.005"
#   SKIP_EVAL=0
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# XLA / TPU performance flags
export XLA_USE_BF16=1
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"
export OMP_NUM_THREADS=1

# 1. Detect environment (kaggle | colab | local)
ENV_NAME="${1:-}"
if [[ -z "${ENV_NAME}" ]]; then
  if [[ -d "/kaggle/working" ]]; then
    ENV_NAME="kaggle"
  elif [[ -d "/content" ]]; then
    ENV_NAME="colab"
  else
    ENV_NAME="local"
  fi
fi

CFG="VisDrone_DetectionBench/configs/proposed_tpu.yaml"
WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_proposed_tpu_${ENV_NAME}"

case "${ENV_NAME}" in
  kaggle)
    TRAIN_LMDB="/kaggle/working/train_data.lmdb"
    VAL_LMDB="/kaggle/working/val_data.lmdb"
    TEST_LMDB="/kaggle/working/test_data.lmdb"
    DEFAULT_PRETRAINED="/kaggle/input/models/royalb26/yolov11/pytorch/default/1/yolo11n.pt"
    RAM_MODE="jpeg"
    ;;
  colab)
    TRAIN_LMDB="/content/train_data.lmdb"
    VAL_LMDB="/content/val_data.lmdb"
    TEST_LMDB="/content/test_data.lmdb"
    DEFAULT_PRETRAINED="/content/yolo11n.pt"
    RAM_MODE="jpeg"
    ;;
  local)
    TRAIN_LMDB="D:/apps/Datasets/VisDrone/train_data.lmdb"
    VAL_LMDB="D:/apps/Datasets/VisDrone/val_data.lmdb"
    TEST_LMDB="D:/apps/Datasets/VisDrone/test_data.lmdb"
    DEFAULT_PRETRAINED="yolo11n.pt"
    RAM_MODE="null"
    ;;
  *)
    echo "[ERROR] Unknown environment '${ENV_NAME}'. Expected: kaggle | colab | local"
    exit 1
    ;;
esac

PRETRAINED_ARG="${PRETRAINED:-${DEFAULT_PRETRAINED}}"
EPOCHS_ARGS=""
if [[ -n "${EPOCHS:-}" ]]; then
  EPOCHS_ARGS="--epochs ${EPOCHS}"
fi

echo "======================================================================"
echo "TPU Training — Proposed (BenchSlotDeformHRYOLO11n)"
echo "  Environment : ${ENV_NAME}"
echo "  Config      : ${CFG}"
echo "  Work Dir    : ${WORK_DIR}"
echo "  Train LMDB  : ${TRAIN_LMDB}"
echo "  Pretrained  : ${PRETRAINED_ARG}"
echo "======================================================================"

# shellcheck disable=SC2086
python VisDrone_DetectionBench/tpu_train.py \
  --config "${CFG}" \
  --work-dir "${WORK_DIR}" \
  ${EPOCHS_ARGS} \
  --cfg-options \
    "data.train.dataset.data_root=${TRAIN_LMDB}" \
    "data.val.dataset.data_root=${VAL_LMDB}" \
    "data.train.dataset.ram_mode=${RAM_MODE}" \
    "model.pretrained=${PRETRAINED_ARG}" \
  ${EXTRA_ARGS:-}

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[DONE] TPU training finished (SKIP_EVAL=1)."
  exit 0
fi

CKPT=""
if [[ -f "${WORK_DIR}/best.pth" ]]; then
  CKPT="${WORK_DIR}/best.pth"
elif [[ -f "${WORK_DIR}/last.pth" ]]; then
  CKPT="${WORK_DIR}/last.pth"
fi

if [[ -n "${CKPT}" && -e "${TEST_LMDB}" ]]; then
  echo ""
  echo "======================================================================"
  echo "[Eval] Evaluating Proposed TPU checkpoint on ${TEST_LMDB} ..."
  echo "  Checkpoint: ${CKPT}"
  echo "======================================================================"
  EVAL_DEVICE="cpu"
  if command -v nvidia-smi >/dev/null 2>&1; then
    EVAL_DEVICE="cuda"
  fi
  python VisDrone_DetectionBench/infer.py \
    --source basemodel \
    --config "${CFG}" \
    --checkpoint "${CKPT}" \
    --lmdb "${TEST_LMDB}" \
    --device "${EVAL_DEVICE}" \
    --save-vis 5 \
    --output-dir "${WORK_DIR}/eval_test"
else
  echo "[WARN] Skipping eval (ckpt='${CKPT}', test_lmdb='${TEST_LMDB}')"
fi

echo "[DONE] Proposed TPU training pipeline complete!"
