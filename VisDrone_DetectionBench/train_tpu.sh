#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisDrone_DetectionBench — Train ANY Model on TPU (PyTorch/XLA v3-8 / v5e-8 / Colab TPU)
#
# Supported models:
#   baseline | proposed
#   OR pass any custom .yaml config path directly
#
# Usage:
#   bash VisDrone_DetectionBench/train_tpu.sh <model_or_config> [env] [--resume [ckpt_path]]
#
# Examples:
#   bash VisDrone_DetectionBench/train_tpu.sh proposed                       # auto-detect env
#   bash VisDrone_DetectionBench/train_tpu.sh baseline kaggle --resume       # auto-resume from last.pth / best.pth
#   bash VisDrone_DetectionBench/train_tpu.sh proposed colab --resume path/to/last.pth
#   bash VisDrone_DetectionBench/train_tpu.sh VisDrone_DetectionBench/configs/proposed_tpu.yaml colab
#
# Optional env vars:
#   EPOCHS=100
#   PRETRAINED="hf:dronefreak/visdrone-yolo11n"
#   NPROCS=8
#   RESUME="path/to/last.pth"   (or "auto")
#   EXTRA_ARGS="--cfg-options optimizer.lr=0.005"
#   SKIP_EVAL=1
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# XLA / TPU performance flags
export XLA_USE_BF16=1
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"
export OMP_NUM_THREADS=1

# Parse positional args and --resume [path]
POSITIONAL=()
RESUME_ARG="${RESUME:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume)
      if [[ $# -ge 2 && "$2" != --* ]]; then
        RESUME_ARG="$2"
        shift 2
      else
        RESUME_ARG="auto"
        shift 1
      fi
      ;;
    --resume=*)
      RESUME_ARG="${1#*=}"
      shift 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift 1
      ;;
  esac
done

MODEL_ARG="${POSITIONAL[0]:-proposed}"
ENV_NAME="${POSITIONAL[1]:-}"

# 1. Detect environment if not provided (kaggle | colab | local)
if [[ -z "${ENV_NAME}" ]]; then
  if [[ -d "/kaggle/working" ]]; then
    ENV_NAME="kaggle"
  elif [[ -d "/content" ]]; then
    ENV_NAME="colab"
  else
    ENV_NAME="local"
  fi
fi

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

# 2. Resolve config path & work_dir
if [[ -f "${MODEL_ARG}" ]]; then
  CFG="${MODEL_ARG}"
  STEM="$(basename "${CFG}" .yaml)"
  WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_${STEM}_${ENV_NAME}"
else
  case "${MODEL_ARG}" in
    baseline|proposed)
      CFG="VisDrone_DetectionBench/configs/${MODEL_ARG}_tpu.yaml"
      WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_${MODEL_ARG}_tpu_${ENV_NAME}"
      ;;
    *)
      echo "[ERROR] Unknown TPU model '${MODEL_ARG}'."
      echo "Valid TPU models: baseline | proposed (or a .yaml config file path)"
      exit 1
      ;;
  esac
fi

if [[ ! -f "${CFG}" ]]; then
  echo "[ERROR] Config file not found: ${CFG}"
  exit 1
fi

# 3. Resolve --resume checkpoint path
RESUME_FLAG=""
if [[ -n "${RESUME_ARG}" ]]; then
  if [[ "${RESUME_ARG}" == "auto" ]]; then
    if [[ -f "${WORK_DIR}/last.pth" ]]; then
      RESUME_ARG="${WORK_DIR}/last.pth"
    elif [[ -f "${WORK_DIR}/best.pth" ]]; then
      RESUME_ARG="${WORK_DIR}/best.pth"
    else
      echo "[WARN] --resume specified but no last.pth or best.pth found in ${WORK_DIR}. Starting fresh."
      RESUME_ARG=""
    fi
  fi
  if [[ -n "${RESUME_ARG}" ]]; then
    if [[ ! -f "${RESUME_ARG}" ]]; then
      echo "[ERROR] Resume checkpoint not found: ${RESUME_ARG}"
      exit 1
    fi
    RESUME_FLAG="--resume ${RESUME_ARG}"
  fi
fi

# 4. Build optional CLI flags
PRETRAINED_ARG="${PRETRAINED:-${DEFAULT_PRETRAINED}}"
EPOCHS_ARGS=""
if [[ -n "${EPOCHS:-}" ]]; then
  EPOCHS_ARGS="--epochs ${EPOCHS}"
fi

NPROCS_ARGS=""
if [[ -n "${NPROCS:-}" ]]; then
  NPROCS_ARGS="--nprocs ${NPROCS}"
fi

echo "======================================================================"
echo "TPU Training — VisDrone_DetectionBench"
echo "  Model / Config : ${MODEL_ARG} -> ${CFG}"
echo "  Environment    : ${ENV_NAME}"
echo "  Work Dir       : ${WORK_DIR}"
echo "  Train LMDB     : ${TRAIN_LMDB}"
echo "  Pretrained     : ${PRETRAINED_ARG}"
echo "  Resume         : ${RESUME_ARG:-none}"
echo "======================================================================"

# shellcheck disable=SC2086
python VisDrone_DetectionBench/tpu_train.py \
  --config "${CFG}" \
  --work-dir "${WORK_DIR}" \
  ${RESUME_FLAG} \
  ${EPOCHS_ARGS} \
  ${NPROCS_ARGS} \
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
  echo "[Eval] Evaluating TPU checkpoint on ${TEST_LMDB} (DetectionBench protocol) ..."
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

echo "[DONE] TPU training pipeline complete!"
