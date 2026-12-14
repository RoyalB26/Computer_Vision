#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisDrone_DetectionBench — Train ANY Model on GPU (Single-GPU or Multi-GPU DDP)
#
# Supported models:
#   baseline | proposed | sahi | querydet | p2dense | clustercrop
#   OR pass any custom .yaml config path directly
#
# Usage:
#   bash VisDrone_DetectionBench/train_gpu.sh <model_or_config> [env]
#
# Examples:
#   bash VisDrone_DetectionBench/train_gpu.sh proposed              # auto-detect env
#   bash VisDrone_DetectionBench/train_gpu.sh baseline kaggle       # Kaggle GPU (1x or 2x T4)
#   bash VisDrone_DetectionBench/train_gpu.sh querydet colab        # Colab GPU
#   bash VisDrone_DetectionBench/train_gpu.sh p2dense local         # Local GPU
#   bash VisDrone_DetectionBench/train_gpu.sh VisDrone_DetectionBench/config.yaml
#
# Optional env vars:
#   EPOCHS=50
#   PRETRAINED="hf:dronefreak/visdrone-yolo11n"
#   EXTRA_ARGS="--cfg-options optimizer.lr=0.005"
#   SKIP_EVAL=1
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_ARG="${1:-proposed}"
ENV_NAME="${2:-}"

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
  local)
    TEST_LMDB="D:/apps/Datasets/VisDrone/test_data.lmdb"
    ;;
  kaggle)
    TEST_LMDB="/kaggle/working/test_data.lmdb"
    ;;
  colab)
    TEST_LMDB="/content/test_data.lmdb"
    ;;
  *)
    echo "[ERROR] Unknown environment '${ENV_NAME}'. Expected: local | kaggle | colab"
    exit 1
    ;;
esac

# 2. Resolve config path & work_dir
if [[ -f "${MODEL_ARG}" ]]; then
  CFG="${MODEL_ARG}"
  STEM="$(basename "${CFG}" .yaml)"
  WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_${STEM}"
else
  case "${MODEL_ARG}" in
    baseline|proposed|sahi|querydet|p2dense|clustercrop)
      CFG="VisDrone_DetectionBench/configs/${MODEL_ARG}_${ENV_NAME}.yaml"
      WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_${MODEL_ARG}_${ENV_NAME}"
      ;;
    *)
      echo "[ERROR] Unknown model '${MODEL_ARG}'."
      echo "Valid models: baseline | proposed | sahi | querydet | p2dense | clustercrop (or a .yaml file path)"
      exit 1
      ;;
  esac
fi

if [[ ! -f "${CFG}" ]]; then
  echo "[ERROR] Config file not found: ${CFG}"
  exit 1
fi

# 3. Build optional CLI overrides
CFG_OVERRIDES=()
if [[ -n "${EPOCHS:-}" ]]; then
  CFG_OVERRIDES+=("train_cfg.max_epochs=${EPOCHS}")
fi
if [[ -n "${PRETRAINED:-}" ]]; then
  CFG_OVERRIDES+=("model.pretrained=${PRETRAINED}")
fi

OVERRIDE_FLAGS=""
if [[ ${#CFG_OVERRIDES[@]} -gt 0 ]]; then
  OVERRIDE_FLAGS="--cfg-options ${CFG_OVERRIDES[*]}"
fi

# 4. Detect GPU count
NPROC=1
if command -v nvidia-smi >/dev/null 2>&1; then
  NPROC=$(nvidia-smi -L | wc -l | tr -d ' ')
  [[ -z "${NPROC}" || "${NPROC}" -lt 1 ]] && NPROC=1
fi

echo "======================================================================"
echo "GPU Training — VisDrone_DetectionBench"
echo "  Model / Config : ${MODEL_ARG} -> ${CFG}"
echo "  Environment    : ${ENV_NAME}"
echo "  GPUs           : ${NPROC}"
echo "  Work Dir       : ${WORK_DIR}"
echo "======================================================================"

if [[ "${NPROC}" -gt 1 ]]; then
  # shellcheck disable=SC2086
  torchrun --standalone --nproc_per_node="${NPROC}" BaseModel/scripts/train.py \
    --config "${CFG}" --work-dir "${WORK_DIR}" ${OVERRIDE_FLAGS} ${EXTRA_ARGS:-}
else
  # shellcheck disable=SC2086
  python BaseModel/scripts/train.py \
    --config "${CFG}" --work-dir "${WORK_DIR}" ${OVERRIDE_FLAGS} ${EXTRA_ARGS:-}
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[DONE] Training finished (SKIP_EVAL=1)."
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
  echo "[Eval] Evaluating checkpoint on ${TEST_LMDB} (DetectionBench protocol) ..."
  echo "  Checkpoint: ${CKPT}"
  echo "======================================================================"
  python VisDrone_DetectionBench/infer.py \
    --source basemodel \
    --config "${CFG}" \
    --checkpoint "${CKPT}" \
    --lmdb "${TEST_LMDB}" \
    --device cuda \
    --save-vis 5 \
    --output-dir "${WORK_DIR}/eval_test"
else
  echo "[WARN] Skipping eval (ckpt='${CKPT}', test_lmdb='${TEST_LMDB}')"
fi

echo "[DONE] GPU training pipeline complete!"
