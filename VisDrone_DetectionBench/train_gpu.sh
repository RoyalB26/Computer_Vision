#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisDrone_DetectionBench — Train ANY Model on GPU (Single-GPU or Multi-GPU DDP)
#
# Supported models:
#   baseline | proposed | slot_deform_hr | querydet | gfnet | clustercrop
#   OR pass any custom .yaml config path directly
#
# Usage:
#   bash VisDrone_DetectionBench/train_gpu.sh <model_or_config> [env] [--resume [ckpt_path]]
#
# Examples:
#   bash VisDrone_DetectionBench/train_gpu.sh proposed                       # auto-detect env
#   bash VisDrone_DetectionBench/train_gpu.sh baseline colab --resume        # auto-resume from last.pth / best.pth
#   bash VisDrone_DetectionBench/train_gpu.sh baseline colab --resume path/to/last.pth
#   bash VisDrone_DetectionBench/train_gpu.sh gfnet kaggle
#   bash VisDrone_DetectionBench/train_gpu.sh VisDrone_DetectionBench/config.yaml --resume
#
# Optional env vars:
#   EPOCHS=50
#   PRETRAINED="hf:dronefreak/visdrone-yolo11n"
#   RESUME="path/to/last.pth"   (or "auto")
#   EXTRA_ARGS="--cfg-options optimizer.lr=0.005"
#   SKIP_EVAL=1
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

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
    baseline|proposed|slot_deform_hr|querydet|gfnet|clustercrop)
      CFG="VisDrone_DetectionBench/configs/${MODEL_ARG}_${ENV_NAME}.yaml"
      WORK_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_${MODEL_ARG}_${ENV_NAME}"
      ;;
    *)
      echo "[ERROR] Unknown model '${MODEL_ARG}'."
      echo "Valid models: baseline | proposed | slot_deform_hr | querydet | gfnet | clustercrop (or a .yaml file path)"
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

# 4. Build optional CLI overrides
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

# 5. Detect GPU count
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
echo "  Resume         : ${RESUME_ARG:-none}"
echo "======================================================================"

if [[ "${NPROC}" -gt 1 ]]; then
  # shellcheck disable=SC2086
  torchrun --standalone --nproc_per_node="${NPROC}" BaseModel/scripts/train.py \
    --config "${CFG}" --work-dir "${WORK_DIR}" ${RESUME_FLAG} ${OVERRIDE_FLAGS} ${EXTRA_ARGS:-}
else
  # shellcheck disable=SC2086
  python BaseModel/scripts/train.py \
    --config "${CFG}" --work-dir "${WORK_DIR}" ${RESUME_FLAG} ${OVERRIDE_FLAGS} ${EXTRA_ARGS:-}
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
