#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisDrone_DetectionBench — Train Baseline + Proposed Sequentially & Evaluate
#
# Supports: local, kaggle, colab (auto-detected if omitted)
# Supports: Single GPU or Multi-GPU DDP via torchrun (auto-detected via nvidia-smi)
#
# Usage:
#   bash VisDrone_DetectionBench/train_baseline_proposed.sh          # auto-detect env
#   bash VisDrone_DetectionBench/train_baseline_proposed.sh kaggle   # Kaggle
#   bash VisDrone_DetectionBench/train_baseline_proposed.sh colab    # Colab
#   bash VisDrone_DetectionBench/train_baseline_proposed.sh local    # Local
#
# Optional env vars:
#   EXTRA_ARGS="--cfg-options train_cfg.max_epochs=50"
#   SKIP_EVAL=1
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# 1. Detect or read target environment (local | kaggle | colab)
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

BASE_CFG="VisDrone_DetectionBench/configs/baseline_${ENV_NAME}.yaml"
PROP_CFG="VisDrone_DetectionBench/configs/proposed_${ENV_NAME}.yaml"
BASE_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_baseline_${ENV_NAME}"
PROP_DIR="${REPO_ROOT}/work_dirs/visdrone_bench_proposed_${ENV_NAME}"

# 2. Detect GPU count
NPROC=1
if command -v nvidia-smi >/dev/null 2>&1; then
  NPROC=$(nvidia-smi -L | wc -l | tr -d ' ')
  [[ -z "${NPROC}" || "${NPROC}" -lt 1 ]] && NPROC=1
fi

run_train() {
  local cfg="$1"
  if [[ "${NPROC}" -gt 1 ]]; then
    # shellcheck disable=SC2086
    torchrun --standalone --nproc_per_node="${NPROC}" BaseModel/scripts/train.py --config "${cfg}" ${EXTRA_ARGS:-}
  else
    # shellcheck disable=SC2086
    python BaseModel/scripts/train.py --config "${cfg}" ${EXTRA_ARGS:-}
  fi
}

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

echo "======================================================================"
echo "Environment : ${ENV_NAME}"
echo "GPUs        : ${NPROC}"
echo "Baseline    : ${BASE_CFG}"
echo "Proposed    : ${PROP_CFG}"
echo "======================================================================"

echo ""
echo "======================================================================"
echo "[1/4] Training Baseline (BenchBaselineYOLO11n) on ${NPROC} GPU(s) ..."
echo "======================================================================"
run_train "${BASE_CFG}"

echo ""
echo "======================================================================"
echo "[2/4] Training Proposed (BenchSlotDeformHRYOLO11n) on ${NPROC} GPU(s) ..."
echo "======================================================================"
run_train "${PROP_CFG}"

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[DONE] Training finished (SKIP_EVAL=1)."
  exit 0
fi

BASE_CKPT="$(pick_ckpt "${BASE_DIR}")"
PROP_CKPT="$(pick_ckpt "${PROP_DIR}")"

if [[ -n "${BASE_CKPT}" && -e "${TEST_LMDB}" ]]; then
  echo ""
  echo "======================================================================"
  echo "[3/4] Evaluating Baseline on ${TEST_LMDB} (DetectionBench protocol) ..."
  echo "  Checkpoint: ${BASE_CKPT}"
  echo "======================================================================"
  python VisDrone_DetectionBench/infer.py \
    --source basemodel \
    --config "${BASE_CFG}" \
    --checkpoint "${BASE_CKPT}" \
    --lmdb "${TEST_LMDB}" \
    --save-vis 5 \
    --output-dir "${BASE_DIR}/eval_test"
else
  echo "[WARN] Skipping Baseline eval (ckpt='${BASE_CKPT}', test_lmdb='${TEST_LMDB}')"
fi

if [[ -n "${PROP_CKPT}" && -e "${TEST_LMDB}" ]]; then
  echo ""
  echo "======================================================================"
  echo "[4/4] Evaluating Proposed on ${TEST_LMDB} (DetectionBench protocol) ..."
  echo "  Checkpoint: ${PROP_CKPT}"
  echo "======================================================================"
  python VisDrone_DetectionBench/infer.py \
    --source basemodel \
    --config "${PROP_CFG}" \
    --checkpoint "${PROP_CKPT}" \
    --lmdb "${TEST_LMDB}" \
    --save-vis 5 \
    --output-dir "${PROP_DIR}/eval_test"
else
  echo "[WARN] Skipping Proposed eval (ckpt='${PROP_CKPT}', test_lmdb='${TEST_LMDB}')"
fi

echo ""
echo "[DONE] Baseline & Proposed training + evaluation complete!"
