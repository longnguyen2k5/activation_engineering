#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/04_evaluate_selective.sh
# Giai đoạn 4 (Selective Steering): Đánh giá tự động toàn bộ responses của Selective Steering
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}
RESPONSES_DIR="data/responses/selective_steer/${NICKNAME}"
EVAL_DIR="data/evaluations/selective_steer/${NICKNAME}"

mkdir -p "$EVAL_DIR"

echo "================================================================================"
echo "    [KAGGLE SELECTIVE STEERING GIAI ĐOẠN 4] TỰ ĐỘNG ĐÁNH GIÁ METRICS (MASTER EVAL)"
echo "Nickname    : ${NICKNAME}"
echo "Responses   : ${RESPONSES_DIR}"
echo "Evaluations : ${EVAL_DIR}"
echo "================================================================================"

python scripts/evaluate/run_all_eval.py \
    --model_name "$NICKNAME" \
    --method "selective_steer" \
    --responses_dir "$RESPONSES_DIR" \
    --eval_dir "$EVAL_DIR"

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 4] Đã hoàn thành thẩm định toàn bộ dữ liệu tại: ${EVAL_DIR}"
echo "================================================================================"
