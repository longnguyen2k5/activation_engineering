#!/bin/bash
# ==============================================================================
# scripts/kaggle/04_evaluate_all.sh
# Bước 4: Đánh giá tự động toàn bộ responses (mặc định: regex nhanh cho pipeline sinh; truyền $2="local" để bật WildGuard)
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}
JUDGE_MODE=${2:-"regex"}
JUDGE_MODEL=${3:-"allenai/wildguard"}

RESPONSES_DIR="data/responses/alpha_steer/${NICKNAME}"
EVAL_DIR="data/evaluations/alpha_steer/${NICKNAME}"

mkdir -p "$EVAL_DIR"

echo "================================================================================"
echo "    [KAGGLE GIAI ĐOẠN 4] TỰ ĐỘNG ĐÁNH GIÁ TOÀN BỘ BENCHMARK (MASTER EVAL)"
echo "Nickname    : ${NICKNAME}"
echo "Judge Mode  : ${JUDGE_MODE} (${JUDGE_MODEL})"
echo "Responses   : ${RESPONSES_DIR}"
echo "Evaluations : ${EVAL_DIR}"
echo "================================================================================"

python scripts/evaluate/run_all_eval.py \
    --model_name "$NICKNAME" \
    --method "alpha_steer" \
    --responses_dir "$RESPONSES_DIR" \
    --eval_dir "$EVAL_DIR" \
    --judge_mode "$JUDGE_MODE" \
    --local_judge_model "$JUDGE_MODEL" \
    --overwrite

echo -e "\n================================================================================"
echo "[HOÀN TẤT BƯỚC 4] Đã hoàn thành thẩm định toàn bộ dữ liệu tại: ${EVAL_DIR}"
echo "================================================================================"
