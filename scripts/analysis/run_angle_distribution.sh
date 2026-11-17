#!/bin/bash
# ==============================================================================
# scripts/analysis/run_angle_distribution.sh
# 1-Click Runner phân tích phân phối ngưỡng góc (Refusal vs. Over-refusal)
# Hỗ trợ tự động nhận diện Kaggle Input Dataset của bạn.
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PID_EVAL_DIR=${1:-""}
OUTPUT_DIR=${2:-"figures/pid_steer"}

# Nếu người dùng không truyền, kiểm tra đường dẫn Kaggle Dataset mặc định
if [[ -z "$PID_EVAL_DIR" ]]; then
    KAGGLE_PATH="/kaggle/input/datasets/longnguyen2k5/pidsteeroutput/activation_engineering/data/evaluations/pid_steer/qwen2.5"
    if [[ -d "$KAGGLE_PATH" ]]; then
        PID_EVAL_DIR="$KAGGLE_PATH"
    else
        PID_EVAL_DIR="data/evaluations/pid_steer/qwen2.5"
    fi
fi

echo "================================================================================"
echo "    [ANALYSIS] ĐẾM PHÂN PHỐI NGƯỠNG GÓC (REFUSAL VS. OVER-REFUSAL)"
echo "PID Eval Dir: ${PID_EVAL_DIR}"
echo "Output Dir  : ${OUTPUT_DIR}"
echo "================================================================================"

python scripts/analysis/plot_angle_distribution.py \
    --pid_eval_dir "$PID_EVAL_DIR" \
    --output_dir "$OUTPUT_DIR"
