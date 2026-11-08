#!/bin/bash
# ==============================================================================
# scripts/analysis/run_diagnose.sh
# Thực thi phân tích và chẩn đoán lỗi tự động AlphaSteer vs PID Steering trên Linux / Kaggle
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}
ALPHA_TARGET=${2:-"1.5"}
PID_TARGET=${3:-"45.0"}

ALPHA_DIR="data/evaluations/alpha_steer/${NICKNAME}"
PID_DIR="data/evaluations/pid_steer/${NICKNAME}"
OUTPUT_DIR="data/analysis/comparison_${NICKNAME}"

if [[ ! -d "$ALPHA_DIR" && -d "data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct" ]]; then
    ALPHA_DIR="data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct"
fi

echo "================================================================================"
echo "    [RUN DIAGNOSE] KHỞI CHẠY PHÂN TÍCH & CHẨN ĐOÁN LỖI TỰ ĐỘNG"
echo "Nickname     : ${NICKNAME}"
echo "Alpha Target : α = ${ALPHA_TARGET}"
echo "PID Target   : θ = ${PID_TARGET}°"
echo "Output Dir   : ${OUTPUT_DIR}"
echo "================================================================================"

python scripts/analysis/diagnose_failures.py \
    --alpha_eval_dir "$ALPHA_DIR" \
    --pid_eval_dir "$PID_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --alpha_target "$ALPHA_TARGET" \
    --pid_target "$PID_TARGET"

