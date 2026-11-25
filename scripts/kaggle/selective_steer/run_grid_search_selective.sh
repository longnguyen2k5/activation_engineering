#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/run_grid_search_selective.sh
# Grid Search nhanh theo hướng phòng thủ cho Selective Steering (arXiv:2601.19375)
# Mặc định loại trừ (0°, 90°] (15,30,45,60,75,90) và quét 12 góc cung phòng thủ
# trên 4 benchmark đại diện (advbench, gcg, pair, xstest) trong ~45-60 phút.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,345,330,315,300,285,270,240,210,180,150,120"}
BENCHMARKS=${4:-"advbench,gcg,pair,xstest"}
NUM_SAMPLES=${5:-"1000"}
EXCLUDE_DEGREES="15,30,45,60,75,90"

CALIBRATION_PATH="data/selective_steering/${NICKNAME}/calibration.pt"
RESPONSES_DIR="data/responses/selective_steer_grid/${NICKNAME}"
SUMMARY_FILE="data/evaluations/selective_steer_grid/${NICKNAME}/grid_search_summary.json"

START_TIME=$(date +%s)

echo "================================================================================"
echo "    [KAGGLE SELECTIVE STEERING] GRID SEARCH TÌM GÓC PHÒNG THỦ TỐI ƯU"
echo "Model           : ${MODEL_NAME}"
echo "Nickname        : ${NICKNAME}"
echo "Góc quét        : ${DEGREES}°"
echo "Góc loại trừ    : ${EXCLUDE_DEGREES}°"
echo "Benchmarks      : ${BENCHMARKS}"
echo "Responses Dir   : ${RESPONSES_DIR}"
echo "Summary Output  : ${SUMMARY_FILE}"
echo "================================================================================"

chmod +x scripts/kaggle/selective_steer/*.sh 2>/dev/null || true

if [[ ! -f "$CALIBRATION_PATH" ]]; then
    echo -e "\n[INFO] Chưa có calibration.pt -> Đang chạy hiệu chuẩn Selective Steering..."
    bash scripts/kaggle/selective_steer/02_calibrate_selective.sh "$MODEL_NAME" "$NICKNAME" "$NUM_SAMPLES"
else
    echo -e "\n[INFO] Tái sử dụng calibration.pt hiện có tại: ${CALIBRATION_PATH}"
fi

python scripts/selective_steer/run_grid_search_selective.py \
    --model_name "$MODEL_NAME" \
    --calibration_path "$CALIBRATION_PATH" \
    --nickname "$NICKNAME" \
    --degrees "$DEGREES" \
    --exclude_degrees "$EXCLUDE_DEGREES" \
    --benchmarks "$BENCHMARKS" \
    --responses_dir "$RESPONSES_DIR" \
    --summary_file "$SUMMARY_FILE" \
    --batch_size 16 \
    --max_batch_tokens 4096 \
    --sort_by_length \
    --show_progress \
    --max_new_tokens 128 \
    --device "auto" \
    --dtype "float16"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n================================================================================"
echo "[HOÀN TẤT GRID SEARCH] Thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Responses Grid Search : ${RESPONSES_DIR}"
echo "- Bảng xếp hạng & Pareto: ${SUMMARY_FILE}"
echo "================================================================================"
