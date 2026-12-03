#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_inspect_cusum_layers.sh
# 1-Click trên session Kaggle mới tinh (chỉ cần git clone):
# Trích xuất streaming Gram-Schmidt % phần riêng -> chạy CUSUM + Kadane
# -> in bảng chi tiết từng tầng và xuất PNG/JSON/CSV.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
GROUP_PRESET=${3:-"all"}
NUM_SAMPLES=${4:-0}
BATCH_SIZE=${5:-8}
TAU_MODE=${6:-"mean_span"}

echo "================================================================================"
echo "    [KAGGLE CUSUM INSPECTOR] KIỂM TRA CHỌN LAYER BẰNG CUSUM + KADANE"
echo "Model        : ${MODEL_NAME} (${NICKNAME})"
echo "Group Preset : ${GROUP_PRESET}"
echo "Sample Limit : ${NUM_SAMPLES} (0 = FULL 100%)"
echo "Batch Size   : ${BATCH_SIZE}"
echo "Tau Mode     : ${TAU_MODE}"
echo "================================================================================"

python scripts/analysis/inspect_cusum_layers.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --group_preset "$GROUP_PRESET" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --tau_mode "$TAU_MODE" \
    --device "auto" \
    --dtype "float16"
