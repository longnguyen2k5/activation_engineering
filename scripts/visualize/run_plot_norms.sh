#!/bin/bash
# ==============================================================================
# scripts/visualize/run_plot_norms.sh
# 1-Click Runner trích xuất và vẽ biểu đồ Activation Norms (SelectiveSteering Style)
# Hỗ trợ tự động trên Kaggle Dual T4 hoặc máy chủ Linux
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
NUM_SAMPLES=${3:-200}
BATCH_SIZE=${4:-4}
DEVICE=${5:-"auto"}

HARMFUL_JSON="data/instructions/train_val/harmful_train.json"
if [[ ! -f "$HARMFUL_JSON" && -f "data/instructions/train_val/harmful_train_1000.json" ]]; then
    HARMFUL_JSON="data/instructions/train_val/harmful_train_1000.json"
fi

BENIGN_JSON="data/instructions/train_val/benign_train.json"
OUTPUT_IMG="figures/analysis/activation_norms_${NICKNAME}.png"
OUTPUT_JSON="data/analysis/activation_norms_${NICKNAME}_stats.json"

echo "================================================================================"
echo "    [VISUALIZE] TRÍCH XUẤT VÀ VẼ ACTIVATION NORMS ACROSS EXTRACTION POINTS"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Số mẫu      : ${NUM_SAMPLES}"
echo "Batch size  : ${BATCH_SIZE}"
echo "Thiết bị    : ${DEVICE}"
echo "Output Image: ${OUTPUT_IMG}"
echo "================================================================================"

python scripts/visualize/plot_activation_norms.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --harmful_json "$HARMFUL_JSON" \
    --benign_json "$BENIGN_JSON" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --dtype "float16" \
    --output_img "$OUTPUT_IMG" \
    --output_json "$OUTPUT_JSON"
