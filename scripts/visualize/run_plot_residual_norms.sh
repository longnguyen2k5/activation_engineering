#!/bin/bash
# ==============================================================================
# scripts/visualize/run_plot_residual_norms.sh
# 1-Click Runner chạy độc lập trên session Kaggle mới (không cần dữ liệu .pt cũ)
# Đo và vẽ Residual Stream L2 Norm (Benign vs. Harmful) trên từng Layer L0..L27
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
NUM_SAMPLES=${3:-0}
BATCH_SIZE=${4:-8}
DEVICE=${5:-"auto"}
DTYPE=${6:-"float16"}

HARMFUL_JSON="data/instructions/train_val/harmful_train_1000.json"
BENIGN_JSON="data/instructions/train_val/benign_train.json"
OUTPUT_IMG="figures/analysis/residual_norms_${NICKNAME}.png"
OUTPUT_JSON="data/analysis/residual_norms_${NICKNAME}_stats.json"
OUTPUT_CSV="data/analysis/residual_norms_${NICKNAME}.csv"

echo "================================================================================"
echo "    [VISUALIZE] ĐO & VẼ RESIDUAL STREAM L2 NORM THEO LAYER (STANDALONE)"
echo "Model       : ${MODEL_NAME} (${NICKNAME})"
echo "Số mẫu      : ${NUM_SAMPLES} (0 = toàn bộ 1,000 harmful + 10,000 benign)"
echo "Batch size  : ${BATCH_SIZE}"
echo "Thiết bị    : ${DEVICE} (${DTYPE})"
echo "Output Image: ${OUTPUT_IMG}"
echo "Output JSON : ${OUTPUT_JSON}"
echo "Output CSV  : ${OUTPUT_CSV}"
echo "================================================================================"

python scripts/visualize/plot_residual_norms.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --harmful_json "$HARMFUL_JSON" \
    --benign_json "$BENIGN_JSON" \
    --show_phases \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --dtype "$DTYPE" \
    --device "$DEVICE" \
    --output_img "$OUTPUT_IMG" \
    --output_json "$OUTPUT_JSON" \
    --output_csv "$OUTPUT_CSV"
