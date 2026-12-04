#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_train_phase_selection.sh
# 1-Click trên session Kaggle mới tinh (chỉ cần git clone):
#   - Chạy HOÀN TOÀN trên tập TRAIN (benign_train, harmful_train_1000, borderline_val, jailbreak_train)
#   - Vẽ %h từng mẫu (KHÔNG vẽ V) + So sánh Hồi quy 3 đoạn thẳng trên cả %h và Fisher Ratio.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
GROUP_PRESET=${3:-"train_all"}
NUM_SAMPLES=${4:-0}
BATCH_SIZE=${5:-8}
LOSS=${6:-"huber"}

echo "================================================================================"
echo "    [TRAIN-ONLY PHASE SELECTOR] CHỌN TẦNG ZERO-LEAKAGE (%h vs. FISHER)"
echo "Model        : ${MODEL_NAME} (${NICKNAME})"
echo "Preset       : ${GROUP_PRESET}"
echo "Sample Limit : ${NUM_SAMPLES} (0 = FULL 100%)"
echo "Batch Size   : ${BATCH_SIZE}"
echo "Loss Mode    : ${LOSS}"
echo "================================================================================"

python scripts/analysis/run_train_phase_selection.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --group_preset "$GROUP_PRESET" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --loss "$LOSS" \
    --min_seg_len 3 \
    --device "auto" \
    --dtype "float16"
