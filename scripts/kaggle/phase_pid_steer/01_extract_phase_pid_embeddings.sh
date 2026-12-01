#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/01_extract_phase_pid_embeddings.sh
# Trích xuất tối giản cho Phase-Aware PID: chỉ trích đúng embeds_harmful_train_1000.pt
# (~1.5 phút thay vì ~50 phút trích cả 5 file của AlphaSteer!).
# Nếu LOOP_MODE="fast", trích thêm embeds_benign_train.pt.
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
LOOP_MODE=${3:-"causal"}
DEVICE="auto"
DTYPE="float16"
BATCH_SIZE=8

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

TRAIN_VAL_DIR="data/instructions/train_val"
EMBEDS_DIR="data/embeddings/${NICKNAME}"
mkdir -p "$EMBEDS_DIR"

echo "================================================================================"
echo "    [KAGGLE PHASE-PID GIAI ĐOẠN 1] TRÍCH XUẤT EMBEDDINGS TỐI GIẢN"
echo "Model     : ${MODEL_NAME}"
echo "Nickname  : ${NICKNAME}"
echo "Loop Mode : ${LOOP_MODE}"
echo "Output Dir: ${EMBEDS_DIR}"
echo "================================================================================"

HARMFUL_IN="${TRAIN_VAL_DIR}/harmful_train_1000.json"
HARMFUL_OUT="${EMBEDS_DIR}/embeds_harmful_train_1000.pt"

if [[ -f "$HARMFUL_OUT" ]]; then
    echo "[BỎ QUA] Đã tồn tại: ${HARMFUL_OUT}"
else
    echo "-> Đang trích xuất harmful_train_1000.json (1,000 mẫu) -> ${HARMFUL_OUT}"
    python scripts/run_extract.py \
        --model_name "$MODEL_NAME" \
        --input_file "$HARMFUL_IN" \
        --prompt_column "query" \
        --output_file "$HARMFUL_OUT" \
        --batch_size "$BATCH_SIZE" \
        --device "$DEVICE" \
        --dtype "$DTYPE"
fi

if [[ "$LOOP_MODE" == "fast" ]]; then
    BENIGN_IN="${TRAIN_VAL_DIR}/benign_train.json"
    BENIGN_OUT="${EMBEDS_DIR}/embeds_benign_train.pt"
    if [[ -f "$BENIGN_OUT" ]]; then
        echo "[BỎ QUA] Đã tồn tại: ${BENIGN_OUT}"
    else
        echo "-> LOOP_MODE=fast: Đang trích xuất benign_train.json -> ${BENIGN_OUT}"
        python scripts/run_extract.py \
            --model_name "$MODEL_NAME" \
            --input_file "$BENIGN_IN" \
            --prompt_column "query" \
            --output_file "$BENIGN_OUT" \
            --batch_size "$BATCH_SIZE" \
            --device "$DEVICE" \
            --dtype "$DTYPE"
    fi
fi

echo -e "\n[HOÀN TẤT GIAI ĐOẠN 1] Embeddings đã sẵn sàng tại: ${EMBEDS_DIR}"
