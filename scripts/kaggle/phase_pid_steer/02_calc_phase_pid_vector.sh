#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/02_calc_phase_pid_vector.sh
# Giai đoạn 2 (Phase-Aware PID Steering): Tính vector trên dải tầng mục tiêu (mặc định 1-22)
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
LOOP_MODE=${3:-"causal"}
NUM_SAMPLES=${4:-""}
LAYERS=${5:-"1-22"}

if command -v nvidia-smi &> /dev/null; then
    DEVICE="auto"
else
    DEVICE="cpu"
fi

EMBEDS_DIR="data/embeddings/${NICKNAME}"
HARMFUL_EMBEDS="${EMBEDS_DIR}/embeds_harmful_train_1000.pt"
HARMFUL_JSON="data/instructions/train_val/harmful_train_1000.json"
BENIGN_JSON="data/instructions/train_val/benign_train.json"
if [[ ! -f "$BENIGN_JSON" && -f "data/instructions/train/benign_train.json" ]]; then
    BENIGN_JSON="data/instructions/train/benign_train.json"
fi
BENIGN_EMBEDS="${EMBEDS_DIR}/embeds_benign_train.pt"
OUTPUT_FILE="data/phase_pid_steering/${NICKNAME}/phase_pid_vectors.pt"

mkdir -p "data/phase_pid_steering/${NICKNAME}"

echo "================================================================================"
echo "    [KAGGLE PHASE-PID GIAI ĐOẠN 2] TÍNH VECTOR CAN THIỆP PHASE-AWARE PID"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải tầng    : ${LAYERS}"
echo "Chế độ      : $(echo "$LOOP_MODE" | tr '[:lower:]' '[:upper:]') (Tối ưu backbone + Tự động hiệu chuẩn dấu PCA)"
echo "Số mẫu Loop : ${NUM_SAMPLES:-'Toàn bộ dataset'}"
echo "Thiết bị    : ${DEVICE}"
echo "Output File : ${OUTPUT_FILE}"
echo "================================================================================"

if [[ ! -f "$HARMFUL_EMBEDS" ]]; then
    echo "[LỖI] Không tìm thấy file harmful embeddings: ${HARMFUL_EMBEDS}"
    echo "Vui lòng chạy 01_extract_phase_pid_embeddings.sh trước."
    exit 1
fi

EXTRA_ARGS=""
if [[ -n "$NUM_SAMPLES" ]]; then
    EXTRA_ARGS="--num_samples $NUM_SAMPLES"
fi

python scripts/phase_pid_steer/run_calc_phase_pid_vector.py \
    --model_name "$MODEL_NAME" \
    --harmful_embeds "$HARMFUL_EMBEDS" \
    --harmful_json "$HARMFUL_JSON" \
    --benign_json "$BENIGN_JSON" \
    --benign_embeds "$BENIGN_EMBEDS" \
    --output_file "$OUTPUT_FILE" \
    --layers "$LAYERS" \
    --kp 0.9 \
    --ki 0.01 \
    --kd 0.01 \
    --loop_mode "$LOOP_MODE" \
    --batch_size 16 \
    --max_batch_tokens 4096 \
    --calibrate_sign \
    --probe_degree 30.0 \
    --device "$DEVICE" \
    --dtype "float16" \
    $EXTRA_ARGS

echo -e "\n[HOÀN TẤT GIAI ĐOẠN 2] Đã tính xong vector Phase-Aware PID tại: ${OUTPUT_FILE}"
