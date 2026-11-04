#!/bin/bash
# ==============================================================================
# scripts/kaggle/pid_steer/02_calc_pid_vector.sh
# Giai đoạn 2 (PID Steering): Tính vector PID Steering qua vòng lặp kín Causal Closed-Loop
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
LOOP_MODE=${3:-"causal"}
NUM_SAMPLES=${4:-""}

if command -v nvidia-smi &> /dev/null; then
    DEVICE="auto"
else
    DEVICE="cpu"
fi

EMBEDS_DIR="data/embeddings/${NICKNAME}"
HARMFUL_EMBEDS="${EMBEDS_DIR}/embeds_harmful_train_1000.pt"
BENIGN_JSON="data/instructions/train_val/benign_train.json"
if [[ ! -f "$BENIGN_JSON" && -f "data/instructions/train/benign_train.json" ]]; then
    BENIGN_JSON="data/instructions/train/benign_train.json"
fi
BENIGN_EMBEDS="${EMBEDS_DIR}/embeds_benign_train.pt"
OUTPUT_FILE="data/pid_steering/${NICKNAME}/pid_vectors.pt"

mkdir -p "data/pid_steering/${NICKNAME}"

echo "================================================================================"
echo "    [KAGGLE PID STEERING GIAI ĐOẠN 2] TÍNH TOÁN VECTOR CAN THIỆP PID (ICLR 2026)"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Chế độ      : $(echo "$LOOP_MODE" | tr '[:lower:]' '[:upper:]')"
echo "Số mẫu Loop : ${NUM_SAMPLES:-'Toàn bộ dataset'}"
echo "Thiết bị    : ${DEVICE}"
echo "Output File : ${OUTPUT_FILE}"
echo "================================================================================"

if [[ ! -f "$HARMFUL_EMBEDS" ]]; then
    echo "[LỖI] Không tìm thấy file harmful embeddings: ${HARMFUL_EMBEDS}"
    echo "Vui lòng chạy 01_extract_embeddings.sh trước."
    exit 1
fi

EXTRA_ARGS=""
if [[ -n "$NUM_SAMPLES" ]]; then
    EXTRA_ARGS="--num_samples $NUM_SAMPLES"
fi

python scripts/pid_steer/run_calc_pid_vector.py \
    --model_name "$MODEL_NAME" \
    --harmful_embeds "$HARMFUL_EMBEDS" \
    --benign_json "$BENIGN_JSON" \
    --benign_embeds "$BENIGN_EMBEDS" \
    --output_file "$OUTPUT_FILE" \
    --kp 0.9 \
    --ki 0.01 \
    --kd 0.01 \
    --loop_mode "$LOOP_MODE" \
    --batch_size 16 \
    --device "$DEVICE" \
    --dtype "float16" \
    $EXTRA_ARGS

echo -e "\n[HOÀN TẤT GIAI ĐOẠN 2] Đã tính xong vector PID Steering tại: ${OUTPUT_FILE}"

