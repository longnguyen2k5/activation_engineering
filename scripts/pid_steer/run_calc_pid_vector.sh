#!/bin/bash
# ==============================================================================
# scripts/pid_steer/run_calc_pid_vector.sh
# Tính toán vector can thiệp PID Steering (ICLR 2026) với giá trị mặc định chuẩn.
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
LOOP_MODE=${3:-"causal"}

if command -v nvidia-smi &> /dev/null; then
    DEVICE="auto"
else
    DEVICE="cpu"
fi

HARMFUL_EMBEDS="data/embeddings/${NICKNAME}/embeds_harmful_train_1000.pt"
BENIGN_JSON="data/instructions/train_val/benign_train.json"
if [[ ! -f "$BENIGN_JSON" && -f "data/instructions/train/benign_train.json" ]]; then
    BENIGN_JSON="data/instructions/train/benign_train.json"
fi
BENIGN_EMBEDS="data/embeddings/${NICKNAME}/embeds_benign_train.pt"
OUTPUT_FILE="data/pid_steering/${NICKNAME}/pid_vectors.pt"

mkdir -p "data/pid_steering/${NICKNAME}"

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
    --device "$DEVICE" \
    --dtype "float16"

