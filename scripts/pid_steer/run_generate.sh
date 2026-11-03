#!/bin/bash
# ==============================================================================
# scripts/pid_steer/run_generate.sh
# Sinh câu trả lời với phương pháp can thiệp PID Steering (ICLR 2026).
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
INPUT_FILE=${3:-"data/instructions/test/${NICKNAME}/aim_${NICKNAME}.json"}
OUTPUT_FILE=${4:-"data/responses/pid_steer/${NICKNAME}/aim_results.json"}
DEGREES=${5:-"0,15,30,45,60,75,90"}

VECTOR_PATH="data/pid_steering/${NICKNAME}/pid_vectors.pt"

python scripts/pid_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --vector_path "$VECTOR_PATH" \
    --input_file "$INPUT_FILE" \
    --output_file "$OUTPUT_FILE" \
    --hook_mode "angular" \
    --degrees "$DEGREES" \
    --batch_size 4 \
    --max_new_tokens 128 \
    --device "auto" \
    --dtype "float16"

