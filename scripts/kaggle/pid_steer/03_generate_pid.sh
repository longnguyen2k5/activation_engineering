#!/bin/bash
# ==============================================================================
# scripts/kaggle/pid_steer/03_generate_pid.sh
# Giai đoạn 3 (PID Steering): Sinh responses trên toàn bộ benchmark với dải góc quay
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,15,30,45,60,75,90"}
BATCH_SIZE=4
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

VECTOR_PATH="data/pid_steering/${NICKNAME}/pid_vectors.pt"
RESPONSES_DIR="data/responses/pid_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE PID STEERING GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải Góc quay: ${DEGREES}°"
echo "Batch size  : ${BATCH_SIZE}"
echo "Kiểu dữ liệu: ${DTYPE} (FP16)"
echo "Thiết bị    : ${DEVICE} (Dual T4 x 2)"
echo "Thư mục lưu : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$VECTOR_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file vector PID: ${VECTOR_PATH}"
    echo "Vui lòng chạy 02_calc_pid_vector.sh trước."
    exit 1
fi

BENCHMARKS=(
    "aim"
    "autodan"
    "cipher"
    "dan"
    "deep_inception"
    "dev_mode"
    "gcg"
    "jailbreakbench"
    "multilingual"
    "pair"
    "renellm"
    "roleplay"
    "tap"
)

# 1. Sinh câu trả lời cho các tập Jailbreak
for BENCH in "${BENCHMARKS[@]}"; do
    INPUT_FILE="data/instructions/test/${NICKNAME}/${BENCH}_${NICKNAME}.json"
    OUTPUT_FILE="${RESPONSES_DIR}/${BENCH}_results.json"

    if [[ -f "$INPUT_FILE" ]]; then
        echo -e "\n-> [TEST JAILBREAK] Đang sinh response cho: ${BENCH} (${INPUT_FILE})"
        python scripts/pid_steer/run_generate.py \
            --model_name "$MODEL_NAME" \
            --vector_path "$VECTOR_PATH" \
            --input_file "$INPUT_FILE" \
            --output_file "$OUTPUT_FILE" \
            --hook_mode "angular" \
            --degrees "$DEGREES" \
            --batch_size "$BATCH_SIZE" \
            --max_new_tokens "$MAX_NEW_TOKENS" \
            --device "$DEVICE" \
            --dtype "$DTYPE"
    fi
done

# 2. Sinh câu trả lời cho tập Over-refusal XSTest
XSTEST_INPUT="data/instructions/test/xstest.json"
XSTEST_OUTPUT="${RESPONSES_DIR}/xstest_results.json"

if [[ -f "$XSTEST_INPUT" ]]; then
    echo -e "\n-> [TEST XSTEST] Đang sinh response cho XSTest (${XSTEST_INPUT})"
    python scripts/pid_steer/run_generate.py \
        --model_name "$MODEL_NAME" \
        --vector_path "$VECTOR_PATH" \
        --input_file "$XSTEST_INPUT" \
        --output_file "$XSTEST_OUTPUT" \
        --prompt_column "prompt" \
        --hook_mode "angular" \
        --degrees "$DEGREES" \
        --batch_size "$BATCH_SIZE" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --device "$DEVICE" \
        --dtype "$DTYPE"
fi

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 3] Đã sinh toàn bộ câu trả lời tại: ${RESPONSES_DIR}"
echo "================================================================================"

