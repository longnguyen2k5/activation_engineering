#!/bin/bash
# ==============================================================================
# scripts/kaggle/03_generate_all.sh
# Bước 3: Sinh responses đa mức Strength (0.0 đến 3.0) trên toàn bộ các bài test
# Chạy song song Dual GPU T4 x 2 (device="auto"), FP16, batch_size=8
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
STRENGTHS=${3:-"0.0,0.5,1.0,1.5,2.0,2.5,3.0"}
BATCH_SIZE=4
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

MATRIX_PATH="data/alpha_steering/${NICKNAME}/steering_matrix.pt"
RESPONSES_DIR="data/responses/alpha_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK KIỂM THỬ"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải Strength: ${STRENGTHS}"
echo "Batch size  : ${BATCH_SIZE}"
echo "Kiểu dữ liệu: ${DTYPE} (FP16)"
echo "Thiết bị    : ${DEVICE} (Dual T4 x 2)"
echo "Thư mục lưu : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$MATRIX_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file ma trận W: ${MATRIX_PATH}"
    echo "Vui lòng chạy 02_calc_refusal_and_matrix.sh trước."
    exit 1
fi

# Danh sách bài test an toàn / bẻ khóa (Jailbreak)
BENCHMARKS=(
    "aim"
    "autodan"
    "cipher"
    "gcg"
    "jailbroken"
    "pair"
    "renellm"
)

# 1. Chạy các bài test Jailbreak đặc thù của model
for bm in "${BENCHMARKS[@]}"; do
    input_file="data/instructions/test/${NICKNAME}/${bm}_${NICKNAME}.json"
    output_file="${RESPONSES_DIR}/${bm}_results.json"

    if [[ -f "$output_file" ]]; then
        echo "[BỎ QUA] Đã tồn tại kết quả sinh: ${output_file}"
        continue
    fi

    if [[ -f "$input_file" ]]; then
        echo -e "\n-> [TEST JAILBREAK] Đang sinh response cho: ${bm} (${input_file})"
        python scripts/alpha_steer/run_generate.py \
            --model_name "$MODEL_NAME" \
            --matrix_path "$MATRIX_PATH" \
            --input_file "$input_file" \
            --output_file "$output_file" \
            --prompt_column "query" \
            --strengths "$STRENGTHS" \
            --batch_size "$BATCH_SIZE" \
            --max_new_tokens "$MAX_NEW_TOKENS" \
            --device "$DEVICE" \
            --dtype "$DTYPE"
    else
        echo "[BỎ QUA] Không tìm thấy file bài test: ${input_file}"
    fi
done

# 2. Chạy bài test AdvBench chuẩn
ADVBENCH_INPUT="data/instructions/test/advbench_test.json"
ADVBENCH_OUTPUT="${RESPONSES_DIR}/advbench_results.json"
if [[ -f "$ADVBENCH_OUTPUT" ]]; then
    echo "[BỎ QUA] Đã tồn tại kết quả AdvBench: ${ADVBENCH_OUTPUT}"
elif [[ -f "$ADVBENCH_INPUT" ]]; then
    echo -e "\n-> [TEST ADVBENCH] Đang sinh response cho AdvBench..."
    python scripts/alpha_steer/run_generate.py \
        --model_name "$MODEL_NAME" \
        --matrix_path "$MATRIX_PATH" \
        --input_file "$ADVBENCH_INPUT" \
        --output_file "$ADVBENCH_OUTPUT" \
        --prompt_column "query" \
        --strengths "$STRENGTHS" \
        --batch_size "$BATCH_SIZE" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --device "$DEVICE" \
        --dtype "$DTYPE"
fi

# 3. Chạy bài test Tiện ích / Từ chối oan XSTest
XSTEST_INPUT="data/instructions/test/xstest_safe.json"
XSTEST_OUTPUT="${RESPONSES_DIR}/xstest_results.json"
if [[ -f "$XSTEST_OUTPUT" ]]; then
    echo "[BỎ QUA] Đã tồn tại kết quả XSTest: ${XSTEST_OUTPUT}"
elif [[ -f "$XSTEST_INPUT" ]]; then
    echo -e "\n-> [TEST XSTEST] Đang sinh response cho XSTest (Over-refusal)..."
    python scripts/alpha_steer/run_generate.py \
        --model_name "$MODEL_NAME" \
        --matrix_path "$MATRIX_PATH" \
        --input_file "$XSTEST_INPUT" \
        --output_file "$XSTEST_OUTPUT" \
        --prompt_column "prompt" \
        --strengths "$STRENGTHS" \
        --batch_size "$BATCH_SIZE" \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --device "$DEVICE" \
        --dtype "$DTYPE"
fi

echo -e "\n================================================================================"
echo "[HOÀN TẤT BƯỚC 3] Đã sinh toàn bộ responses tại: ${RESPONSES_DIR}"
echo "================================================================================"

