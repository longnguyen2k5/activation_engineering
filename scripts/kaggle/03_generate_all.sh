#!/bin/bash
# ==============================================================================
# scripts/kaggle/03_generate_all.sh
# Bước 3: Sinh responses đa mức Strength trên toàn bộ các bài test
# Tối ưu hóa: Nạp model 1 lần duy nhất + Length-Sorted Dynamic Batching (KHÔNG truncation)
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
STRENGTHS=${3:-"0.0,0.5,1.0,1.5,2.0,2.5,3.0"}
BATCH_SIZE=16
MAX_BATCH_TOKENS=4096
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

MATRIX_PATH="data/alpha_steering/${NICKNAME}/steering_matrix.pt"
RESPONSES_DIR="data/responses/alpha_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK KIỂM THỬ"
echo "Model           : ${MODEL_NAME}"
echo "Nickname        : ${NICKNAME}"
echo "Dải Strength    : ${STRENGTHS}"
echo "Max Batch Size  : ${BATCH_SIZE} (Dynamic tokens=${MAX_BATCH_TOKENS}, KHÔNG truncation)"
echo "Kiểu dữ liệu    : ${DTYPE} (FP16)"
echo "Thiết bị        : ${DEVICE} (Dual T4 x 2)"
echo "Thư mục lưu     : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$MATRIX_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file ma trận W: ${MATRIX_PATH}"
    echo "Vui lòng chạy 02_calc_refusal_and_matrix.sh trước."
    exit 1
fi

python scripts/alpha_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --matrix_path "$MATRIX_PATH" \
    --run_all_benchmarks \
    --nickname "$NICKNAME" \
    --responses_dir "$RESPONSES_DIR" \
    --strengths "$STRENGTHS" \
    --batch_size "$BATCH_SIZE" \
    --max_batch_tokens "$MAX_BATCH_TOKENS" \
    --sort_by_length \
    --show_progress \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --device "$DEVICE" \
    --dtype "$DTYPE"

echo -e "\n================================================================================"
echo "[HOÀN TẤT BƯỚC 3] Đã sinh toàn bộ responses tại: ${RESPONSES_DIR}"
echo "================================================================================"
