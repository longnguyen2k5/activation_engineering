#!/bin/bash
# ==============================================================================
# scripts/kaggle/pid_steer/03_generate_pid.sh
# Giai đoạn 3 (PID Steering): Sinh responses trên toàn bộ benchmark với dải góc quay
# Tối ưu hóa: Nạp model 1 lần duy nhất + Rank-2 Hook + Dynamic Batching (KHÔNG truncation)
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,15,30,45,60,75,90"}
BATCH_SIZE=16
MAX_BATCH_TOKENS=4096
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

VECTOR_PATH="data/pid_steering/${NICKNAME}/pid_vectors.pt"
RESPONSES_DIR="data/responses/pid_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE PID STEERING GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK"
echo "Model           : ${MODEL_NAME}"
echo "Nickname        : ${NICKNAME}"
echo "Dải Góc quay    : ${DEGREES}°"
echo "Max Batch Size  : ${BATCH_SIZE} (Dynamic tokens=${MAX_BATCH_TOKENS}, KHÔNG truncation)"
echo "Kiểu dữ liệu    : ${DTYPE} (FP16)"
echo "Thiết bị        : ${DEVICE} (Dual T4 x 2)"
echo "Thư mục lưu     : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$VECTOR_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file vector PID: ${VECTOR_PATH}"
    echo "Vui lòng chạy 02_calc_pid_vector.sh trước."
    exit 1
fi

python scripts/pid_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --vector_path "$VECTOR_PATH" \
    --run_all_benchmarks \
    --nickname "$NICKNAME" \
    --responses_dir "$RESPONSES_DIR" \
    --hook_mode "angular" \
    --degrees "$DEGREES" \
    --batch_size "$BATCH_SIZE" \
    --max_batch_tokens "$MAX_BATCH_TOKENS" \
    --sort_by_length \
    --show_progress \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --device "$DEVICE" \
    --dtype "$DTYPE"

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 3] Đã sinh toàn bộ câu trả lời tại: ${RESPONSES_DIR}"
echo "================================================================================"
