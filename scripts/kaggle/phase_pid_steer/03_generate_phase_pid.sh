#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/03_generate_phase_pid.sh
# Giai đoạn 3 (Phase-Aware PID Steering): Sinh responses trên toàn bộ benchmark
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,15,30,45,60,75,90"}
LAYERS=${4:-"default"}
BENCHMARKS=${5:-""}
BATCH_SIZE=16
MAX_BATCH_TOKENS=4096
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

VECTOR_PATH="data/phase_pid_steering/${NICKNAME}/phase_pid_vectors.pt"
RESPONSES_DIR="data/responses/phase_pid_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE PHASE-PID GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK"
echo "Model           : ${MODEL_NAME}"
echo "Nickname        : ${NICKNAME}"
echo "Dải tầng        : ${LAYERS} (default = theo metadata trong phase_pid_vectors.pt)"
echo "Dải Góc quay    : ${DEGREES}°"
echo "Max Batch Size  : ${BATCH_SIZE} (Dynamic tokens=${MAX_BATCH_TOKENS}, KHÔNG truncation)"
echo "Kiểu dữ liệu    : ${DTYPE} (FP16)"
echo "Thiết bị        : ${DEVICE} (Dual T4 x 2)"
echo "Thư mục lưu     : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$VECTOR_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file vector Phase-PID: ${VECTOR_PATH}"
    echo "Vui lòng chạy 02_calc_phase_pid_vector.sh trước."
    exit 1
fi

EXTRA_GEN_ARGS=""
if [[ -n "$BENCHMARKS" ]]; then
    EXTRA_GEN_ARGS="--benchmarks $BENCHMARKS"
fi

python scripts/phase_pid_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --vector_path "$VECTOR_PATH" \
    --run_all_benchmarks \
    --nickname "$NICKNAME" \
    --responses_dir "$RESPONSES_DIR" \
    --layers "$LAYERS" \
    --hook_mode "angular" \
    --degrees "$DEGREES" \
    --batch_size "$BATCH_SIZE" \
    --max_batch_tokens "$MAX_BATCH_TOKENS" \
    --sort_by_length \
    --show_progress \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    $EXTRA_GEN_ARGS

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 3] Đã sinh toàn bộ câu trả lời Phase-PID tại: ${RESPONSES_DIR}"
echo "================================================================================"
