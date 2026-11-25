#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/03_generate_selective.sh
# Giai đoạn 3 (Selective Steering): Sinh responses trên toàn bộ benchmark với dải góc quay
# Tối ưu hóa: Nạp model 1 lần + Rank-2 Hook + Dynamic Batching (KHÔNG truncation)
# Mặc định quét 12 góc trọn vòng 360° (step 30°)
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,30,60,90,120,150,180,210,240,270,300,330"}
BATCH_SIZE=16
MAX_BATCH_TOKENS=4096
MAX_NEW_TOKENS=128
DEVICE="auto"
DTYPE="float16"

CALIBRATION_PATH="data/selective_steering/${NICKNAME}/calibration.pt"
RESPONSES_DIR="data/responses/selective_steer/${NICKNAME}"

mkdir -p "$RESPONSES_DIR"

echo "================================================================================"
echo "    [KAGGLE SELECTIVE STEERING GIAI ĐOẠN 3] SINH RESPONSES TRÊN TOÀN BỘ BENCHMARK"
echo "Model           : ${MODEL_NAME}"
echo "Nickname        : ${NICKNAME}"
echo "Dải Góc quay    : ${DEGREES}°"
echo "Max Batch Size  : ${BATCH_SIZE} (Dynamic tokens=${MAX_BATCH_TOKENS}, KHÔNG truncation)"
echo "Kiểu dữ liệu    : ${DTYPE} (FP16)"
echo "Thiết bị        : ${DEVICE}"
echo "Thư mục lưu     : ${RESPONSES_DIR}"
echo "================================================================================"

if [[ ! -f "$CALIBRATION_PATH" ]]; then
    echo "[LỖI] Không tìm thấy file calibration: ${CALIBRATION_PATH}"
    echo "Vui lòng chạy 02_calibrate_selective.sh trước."
    exit 1
fi

python scripts/selective_steer/run_generate_selective.py \
    --model_name "$MODEL_NAME" \
    --calibration_path "$CALIBRATION_PATH" \
    --run_all_benchmarks \
    --nickname "$NICKNAME" \
    --responses_dir "$RESPONSES_DIR" \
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
