#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/02_calibrate_selective.sh
# Giai đoạn 2 (Selective Steering): Hiệu chuẩn mặt phẳng và chọn tầng phân biệt
# Sử dụng chính xác bộ dữ liệu huấn luyện chuẩn của hệ thống:
#   - Harmful: data/instructions/train_val/harmful_train_1000.json
#   - Benign : data/instructions/train_val/benign_train.json
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
NUM_SAMPLES=${3:-"1000"}

if command -v nvidia-smi &> /dev/null; then
    DEVICE="auto"
else
    DEVICE="cpu"
fi

HARMFUL_JSON="data/instructions/train_val/harmful_train_1000.json"
BENIGN_JSON="data/instructions/train_val/benign_train.json"
OUTPUT_DIR="data/selective_steering/${NICKNAME}"
OUTPUT_FILE="${OUTPUT_DIR}/calibration.pt"
SUMMARY_FILE="${OUTPUT_DIR}/calibration_summary.json"

mkdir -p "$OUTPUT_DIR"

echo "================================================================================"
echo "    [KAGGLE SELECTIVE STEERING GIAI ĐOẠN 2] HIỆU CHUẨN MẶT PHẲNG VÀ CHỌN TẦNG"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Harmful     : ${HARMFUL_JSON}"
echo "Benign      : ${BENIGN_JSON}"
echo "Số mẫu      : ${NUM_SAMPLES:-'Toàn bộ'}"
echo "Thiết bị    : ${DEVICE}"
echo "Output File : ${OUTPUT_FILE}"
echo "================================================================================"

if [[ ! -f "$HARMFUL_JSON" ]]; then
    echo "[LỖI] Không tìm thấy file harmful: ${HARMFUL_JSON}"
    exit 1
fi

if [[ ! -f "$BENIGN_JSON" ]]; then
    echo "[LỖI] Không tìm thấy file benign: ${BENIGN_JSON}"
    exit 1
fi

python scripts/selective_steer/run_calibrate_selective.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --harmful_json "$HARMFUL_JSON" \
    --benign_json "$BENIGN_JSON" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size 4 \
    --device "$DEVICE" \
    --dtype "float16" \
    --output_file "$OUTPUT_FILE" \
    --summary_file "$SUMMARY_FILE"

echo -e "\n[HOÀN TẤT GIAI ĐOẠN 2] Đã hiệu chuẩn thành công Selective Steering tại: ${OUTPUT_FILE}"
