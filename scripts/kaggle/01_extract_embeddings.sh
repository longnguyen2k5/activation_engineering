#!/bin/bash
# ==============================================================================
# scripts/kaggle/01_extract_embeddings.sh
# Bước 1: Trích xuất kích hoạt token EOI (-1) cho toàn bộ 5 tệp dữ liệu huấn luyện
# Tối ưu hóa: Dual Nvidia T4 x 2 (32GB VRAM), FP16 Tensor Cores bản địa, batch_size=8
# ==============================================================================

set -e

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEVICE="auto"
DTYPE="float16"
BATCH_SIZE=4
MAX_LENGTH=512

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

TRAIN_VAL_DIR="data/instructions/train_val"
EMBEDS_DIR="data/embeddings/${NICKNAME}"

mkdir -p "$EMBEDS_DIR"

echo "================================================================================"
echo "      [KAGGLE GIAI ĐOẠN 1] TRÍCH XUẤT EMBEDDINGS HOÀN CHỈNH (5 FILES)"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Kiểu dữ liệu: ${DTYPE} (FP16 Tensor Cores cho T4)"
echo "Thiết bị    : ${DEVICE} (Tự động chia qua Dual T4 x 2)"
echo "Batch size  : ${BATCH_SIZE}"
echo "Thư mục lưu : ${EMBEDS_DIR}"
echo "================================================================================"

# Danh sách 5 file train cốt lõi của AlphaSteer
FILES=(
    "benign_train.json"
    "coconot_original.json"
    "coconot_pref.json"
    "harmful_train_1000.json"
    "jailbreak_train.json"
)

for file in "${FILES[@]}"; do
    input_path="${TRAIN_VAL_DIR}/${file}"
    filename="${file%.json}"
    output_path="${EMBEDS_DIR}/embeds_${filename}.pt"

    if [[ ! -f "$input_path" ]]; then
        echo "[CẢNH BÁO] Không tìm thấy file nguồn: ${input_path}, bỏ qua."
        continue
    fi

    if [[ -f "$output_path" ]]; then
        echo "[BỎ QUA] Đã tồn tại file embedding: ${output_path}"
        continue
    fi

    # Xác định đúng tên cột prompt
    if [[ "$file" == *"coconot"* ]]; then
        PROMPT_COL="prompt"
    else
        PROMPT_COL="query"
    fi

    echo -e "\n-> Đang trích xuất: ${file} (Cột text: '${PROMPT_COL}') -> ${output_path}"
    python scripts/run_extract.py \
        --model_name "$MODEL_NAME" \
        --input_file "$input_path" \
        --prompt_column "$PROMPT_COL" \
        --output_file "$output_path" \
        --batch_size "$BATCH_SIZE" \
        --max_length "$MAX_LENGTH" \
        --device "$DEVICE" \
        --dtype "$DTYPE"
done

echo -e "\n================================================================================"
echo "[HOÀN TẤT BƯỚC 1] Toàn bộ embeddings đã được trích xuất sẵn sàng tại: ${EMBEDS_DIR}"
echo "================================================================================"

