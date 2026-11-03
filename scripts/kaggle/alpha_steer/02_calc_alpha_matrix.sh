#!/bin/bash
# ==============================================================================
# scripts/kaggle/alpha_steer/02_calc_alpha_matrix.sh
# Giai đoạn 2 (AlphaSteer): Tính Refusal Vector r và Ma trận AlphaSteer W đa nguồn
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}

if command -v nvidia-smi &> /dev/null; then
    DEVICE="cuda:0"
else
    DEVICE="cpu"
fi

EMBEDS_DIR="data/embeddings/${NICKNAME}"
REFUSAL_VECTOR_PATH="data/refusal_vectors/${NICKNAME}/refusal_vector.pt"
STEERING_MATRIX_PATH="data/alpha_steering/${NICKNAME}/steering_matrix.pt"

mkdir -p "data/refusal_vectors/${NICKNAME}"
mkdir -p "data/alpha_steering/${NICKNAME}"

echo "================================================================================"
echo "    [KAGGLE ALPHASTEER GIAI ĐOẠN 2] TÍNH TOÁN MA TRẬN STEERING W ĐA NGUỒN"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Thiết bị    : ${DEVICE}"
echo "================================================================================"

# 1. Tính toán Refusal Vector r độc lập
echo -e "\n[BƯỚC 2.1] Tính toán Refusal Vector r độc lập..."
python scripts/refusal_vector/run_calc_refusal_vector.py \
    --benign_embeds "${EMBEDS_DIR}/embeds_benign_train.pt" \
    --harmful_embeds "${EMBEDS_DIR}/embeds_harmful_train_1000.pt" \
    --output_file "$REFUSAL_VECTOR_PATH" \
    --device "$DEVICE"

# 2. Tính toán Ma trận W Đa Nguồn (AlphaSteer Null-Space & Ridge Regression)
echo -e "\n[BƯỚC 2.2] Tính toán Ma trận W Đa nguồn Dữ liệu..."
BENIGN_LIST=("${EMBEDS_DIR}/embeds_benign_train.pt")
[[ -f "${EMBEDS_DIR}/embeds_coconot_original.pt" ]] && BENIGN_LIST+=("${EMBEDS_DIR}/embeds_coconot_original.pt")

HARMFUL_LIST=("${EMBEDS_DIR}/embeds_harmful_train_1000.pt")
[[ -f "${EMBEDS_DIR}/embeds_jailbreak_train_1000.pt" ]] && HARMFUL_LIST+=("${EMBEDS_DIR}/embeds_jailbreak_train_1000.pt")

python scripts/alpha_steer/run_calc_matrix.py \
    --model_name "$MODEL_NAME" \
    --benign_embeds "${BENIGN_LIST[@]}" \
    --harmful_embeds "${HARMFUL_LIST[@]}" \
    --refusal_vector_path "$REFUSAL_VECTOR_PATH" \
    --output_file "$STEERING_MATRIX_PATH" \
    --device "$DEVICE"

echo -e "\n[HOÀN TẤT GIAI ĐOẠN 2] Đã lưu ma trận W tại: ${STEERING_MATRIX_PATH}"

