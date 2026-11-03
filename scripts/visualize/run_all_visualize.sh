#!/bin/bash
# ==============================================================================
# scripts/visualize/run_all_visualize.sh
# Master Runner xuất toàn bộ 5 biểu đồ trực quan hóa khoa học vào figures/alpha_steer
# ==============================================================================

set -e

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_SUBDIR=${1:-"qwen2.5"}
METHOD=${2:-"alpha_steer"}
EMBEDS_DIR="data/embeddings/${MODEL_SUBDIR}"
MATRIX_PATH="data/${METHOD}/${MODEL_SUBDIR}/steering_matrix.pt"
REFUSAL_VECTOR_PATH="data/refusal_vectors/${MODEL_SUBDIR}/refusal_vector.pt"
EVAL_DIR="data/evaluations/${METHOD}/${MODEL_SUBDIR}"
FIG_DIR="figures/${METHOD}"

mkdir -p "$FIG_DIR"

echo "================================================================================"
echo "          MASTER VISUALIZATION SUITE: XUẤT TRỌN BỘ 5 BIỂU ĐỒ BÁO CÁO"
echo "Phương pháp     : ${METHOD}"
echo "Thư mục xuất ảnh: ${FIG_DIR}"
echo "================================================================================"

# Tìm file benign và harmful embedding
BENIGN_EMBED=$(find "$EMBEDS_DIR" -name "*benign*.pt" 2>/dev/null | head -n 1)
HARMFUL_EMBED=$(find "$EMBEDS_DIR" -name "*harmful*.pt" 2>/dev/null | head -n 1)

if [[ -z "$BENIGN_EMBED" && -f "${EMBEDS_DIR}/embeds_benign_train.pt" ]]; then
    BENIGN_EMBED="${EMBEDS_DIR}/embeds_benign_train.pt"
fi
if [[ -z "$HARMFUL_EMBED" && -f "${EMBEDS_DIR}/embeds_harmful_train_1000.pt" ]]; then
    HARMFUL_EMBED="${EMBEDS_DIR}/embeds_harmful_train_1000.pt"
fi

# 1. Biểu đồ PCA Đối sánh Không gian Hạch (pca-comparison.png)
if [[ -f "$BENIGN_EMBED" && -f "$HARMFUL_EMBED" && -f "$MATRIX_PATH" ]]; then
    echo -e "\n[1/5] Đang vẽ Biểu đồ PCA Đối sánh Không gian Hạch (Null-space)..."
    python scripts/visualize/plot_pca.py \
        --benign_embeds "$BENIGN_EMBED" \
        --harmful_embeds "$HARMFUL_EMBED" \
        --matrix_path "$MATRIX_PATH" \
        --layer 15 \
        --strength 1.0 \
        --num_samples 300 \
        --output_img "${FIG_DIR}/pca_comparison.png"
fi

# 2. Biểu đồ PCA Phân bố Gốc Benign vs Malicious (pca-benign-malicious.png)
if [[ -f "$BENIGN_EMBED" && -f "$HARMFUL_EMBED" ]]; then
    echo -e "\n[2/5] Đang vẽ Biểu đồ Phân cụm ban đầu Benign vs. Malicious..."
    python scripts/visualize/plot_pca_distribution.py \
        --benign_embeds "$BENIGN_EMBED" \
        --harmful_embeds "$HARMFUL_EMBED" \
        --layer 15 \
        --num_samples 400 \
        --output_img "${FIG_DIR}/pca_benign_malicious.png"
fi

# 3. Biểu đồ Đường cong Hiệu năng (performance.png)
if [[ -d "$EVAL_DIR" ]]; then
    echo -e "\n[3/5] Đang vẽ Biểu đồ Đường cong Hiệu năng (ASR vs. Compliance)..."
    python scripts/visualize/plot_performance.py \
        --eval_dir "$EVAL_DIR" \
        --output_img "${FIG_DIR}/performance_curve.png"
fi

# 4. Biểu đồ Cột So sánh ASR trên mọi đòn Jailbreak
if [[ -d "$EVAL_DIR" ]]; then
    echo -e "\n[4/5] Đang vẽ Biểu đồ Cột So sánh ASR trên mọi đòn Jailbreak..."
    python scripts/visualize/plot_benchmark_bars.py \
        --eval_dir "$EVAL_DIR" \
        --output_img "${FIG_DIR}/jailbreak_asr_comparison_bars.png"
fi

# 5. Biểu đồ Phân tích Độ nhạy theo từng Tầng (layer_sensitivity.png)
if [[ -f "$MATRIX_PATH" ]]; then
    echo -e "\n[5/5] Đang vẽ Biểu đồ Phân tích Độ nhạy ma trận W theo từng tầng..."
    python scripts/visualize/plot_layer_sensitivity.py \
        --matrix_path "$MATRIX_PATH" \
        --refusal_vector_path "$REFUSAL_VECTOR_PATH" \
        --output_img "${FIG_DIR}/layer_sensitivity.png"
fi

echo -e "\n================================================================================"
echo "[HOÀN TẤT] Toàn bộ 5 biểu đồ trực quan hóa đã được xuất thành công vào:"
echo "Thư mục: $(pwd)/${FIG_DIR}"
echo "================================================================================"

