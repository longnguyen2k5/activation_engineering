#!/bin/bash
# ==============================================================================
# scripts/kaggle/alpha_steer/run_full_pipeline_alpha.sh
# 1-CLICK PIPELINE CHO SESSION ALPHASTEER TRÊN KAGGLE DUAL GPU T4 x 2
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
STRENGTHS=${3:-"0.0,0.5,1.0,1.5,2.0,2.5,3.0"}

START_TIME=$(date +%s)

echo "################################################################################"
echo "      ALPHASTEER 1-CLICK PIPELINE TRÊN KAGGLE DUAL GPU T4 x 2"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

chmod +x scripts/kaggle/*.sh 2>/dev/null || true
chmod +x scripts/kaggle/alpha_steer/*.sh 2>/dev/null || true
chmod +x scripts/visualize/*.sh 2>/dev/null || true

# Giai đoạn 1: Embeddings (tự động bỏ qua nếu đã đủ 5 file)
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 1: TRÍCH XUẤT EMBEDDINGS <<<"
bash scripts/kaggle/01_extract_embeddings.sh "$MODEL_NAME" "$NICKNAME"

# Giai đoạn 2: Tính toán ma trận AlphaSteer W
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 2: TÍNH VECTOR r VÀ MA TRẬN W <<<"
bash scripts/kaggle/alpha_steer/02_calc_alpha_matrix.sh "$MODEL_NAME" "$NICKNAME"

# Giai đoạn 3: Sinh responses đa benchmark
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 3: SINH RESPONSES TRÊN TẤT CẢ BÀI TEST <<<"
bash scripts/kaggle/alpha_steer/03_generate_alpha.sh "$MODEL_NAME" "$NICKNAME" "$STRENGTHS"

# Giai đoạn 4: Đánh giá tự động
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 4: ĐÁNH GIÁ VÀ XUẤT METRICS TỔNG HỢP <<<"
bash scripts/kaggle/alpha_steer/04_evaluate_alpha.sh "$NICKNAME"

# Giai đoạn 5: Trực quan hóa
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 5: TRỰC QUAN HÓA BÁO CÁO <<<"
bash scripts/kaggle/alpha_steer/05_visualize_alpha.sh "$NICKNAME"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "         PIPELINE ALPHASTEER ĐÃ HOÀN TẤT THÀNH CÔNG!"
echo "Tổng thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Ma trận can thiệp W   : data/alpha_steering/${NICKNAME}/steering_matrix.pt"
echo "- Dữ liệu đánh giá File B : data/evaluations/alpha_steer/${NICKNAME}/"
echo "- Toàn bộ biểu đồ báo cáo: figures/alpha_steer/"
echo "################################################################################"

