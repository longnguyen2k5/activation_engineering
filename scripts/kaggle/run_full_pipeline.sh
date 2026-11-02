#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_full_pipeline.sh
# MASTER 1-CLICK PIPELINE CHO KAGGLE DUAL GPU T4 x 2 (32GB VRAM)
# Tự động thực thi toàn bộ 5 giai đoạn tuần tự từ A đến Z:
#   1. Extract Embeddings (5 files)
#   2. Compute Refusal Vector & Multi-source Matrix W
#   3. Steered Response Generation (Multi-benchmark, FP16)
#   4. Multi-benchmark Automated Evaluation (Dashboard metrics)
#   5. Full Scientific Visualization Suite (5 high-res publication figures)
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Tự động xác định thư mục gốc của repository (ae_workspace), đảm bảo không bao giờ bị sai thư mục trên Kaggle
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Kiểm tra tính toàn vẹn của thư mục
if [[ ! -d "data/instructions" || ! -d "src" || ! -d "scripts" ]]; then
    echo "[LỖI NGHIÊM TRỌNG] Không tìm thấy các thư mục cốt lõi (data/instructions, src, scripts) tại: $(pwd)"
    echo "Vui lòng đảm bảo bạn đang ở trong thư mục ae_workspace trước khi thực thi!"
    exit 1
fi

# Cấu hình Model mục tiêu (mặc định Qwen2.5-7B, hoặc truyền tham số để đổi sang Llama-3.1-8B)
MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
STRENGTHS=${3:-"0.0,0.5,1.0,1.5,2.0,2.5,3.0"}

START_TIME=$(date +%s)

echo "################################################################################"
echo "        ALPHASTEER END-TO-END PIPELINE TRÊN KAGGLE DUAL GPU T4 x 2"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

# Đảm bảo quyền thực thi cho toàn bộ các script
chmod +x scripts/kaggle/*.sh 2>/dev/null || true
chmod +x scripts/visualize/*.sh 2>/dev/null || true

# --- Giai đoạn 1: Trích xuất Embeddings ---
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 1: TRÍCH XUẤT EMBEDDINGS <<<"
bash scripts/kaggle/01_extract_embeddings.sh "$MODEL_NAME" "$NICKNAME"

# --- Giai đoạn 2: Tính Vector r và Ma trận W ---
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 2: TÍNH VECTOR r VÀ MA TRẬN W <<<"
bash scripts/kaggle/02_calc_refusal_and_matrix.sh "$MODEL_NAME" "$NICKNAME"

# --- Giai đoạn 3: Sinh responses ---
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 3: SINH RESPONSES TRÊN TẤT CẢ BÀI TEST <<<"
bash scripts/kaggle/03_generate_all.sh "$MODEL_NAME" "$NICKNAME" "$STRENGTHS"

# --- Giai đoạn 4: Đánh giá tự động ---
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 4: ĐÁNH GIÁ VÀ XUẤT METRICS TỔNG HỢP <<<"
bash scripts/kaggle/04_evaluate_all.sh "$NICKNAME"

# --- Giai đoạn 5: Trực quan hóa trọn bộ 5 biểu đồ ---
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 5: TRỰC QUAN HÓA TOÀN BỘ 5 BIỂU ĐỒ BÁO CÁO <<<"
bash scripts/kaggle/05_visualize_all.sh "$NICKNAME"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "                 PIPELINE KAGGLE ĐÃ HOÀN TẤT THÀNH CÔNG RỰC RỠ!"
echo "Tổng thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Ma trận can thiệp W : data/alpha_steering/${NICKNAME}/steering_matrix.pt"
echo "- Dữ liệu đánh giá File B : data/evaluations/alpha_steer/${NICKNAME}/"
echo "- Toàn bộ 5 biểu đồ báo cáo: figures/alpha_steer/"
echo "################################################################################"

