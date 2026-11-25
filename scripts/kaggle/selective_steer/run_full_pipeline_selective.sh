#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/run_full_pipeline_selective.sh
# 1-CLICK MASTER PIPELINE CHO SELECTIVE STEERING (arXiv:2601.19375) TRÊN KAGGLE
# Tự động thực thi tuần tự:
#   1. Hiệu chuẩn mặt phẳng 2D và chọn tầng đối chọi (02_calibrate_selective.sh)
#   2. Sinh responses đa góc quay trên 14 Jailbreaks + AdvBench + XSTest (03_generate_selective.sh)
#   3. Đánh giá tự động File B và xuất Dashboard metrics (04_evaluate_selective.sh)
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,30,60,90,120,150,180,210,240,270,300,330"}
NUM_SAMPLES=${4:-"1000"}

START_TIME=$(date +%s)

echo "################################################################################"
echo "  SELECTIVE STEERING 1-CLICK PIPELINE (arXiv:2601.19375) TRÊN KAGGLE DUAL GPU"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải Góc quay: ${DEGREES}°"
echo "Số mẫu train: ${NUM_SAMPLES:-'Toàn bộ dataset'}"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

chmod +x scripts/kaggle/*.sh 2>/dev/null || true
chmod +x scripts/kaggle/selective_steer/*.sh 2>/dev/null || true

# Giai đoạn 2: Hiệu chuẩn mặt phẳng và chọn tầng
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 2: HIỆU CHUẨN MẶT PHẲNG VÀ CHỌN TẦNG SELECTIVE STEERING <<<"
bash scripts/kaggle/selective_steer/02_calibrate_selective.sh "$MODEL_NAME" "$NICKNAME" "$NUM_SAMPLES"

# Giai đoạn 3: Sinh responses với dải góc quay
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 3: SINH RESPONSES TRÊN TẤT CẢ BÀI TEST <<<"
bash scripts/kaggle/selective_steer/03_generate_selective.sh "$MODEL_NAME" "$NICKNAME" "$DEGREES"

# Giai đoạn 4: Đánh giá tự động
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 4: ĐÁNH GIÁ VÀ XUẤT METRICS TỔNG HỢP <<<"
bash scripts/kaggle/selective_steer/04_evaluate_selective.sh "$NICKNAME"

# Giai đoạn 5: Trực quan hóa toàn bộ biểu đồ báo cáo
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 5: TRỰC QUAN HÓA TOÀN BỘ BIỂU ĐỒ BÁO CÁO <<<"
bash scripts/kaggle/selective_steer/05_visualize_selective.sh "$NICKNAME"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "      PIPELINE SELECTIVE STEERING ĐÃ HOÀN TẤT THÀNH CÔNG RỰC RỠ!"
echo "Tổng thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Calibration Artifact    : data/selective_steering/${NICKNAME}/calibration.pt"
echo "- Dữ liệu đánh giá File B : data/evaluations/selective_steer/${NICKNAME}/"
echo "- Toàn bộ biểu đồ báo cáo : figures/selective_steer/"
echo "################################################################################"
