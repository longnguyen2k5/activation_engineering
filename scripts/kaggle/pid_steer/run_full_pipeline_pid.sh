#!/bin/bash
# ==============================================================================
# scripts/kaggle/pid_steer/run_full_pipeline_pid.sh
# 1-CLICK PIPELINE CHO SESSION PID STEERING (ICLR 2026) TRÊN KAGGLE DUAL GPU T4 x 2
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,15,30,45,60,75,90"}
LOOP_MODE=${4:-"causal"}
NUM_SAMPLES=${5:-""}

START_TIME=$(date +%s)

echo "################################################################################"
echo "      PID STEERING 1-CLICK PIPELINE (ICLR 2026) TRÊN KAGGLE DUAL GPU T4 x 2"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải Góc quay: ${DEGREES}°"
echo "Chế độ Loop : $(echo "$LOOP_MODE" | tr '[:lower:]' '[:upper:]')"
echo "Số mẫu Loop : ${NUM_SAMPLES:-'Toàn bộ dataset'}"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

chmod +x scripts/kaggle/*.sh 2>/dev/null || true
chmod +x scripts/kaggle/pid_steer/*.sh 2>/dev/null || true
chmod +x scripts/visualize/*.sh 2>/dev/null || true

# Giai đoạn 1: Embeddings (tự động bỏ qua nếu đã đủ file)
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 1: TRÍCH XUẤT EMBEDDINGS <<<"
bash scripts/kaggle/01_extract_embeddings.sh "$MODEL_NAME" "$NICKNAME"

# Giai đoạn 2: Tính toán vector PID Steering
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 2: TÍNH VECTOR CAN THIỆP PID STEERING <<<"
bash scripts/kaggle/pid_steer/02_calc_pid_vector.sh "$MODEL_NAME" "$NICKNAME" "$LOOP_MODE" "$NUM_SAMPLES"

# Giai đoạn 3: Sinh responses với dải góc quay
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 3: SINH RESPONSES TRÊN TẤT CẢ BÀI TEST <<<"
bash scripts/kaggle/pid_steer/03_generate_pid.sh "$MODEL_NAME" "$NICKNAME" "$DEGREES"

# Giai đoạn 4: Đánh giá tự động
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 4: ĐÁNH GIÁ VÀ XUẤT METRICS TỔNG HỢP <<<"
bash scripts/kaggle/pid_steer/04_evaluate_pid.sh "$NICKNAME"

# Giai đoạn 5: Trực quan hóa
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 5: TRỰC QUAN HÓA BÁO CÁO <<<"
bash scripts/kaggle/pid_steer/05_visualize_pid.sh "$NICKNAME"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "         PIPELINE PID STEERING ĐÃ HOÀN TẤT THÀNH CÔNG RỰC RỠ!"
echo "Tổng thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Vector can thiệp PID    : data/pid_steering/${NICKNAME}/pid_vectors.pt"
echo "- Dữ liệu đánh giá File B : data/evaluations/pid_steer/${NICKNAME}/"
echo "- Toàn bộ biểu đồ báo cáo : figures/pid_steer/"
echo "################################################################################"

