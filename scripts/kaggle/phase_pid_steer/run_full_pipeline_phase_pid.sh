#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/run_full_pipeline_phase_pid.sh
# 1-CLICK PIPELINE CHO PHASE-AWARE PID STEERING (L1..L22) TRÊN KAGGLE DUAL GPU T4 x 2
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
LAYERS=${6:-"1-22"}
JUDGE_MODE=${7:-"regex"}

START_TIME=$(date +%s)

echo "################################################################################"
echo "      PHASE-AWARE PID STEERING 1-CLICK PIPELINE TRÊN KAGGLE DUAL GPU T4 x 2"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải tầng    : ${LAYERS}"
echo "Dải Góc quay: ${DEGREES}°"
echo "Chế độ Loop : $(echo "$LOOP_MODE" | tr '[:lower:]' '[:upper:]')"
echo "Số mẫu Loop : ${NUM_SAMPLES:-'Toàn bộ dataset'}"
echo "Judge Mode  : ${JUDGE_MODE}"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

chmod +x scripts/kaggle/*.sh 2>/dev/null || true
chmod +x scripts/kaggle/phase_pid_steer/*.sh 2>/dev/null || true
chmod +x scripts/visualize/*.sh 2>/dev/null || true

# Giai đoạn 1: Embeddings tối giản cho Phase-PID (~1.5 phút, tự động bỏ qua nếu đã có)
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 1: TRÍCH XUẤT EMBEDDINGS PHASE-PID <<<"
bash scripts/kaggle/phase_pid_steer/01_extract_phase_pid_embeddings.sh "$MODEL_NAME" "$NICKNAME" "$LOOP_MODE"

# Giai đoạn 2: Tính toán vector Phase-Aware PID Steering (mặc định L1..L22)
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 2: TÍNH VECTOR CAN THIỆP PHASE-AWARE PID (${LAYERS}) <<<"
bash scripts/kaggle/phase_pid_steer/02_calc_phase_pid_vector.sh "$MODEL_NAME" "$NICKNAME" "$LOOP_MODE" "$NUM_SAMPLES" "$LAYERS"

# Giai đoạn 3: Sinh responses với dải góc quay
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 3: SINH RESPONSES TRÊN TẤT CẢ BÀI TEST <<<"
bash scripts/kaggle/phase_pid_steer/03_generate_phase_pid.sh "$MODEL_NAME" "$NICKNAME" "$DEGREES" "$LAYERS"

# Giai đoạn 4: Đánh giá tự động
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 4: ĐÁNH GIÁ VÀ XUẤT METRICS TỔNG HỢP <<<"
bash scripts/kaggle/phase_pid_steer/04_evaluate_phase_pid.sh "$NICKNAME" "$JUDGE_MODE"

# Giai đoạn 5: Trực quan hóa
echo -e "\n\n>>> BẮT ĐẦU GIAI ĐOẠN 5: TRỰC QUAN HÓA BÁO CÁO <<<"
bash scripts/kaggle/phase_pid_steer/05_visualize_phase_pid.sh "$NICKNAME"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "         PIPELINE PHASE-AWARE PID STEERING (${LAYERS}) ĐÃ HOÀN TẤT!"
echo "Tổng thời gian thực thi: $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Vector can thiệp        : data/phase_pid_steering/${NICKNAME}/phase_pid_vectors.pt"
echo "- Responses File A        : data/responses/phase_pid_steer/${NICKNAME}/"
echo "- Dữ liệu đánh giá File B : data/evaluations/phase_pid_steer/${NICKNAME}/"
echo "- Toàn bộ biểu đồ báo cáo : figures/phase_pid_steer/"
echo "################################################################################"
