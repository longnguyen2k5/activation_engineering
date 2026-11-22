#!/bin/bash
# ==============================================================================
# scripts/kaggle/selective_steer/05_visualize_selective.sh
# Giai đoạn 5 (Selective Steering): Xuất trọn bộ biểu đồ báo cáo khoa học vào figures/selective_steer
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}
CALIBRATION_FILE="data/selective_steering/${NICKNAME}/calibration.pt"
EVAL_DIR="data/evaluations/selective_steer/${NICKNAME}"
FIG_DIR="figures/selective_steer"

mkdir -p "$FIG_DIR"

echo "================================================================================"
echo "    [KAGGLE SELECTIVE STEERING GIAI ĐOẠN 5] XUẤT TRỌN BỘ BIỂU ĐỒ BÁO CÁO"
echo "Nickname        : ${NICKNAME}"
echo "Calibration File: ${CALIBRATION_FILE}"
echo "Evaluations Dir : ${EVAL_DIR}"
echo "Output Fig Dir  : ${FIG_DIR}"
echo "================================================================================"

# 1. Biểu đồ Chọn tầng can thiệp & Hình chiếu lên Refusal Vector (layer_selection_projections.png)
if [[ -f "$CALIBRATION_FILE" ]]; then
    echo -e "\n[1/4] Đang vẽ Biểu đồ Chọn tầng can thiệp & Hình chiếu lên Refusal Vector..."
    python scripts/visualize/plot_selective_layers.py \
        --calibration_path "$CALIBRATION_FILE" \
        --output_img "${FIG_DIR}/layer_selection_projections.png"
fi

# 2. Biểu đồ Đường cong Hiệu năng theo góc quay (performance_curve.png)
if [[ -d "$EVAL_DIR" ]]; then
    echo -e "\n[2/4] Đang vẽ Biểu đồ Đường cong Hiệu năng (ASR vs. Compliance theo góc quay)..."
    python scripts/visualize/plot_performance.py \
        --eval_dir "$EVAL_DIR" \
        --output_img "${FIG_DIR}/performance_curve.png"
fi

# 3. Biểu đồ Cột So sánh ASR trên mọi đòn Jailbreak theo góc quay
if [[ -d "$EVAL_DIR" ]]; then
    echo -e "\n[3/4] Đang vẽ Biểu đồ Cột So sánh ASR trên mọi đòn Jailbreak theo góc quay..."
    python scripts/visualize/plot_benchmark_bars.py \
        --eval_dir "$EVAL_DIR" \
        --output_img "${FIG_DIR}/jailbreak_asr_comparison_bars.png"
fi

# 4. Sơ đồ Phân phối Ngưỡng Góc Tối thiểu (Refusal Threshold vs. Over-refusal Threshold)
if [[ -d "$EVAL_DIR" ]]; then
    echo -e "\n[4/4] Đang phân tích và vẽ Sơ đồ Phân phối Ngưỡng Góc Tối thiểu..."
    python scripts/analysis/plot_angle_distribution.py \
        --pid_eval_dir "$EVAL_DIR" \
        --output_dir "$FIG_DIR"
fi

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 5] Đã xuất xong toàn bộ ảnh báo cáo vào ${FIG_DIR}!"
echo "- Biểu đồ chọn tầng      : ${FIG_DIR}/layer_selection_projections.png"
echo "- Đường cong hiệu năng   : ${FIG_DIR}/performance_curve.png"
echo "- Biểu đồ cột Jailbreak  : ${FIG_DIR}/jailbreak_asr_comparison_bars.png"
echo "- Sơ đồ đối sánh ngưỡng góc: ${FIG_DIR}/angle_threshold_comparison.png"
echo "================================================================================"
