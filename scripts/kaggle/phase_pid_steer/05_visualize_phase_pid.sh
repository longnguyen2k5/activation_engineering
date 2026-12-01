#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/05_visualize_phase_pid.sh
# Giai đoạn 5 (Phase-Aware PID Steering): Xuất biểu đồ báo cáo vào figures/phase_pid_steer
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}

echo "================================================================================"
echo "    [KAGGLE PHASE-PID GIAI ĐOẠN 5] XUẤT BIỂU ĐỒ BÁO CÁO (figures/phase_pid_steer)"
echo "Nickname: ${NICKNAME}"
echo "================================================================================"

bash scripts/visualize/run_all_visualize.sh "$NICKNAME" "phase_pid_steer"

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 5] Đã xuất xong toàn bộ ảnh báo cáo vào figures/phase_pid_steer!"
echo "================================================================================"
