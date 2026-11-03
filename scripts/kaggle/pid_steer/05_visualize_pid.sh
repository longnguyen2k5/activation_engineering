#!/bin/bash
# ==============================================================================
# scripts/kaggle/pid_steer/05_visualize_pid.sh
# Giai đoạn 5 (PID Steering): Xuất các biểu đồ trực quan hóa vào figures/pid_steer
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}

echo "================================================================================"
echo "    [KAGGLE PID STEERING GIAI ĐOẠN 5] XUẤT BIỂU ĐỒ BÁO CÁO (figures/pid_steer)"
echo "Nickname: ${NICKNAME}"
echo "================================================================================"

bash scripts/visualize/run_all_visualize.sh "$NICKNAME" "pid_steer"

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 5] Đã xuất xong toàn bộ ảnh báo cáo vào figures/pid_steer!"
echo "================================================================================"

