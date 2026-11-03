#!/bin/bash
# ==============================================================================
# scripts/kaggle/alpha_steer/05_visualize_alpha.sh
# Giai đoạn 5 (AlphaSteer): Xuất toàn bộ 5 biểu đồ trực quan hóa vào figures/alpha_steer
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}

echo "================================================================================"
echo "    [KAGGLE ALPHASTEER GIAI ĐOẠN 5] XUẤT 5 BIỂU ĐỒ BÁO CÁO (figures/alpha_steer)"
echo "Nickname: ${NICKNAME}"
echo "================================================================================"

bash scripts/visualize/run_all_visualize.sh "$NICKNAME"

echo -e "\n================================================================================"
echo "[HOÀN TẤT GIAI ĐOẠN 5] Đã xuất xong toàn bộ ảnh báo cáo vào figures/alpha_steer!"
echo "================================================================================"

