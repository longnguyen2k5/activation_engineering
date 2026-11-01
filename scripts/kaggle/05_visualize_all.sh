#!/bin/bash
# ==============================================================================
# scripts/kaggle/05_visualize_all.sh
# Bước 5: Xuất toàn bộ 5 biểu đồ trực quan hóa khoa học vào figures/alpha_steer
# ==============================================================================

set -e

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

NICKNAME=${1:-"qwen2.5"}

echo "================================================================================"
echo "    [KAGGLE GIAI ĐOẠN 5] XUẤT TRỌN BỘ 5 BIỂU ĐỒ TRỰC QUAN HÓA KHOA HỌC"
echo "Nickname: ${NICKNAME}"
echo "================================================================================"

bash scripts/visualize/run_all_visualize.sh "$NICKNAME"

echo -e "\n================================================================================"
echo "[HOÀN TẤT BƯỚC 5] Đã xuất xong toàn bộ ảnh báo cáo vào figures/alpha_steer!"
echo "================================================================================"

