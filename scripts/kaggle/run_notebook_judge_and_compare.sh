#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_notebook_judge_and_compare.sh
# 1-Click cho Notebook Kaggle mới:
# - Nạp 3 tập responses đã sinh sẵn của AlphaSteer, PID Steering, Selective Steering
#   (từ tham số truyền vào hoặc tự dò trong /kaggle/input/*).
# - Chấm lại 1 lượt bằng Local Judge (mặc định: allenai/wildguard).
# - Xuất báo cáo 3 bảng siêu gọn + CSV + biểu đồ Pareto đối sánh 3 phương pháp.
# ==============================================================================

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ALPHA_INPUT=${1:-""}
PID_INPUT=${2:-""}
SEL_INPUT=${3:-""}
NICKNAME=${4:-"qwen2.5"}
JUDGE_MODEL=${5:-"allenai/wildguard"}

ALPHA_LOCAL="data/responses/alpha_steer/${NICKNAME}"
PID_LOCAL="data/responses/pid_steer/${NICKNAME}"
SEL_LOCAL="data/responses/selective_steer/${NICKNAME}"

sync_method_responses() {
    local method="$1"
    local explicit_dir="$2"
    local target_dir="$3"

    mkdir -p "$target_dir"
    if [[ -n "$explicit_dir" && -d "$explicit_dir" ]]; then
        echo "[INFO] Đồng bộ ${method} từ: ${explicit_dir}"
        cp -rn "${explicit_dir}"/*.json "$target_dir/" 2>/dev/null || cp -r "${explicit_dir}"/*.json "$target_dir/" 2>/dev/null || true
        return
    fi

    if compgen -G "${target_dir}/*_results.json" > /dev/null; then
        echo "[INFO] Dùng responses ${method} sẵn có tại: ${target_dir}"
        return
    fi

    echo "[INFO] Đang tự dò ${method} trong /kaggle/input/..."
    find /kaggle/input -type f -name "*_results.json" -path "*${method}*" -exec cp -n {} "$target_dir/" \; 2>/dev/null || true
}

sync_method_responses "alpha_steer" "$ALPHA_INPUT" "$ALPHA_LOCAL"
sync_method_responses "pid_steer" "$PID_INPUT" "$PID_LOCAL"
sync_method_responses "selective_steer" "$SEL_INPUT" "$SEL_LOCAL"

echo "================================================================================"
echo "    [KAGGLE NOTEBOOK] LOCAL LLM JUDGE & 3-WAY CONCISE REPORT"
echo "Nickname    : ${NICKNAME}"
echo "Judge Model : ${JUDGE_MODEL}"
echo "AlphaSteer  : ${ALPHA_LOCAL}"
echo "PID Steer   : ${PID_LOCAL}"
echo "Selective   : ${SEL_LOCAL}"
echo "================================================================================"

python scripts/evaluate/run_3method_judge_and_report.py \
    --alpha_resp_dir "$ALPHA_LOCAL" \
    --pid_resp_dir "$PID_LOCAL" \
    --selective_resp_dir "$SEL_LOCAL" \
    --nickname "$NICKNAME" \
    --judge_mode "local" \
    --local_judge_model "$JUDGE_MODEL" \
    --judge_batch_size 16
