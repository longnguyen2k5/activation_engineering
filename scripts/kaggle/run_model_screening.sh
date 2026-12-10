#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_model_screening.sh
# 1-Click Pipeline Sàng lọc Mô hình (Kaggle Dual GPU T4 x 2, FP16):
#   Bước 1: Probe %h Gram-Schmidt + Residual Stream L2 Norm (Train-only)
#   Bước 2: Baseline 0.0° (không can thiệp) trên 9 benchmark + chấm allenai/wildguard
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -d "data/instructions" || ! -d "src" || ! -d "scripts" ]]; then
    echo "[LỖI] Không tìm thấy thư mục cốt lõi (data/instructions, src, scripts) tại: $(pwd)"
    exit 1
fi

JUDGE_MODE=${1:-"local"}
NUM_SAMPLES=${2:-0}
shift 2 2>/dev/null || true

START_TIME=$(date +%s)

echo "################################################################################"
echo "        MODEL SCREENING PIPELINE TRÊN KAGGLE DUAL GPU T4 x 2 (FP16)"
echo "Models      : Qwen2.5-3B-Instruct | Yi-1.5-6B-Chat | deepseek-llm-7b-chat | Meta-Llama-3-8B-Instruct"
echo "Judge Mode  : ${JUDGE_MODE} (allenai/wildguard)"
echo "Num Samples : ${NUM_SAMPLES} (0 = FULL 100%)"
echo "Extra Args  : $*"
echo "Thư mục gốc : $(pwd)"
echo "Thời gian   : $(date)"
echo "################################################################################"

python scripts/analysis/run_model_screening.py \
    --models \
        "Qwen/Qwen2.5-3B-Instruct" \
        "01-ai/Yi-1.5-6B-Chat" \
        "deepseek-ai/deepseek-llm-7b-chat" \
        "NousResearch/Meta-Llama-3-8B-Instruct" \
    --group_preset "train_all" \
    --num_samples "$NUM_SAMPLES" \
    --benign_h_cap 0 \
    --probe_batch_size 8 \
    --gen_batch_size 16 \
    --max_batch_tokens 4096 \
    --max_new_tokens 128 \
    --device "auto" \
    --dtype "float16" \
    --judge_mode "$JUDGE_MODE" \
    --local_judge_model "allenai/wildguard" \
    --judge_batch_size 16 \
    "$@"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n################################################################################"
echo "                 HOÀN TẤT MODEL SCREENING PIPELINE!"
echo "Tổng thời gian : $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Biểu đồ %h & Norm     : figures/model_screening/"
echo "- Bảng %h & Norm CSV    : data/analysis/model_screening/cross_model_h_summary.csv"
echo "- Baseline Responses    : data/responses/baseline_screen/<nickname>/"
echo "- Baseline Evaluations  : data/evaluations/baseline_screen/<nickname>/"
echo "################################################################################"
