#!/bin/bash
# 1-Click Kaggle: Qwen/Qwen2.5-3B-Instruct — Phase-PID Cut trước vùng nghịch biến L31..L34 (L1-L30)
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/run_model_pid_variant.sh" \
    "Qwen/Qwen2.5-3B-Instruct" \
    "qwen2.5-3b" \
    "qwen2.5-3b_cut_1-30" \
    "1-30" \
    "${1:-0,15,30,45,60,75,90}" \
    "${2:-local}" \
    "auto" \
    "causal"
