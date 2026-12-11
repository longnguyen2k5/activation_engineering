#!/bin/bash
# 1-Click Kaggle: 01-ai/Yi-1.5-6B-Chat — Phase-PID Cut trước vùng nghịch biến L23..L30 (L1-L22)
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/run_model_pid_variant.sh" \
    "01-ai/Yi-1.5-6B-Chat" \
    "yi1.5-6b" \
    "yi1.5-6b_cut_1-22" \
    "1-22" \
    "${1:-0,15,30,45,60,75,90}" \
    "${2:-local}" \
    "auto" \
    "causal"
