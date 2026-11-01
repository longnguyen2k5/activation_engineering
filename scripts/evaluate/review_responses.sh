#!/bin/bash
# ==============================================================================
# scripts/evaluate/review_responses.sh
# Review Đầu vào - Đầu ra của AlphaSteer (Terminal & HTML)
# ==============================================================================

set -e

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_SUBDIR=${1:-"qwen2.5"}
STRENGTH=${2:-"1.5"}
FILTER=${3:-"all"}
LIMIT=${4:-5}

python scripts/evaluate/review_responses.py \
    --model_name "$MODEL_SUBDIR" \
    --strength "$STRENGTH" \
    --filter "$FILTER" \
    --limit "$LIMIT"
