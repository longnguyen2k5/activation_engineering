#!/bin/bash
# ==============================================================================
# scripts/evaluate/find_failures.sh
# Trích xuất và in danh sách các ca AlphaSteer làm sai / thất bại
# ==============================================================================

set -e

# Tự động chuyển về thư mục gốc repository
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_SUBDIR=${1:-"qwen2.5"}
STRENGTH=${2:-"1.5"}
LIMIT=${3:-5}

python scripts/evaluate/find_failures.py \
    --model_name "$MODEL_SUBDIR" \
    --strength "$STRENGTH" \
    --limit "$LIMIT"

