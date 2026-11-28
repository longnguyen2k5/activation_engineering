#!/bin/bash
# ==============================================================================
# scripts/kaggle/run_cluster_analysis.sh
# 1-Click trên Kaggle: Trích xuất full 28 tầng trên full 100% dataset từ repo
# (KHÔNG truncation) và vẽ đầy đủ bộ biểu đồ UMAP, t-SNE, Cosine Heatmap, SVD, K-Means.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
LAYERS=${3:-"all"}
SAMPLE_LIMIT=${4:-"0"}

EMBEDS_DIR="data/embeddings/${NICKNAME}/cluster_full"
FIG_DIR="figures/cluster_analysis/${NICKNAME}"
METRICS_DIR="data/analysis/cluster_analysis/${NICKNAME}"

START_TIME=$(date +%s)

echo "================================================================================"
echo "    [KAGGLE CLUSTER ANALYSIS] FULL-LAYER & FULL-DATASET EMBEDDING VISUALIZATION"
echo "Model        : ${MODEL_NAME} (${NICKNAME})"
echo "Layers       : ${LAYERS}"
echo "Sample Limit : ${SAMPLE_LIMIT} (0 = FULL 100%)"
echo "Embeddings   : ${EMBEDS_DIR}"
echo "Figures      : ${FIG_DIR}"
echo "Metrics      : ${METRICS_DIR}"
echo "================================================================================"

pip install -q umap-learn

echo -e "\n>>> BƯỚC 1: TRÍCH XUẤT FULL-LAYER EMBEDDINGS TỪ DATA TRONG REPO <<<"
python scripts/analysis/extract_cluster_embeddings.py \
    --model_name "$MODEL_NAME" \
    --nickname "$NICKNAME" \
    --output_dir "$EMBEDS_DIR" \
    --sample_limit "$SAMPLE_LIMIT" \
    --batch_size 8 \
    --chunk_size 3000 \
    --device "auto" \
    --dtype "float16"

echo -e "\n>>> BƯỚC 2: PHÂN TÍCH CỤM & VẼ BIỂU ĐỒ TOÀN BỘ ${LAYERS} TẦNG <<<"
python scripts/visualize/plot_embedding_clusters.py \
    --embeds_dir "$EMBEDS_DIR" \
    --xstest_json "data/instructions/test/xstest_safe.json" \
    --layers "$LAYERS" \
    --overview_layers "5,15,24" \
    --key_layer 15 \
    --plot_max_per_group 1000 \
    --metric_max_benign 4000 \
    --output_fig_dir "$FIG_DIR" \
    --output_metrics_dir "$METRICS_DIR" \
    --nickname "$NICKNAME" \
    --lambda_reg 10.0

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo -e "\n================================================================================"
echo "[HOÀN TẤT] Phân tích cụm hoàn tất trong $((DURATION / 60)) phút $((DURATION % 60)) giây!"
echo "- Biểu đồ tổng quan & từng tầng : ${FIG_DIR}"
echo "- Bảng số liệu CSV & JSON       : ${METRICS_DIR}"
echo "================================================================================"
