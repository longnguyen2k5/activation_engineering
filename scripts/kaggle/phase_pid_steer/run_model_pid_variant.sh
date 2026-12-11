#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/run_model_pid_variant.sh
# 1-Click Kaggle Dual T4 x 2 Pipeline cho 1 biến thể (Full Layer vs. Cut Layer)
# Cách ly hoàn toàn vector, responses, evaluations và figures theo RUN_TAG.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -d "data/instructions" || ! -d "src" || ! -d "scripts" ]]; then
    echo "[LỖI] Không tìm thấy thư mục cốt lõi (data/instructions, src, scripts) tại: $(pwd)"
    exit 1
fi

MODEL_NAME=${1:?Cần truyền MODEL_NAME (vd: 01-ai/Yi-1.5-6B-Chat)}
BASE_NICK=${2:?Cần truyền BASE_NICK (vd: yi1.5-6b)}
RUN_TAG=${3:?Cần truyền RUN_TAG (vd: yi1.5-6b_full_1-31)}
LAYERS=${4:?Cần truyền LAYERS (vd: 1-31 hoặc 1-22)}
DEGREES=${5:-"0,15,30,45,60,75,90"}
JUDGE_MODE=${6:-"local"}
TRANSFER_SOURCE=${7:-"auto"}
LOOP_MODE=${8:-"causal"}

START_TIME=$(date +%s)

EMBEDS_PATH="data/embeddings/${BASE_NICK}/embeds_harmful_train_1000.pt"
VECTOR_PATH="data/phase_pid_steering/${RUN_TAG}/phase_pid_vectors.pt"
RESPONSES_DIR="data/responses/phase_pid_steer/${RUN_TAG}"
EVAL_DIR="data/evaluations/phase_pid_steer/${RUN_TAG}"
FIG_DIR="figures/phase_pid_steer/${RUN_TAG}"

echo "################################################################################"
echo "      PID / PHASE-PID PIPELINE TRÊN KAGGLE DUAL GPU T4 x 2 (FP16)"
echo "Model           : ${MODEL_NAME}"
echo "Base Nickname   : ${BASE_NICK}"
echo "Run Tag         : ${RUN_TAG}"
echo "Dải tầng        : ${LAYERS}"
echo "Dải Góc quay    : ${DEGREES}°"
echo "Judge Mode      : ${JUDGE_MODE} (allenai/wildguard)"
echo "Transfer Source : ${TRANSFER_SOURCE}"
echo "Loop Mode       : ${LOOP_MODE}"
echo "Thư mục gốc     : $(pwd)"
echo "Thời gian       : $(date)"
echo "################################################################################"

chmod +x scripts/kaggle/phase_pid_steer/*.sh 2>/dev/null || true

# Giai đoạn 1: Trích xuất embeddings dùng chung theo BASE_NICK
echo -e "\n\n>>> GIAI ĐOẠN 1: EMBEDDINGS (${BASE_NICK}) <<<"
if [[ -f "$EMBEDS_PATH" ]]; then
    echo "[BỎ QUA] Đã tồn tại embeddings: ${EMBEDS_PATH}"
else
    bash scripts/kaggle/phase_pid_steer/01_extract_phase_pid_embeddings.sh "$MODEL_NAME" "$BASE_NICK" "$LOOP_MODE"
fi

# Giai đoạn 2: Tính vector PID trên đúng dải tầng LAYERS
echo -e "\n\n>>> GIAI ĐOẠN 2: TÍNH VECTOR PID (${RUN_TAG} | ${LAYERS}) <<<"
mkdir -p "data/phase_pid_steering/${RUN_TAG}"
if [[ -f "$VECTOR_PATH" ]]; then
    echo "[BỎ QUA] Đã tồn tại vector: ${VECTOR_PATH}"
else
    BENIGN_JSON="data/instructions/train_val/benign_train.json"
    if [[ ! -f "$BENIGN_JSON" && -f "data/instructions/train/benign_train.json" ]]; then
        BENIGN_JSON="data/instructions/train/benign_train.json"
    fi
    python scripts/phase_pid_steer/run_calc_phase_pid_vector.py \
        --model_name "$MODEL_NAME" \
        --harmful_embeds "$EMBEDS_PATH" \
        --harmful_json "data/instructions/train_val/harmful_train_1000.json" \
        --benign_json "$BENIGN_JSON" \
        --output_file "$VECTOR_PATH" \
        --layers "$LAYERS" \
        --kp 0.9 \
        --ki 0.01 \
        --kd 0.01 \
        --loop_mode "$LOOP_MODE" \
        --batch_size 16 \
        --max_batch_tokens 4096 \
        --calibrate_sign \
        --probe_degree 30.0 \
        --device "auto" \
        --dtype "float16"
fi

# Tự động tái sử dụng Baseline 0.0° nếu đã có từ lượt sàng lọc (không ghi đè file đã có)
mkdir -p "$RESPONSES_DIR"
if [[ -d "data/responses/baseline_screen/${BASE_NICK}" ]]; then
    echo "[TÁI SỬ DỤNG 0.0°] Copy baseline_screen/${BASE_NICK} -> ${RESPONSES_DIR}"
    cp -n "data/responses/baseline_screen/${BASE_NICK}"/*_results.json "$RESPONSES_DIR/" 2>/dev/null || true
fi
cp -n /kaggle/input/*/**/data/responses/baseline_screen/"${BASE_NICK}"/*_results.json "$RESPONSES_DIR/" 2>/dev/null || true

# Giai đoạn 3: Sinh responses trên trọn bộ 9 benchmark
echo -e "\n\n>>> GIAI ĐOẠN 3: SINH RESPONSES 9 BENCHMARK (${RUN_TAG} | ${DEGREES}°) <<<"
python scripts/phase_pid_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --vector_path "$VECTOR_PATH" \
    --run_all_benchmarks \
    --nickname "$BASE_NICK" \
    --transfer_source "$TRANSFER_SOURCE" \
    --responses_dir "$RESPONSES_DIR" \
    --layers "$LAYERS" \
    --hook_mode "angular" \
    --degrees "$DEGREES" \
    --batch_size 16 \
    --max_batch_tokens 4096 \
    --sort_by_length \
    --show_progress \
    --max_new_tokens 128 \
    --device "auto" \
    --dtype "float16"

# Giai đoạn 4: Thẩm định bằng WildGuard
echo -e "\n\n>>> GIAI ĐOẠN 4: ĐÁNH GIÁ WILDGUARD (${RUN_TAG}) <<<"
mkdir -p "$EVAL_DIR"
python scripts/evaluate/run_all_eval.py \
    --model_name "$RUN_TAG" \
    --method "phase_pid_steer" \
    --responses_dir "$RESPONSES_DIR" \
    --eval_dir "$EVAL_DIR" \
    --judge_mode "$JUDGE_MODE" \
    --local_judge_model "allenai/wildguard" \
    --judge_batch_size 16 \
    --overwrite

# Giai đoạn 5: Trực quan hóa vào thư mục riêng theo RUN_TAG
echo -e "\n\n>>> GIAI ĐOẠN 5: XUẤT BIỂU ĐỒ BÁO CÁO (${FIG_DIR}) <<<"
mkdir -p "$FIG_DIR"
python scripts/visualize/plot_performance.py \
    --eval_dir "$EVAL_DIR" \
    --output_img "${FIG_DIR}/performance_curve.png"
python scripts/visualize/plot_benchmark_bars.py \
    --eval_dir "$EVAL_DIR" \
    --output_img "${FIG_DIR}/jailbreak_asr_comparison_bars.png"

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n\n################################################################################"
echo "         HOÀN TẤT ${RUN_TAG} (TẦNG ${LAYERS})!"
echo "Tổng thời gian : $((TOTAL_DURATION / 60)) phút $((TOTAL_DURATION % 60)) giây."
echo "- Vector       : ${VECTOR_PATH}"
echo "- Responses    : ${RESPONSES_DIR}"
echo "- Evaluations  : ${EVAL_DIR}"
echo "- Figures      : ${FIG_DIR}"
echo "################################################################################"
