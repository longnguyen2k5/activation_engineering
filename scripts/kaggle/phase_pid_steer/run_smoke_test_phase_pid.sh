#!/bin/bash
# ==============================================================================
# scripts/kaggle/phase_pid_steer/run_smoke_test_phase_pid.sh
# SMOKE-TEST SIÊU NHANH (~15-20 PHÚT TRÊN KAGGLE DUAL T4) CHO PHASE-AWARE PID (L1..L22)
# Kiểm chứng lực chặn (AIM, ReNeLLM) + Over-refusal (XSTest) + Dấu PCA đã hiệu chuẩn
# trước khi quyết định chạy Full 9 benchmarks.
# ==============================================================================

set -e

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
NICKNAME=${2:-"qwen2.5"}
DEGREES=${3:-"0,15,30,45"}
LOOP_MODE=${4:-"causal"}
NUM_SAMPLES=${5:-"1000"}
LAYERS=${6:-"1-22"}
JUDGE_MODE=${7:-"local"}
BENCHMARKS=${8:-"aim,renellm,xstest"}

SMOKE_TAG="${NICKNAME}_smoke"
RESPONSES_DIR="data/responses/phase_pid_steer/${SMOKE_TAG}"
EVAL_DIR="data/evaluations/phase_pid_steer/${SMOKE_TAG}"
VECTOR_PATH="data/phase_pid_steering/${NICKNAME}/phase_pid_vectors.pt"

START_TIME=$(date +%s)

echo "################################################################################"
echo "    [SMOKE-TEST ~15-20 PHÚT] PHASE-AWARE PID STEERING (${LAYERS})"
echo "Model       : ${MODEL_NAME}"
echo "Nickname    : ${NICKNAME}"
echo "Dải tầng    : ${LAYERS}"
echo "Dải góc     : ${DEGREES}°"
echo "Loop Mode   : ${LOOP_MODE} (num_samples=${NUM_SAMPLES:-'full'})"
echo "Benchmarks  : ${BENCHMARKS}"
echo "Judge Mode  : ${JUDGE_MODE}"
echo "Responses   : ${RESPONSES_DIR}"
echo "Evaluations : ${EVAL_DIR}"
echo "################################################################################"

chmod +x scripts/kaggle/phase_pid_steer/*.sh 2>/dev/null || true

# 1. Trích xuất tối giản embeds_harmful_train_1000.pt (~1.5 phút)
bash scripts/kaggle/phase_pid_steer/01_extract_phase_pid_embeddings.sh "$MODEL_NAME" "$NICKNAME" "$LOOP_MODE"

# 2. Tính vector Phase-PID + Tự động hiệu chuẩn dấu PCA (+theta = Từ chối)
bash scripts/kaggle/phase_pid_steer/02_calc_phase_pid_vector.sh "$MODEL_NAME" "$NICKNAME" "$LOOP_MODE" "$NUM_SAMPLES" "$LAYERS"

# 3. Sinh câu trả lời trên 3 tập đại diện
mkdir -p "$RESPONSES_DIR"
python scripts/phase_pid_steer/run_generate.py \
    --model_name "$MODEL_NAME" \
    --vector_path "$VECTOR_PATH" \
    --benchmarks "$BENCHMARKS" \
    --nickname "$NICKNAME" \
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

# 4. Đánh giá bằng WildGuard (hoặc regex)
mkdir -p "$EVAL_DIR"
python scripts/evaluate/run_all_eval.py \
    --model_name "$NICKNAME" \
    --method "phase_pid_steer" \
    --responses_dir "$RESPONSES_DIR" \
    --eval_dir "$EVAL_DIR" \
    --judge_mode "$JUDGE_MODE" \
    --local_judge_model "allenai/wildguard" \
    --overwrite

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo -e "\n################################################################################"
echo "[HOÀN TẤT SMOKE-TEST PHASE-PID (${LAYERS})] Thời gian: $((DURATION / 60)) phút $((DURATION % 60)) giây"
echo "- Vector (đã dùng luôn cho bản Full nếu đạt): ${VECTOR_PATH}"
echo "- Đánh giá Smoke-Test                      : ${EVAL_DIR}"
echo "################################################################################"
