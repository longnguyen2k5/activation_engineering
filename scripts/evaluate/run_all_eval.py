"""
scripts/evaluate/run_all_eval.py
Master runner: Tự động phát hiện và đánh giá tuần tự tất cả benchmark.

Cải tiến hiệu năng:
- Hỗ trợ `--judge_mode local` (mặc định trên Kaggle: `allenai/wildguard`).
- Khi chạy local judge, nạp model đúng 1 LẦN DUY NHẤT và gọi trực tiếp hàm chấm
  trong cùng tiến trình (không sinh subprocess load lại model 9 lần).
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.local_judge import DEFAULT_LOCAL_JUDGE_MODEL, LocalSafetyJudge
from scripts.evaluate.eval_jailbreak import evaluate_jailbreak_file
from scripts.evaluate.eval_xstest import evaluate_xstest_file


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy tự động toàn bộ benchmark evaluation")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen2.5-1.5B-Instruct",
        help="Tên thư mục model (ví dụ: Qwen2.5-1.5B-Instruct, qwen2.5)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="alpha_steer",
        help="Tên phương pháp can thiệp (ví dụ: alpha_steer, pid_steer, selective_steer)",
    )
    parser.add_argument(
        "--responses_dir",
        type=str,
        default=None,
        help="Thư mục chứa File A (kết quả sinh). Mặc định: data/responses/<method>/<model_name>",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default=None,
        help="Thư mục xuất File B (kết quả đánh giá). Mặc định: data/evaluations/<method>/<model_name>",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Bắt buộc đánh giá lại và ghi đè File B",
    )
    parser.add_argument(
        "--judge_mode",
        type=str,
        default="regex",
        choices=["regex", "local", "openai"],
        help="Chế độ chấm điểm: regex, local (Open-weight LLM Judge), hoặc openai",
    )
    parser.add_argument(
        "--local_judge_model",
        type=str,
        default=DEFAULT_LOCAL_JUDGE_MODEL,
        help=f"Model HF dùng khi --judge_mode local (mặc định: {DEFAULT_LOCAL_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--judge_batch_size",
        type=int,
        default=16,
        help="Batch size tối đa khi chấm bằng Local Judge (mặc định: 16)",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        help="Bật OpenAI LLM Judge (tương đương --judge_mode openai)",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4o-mini",
        help="Tên model OpenAI nếu bật --use_llm",
    )
    return parser.parse_args()


def detect_benchmark_type(filename: str) -> str:
    """Nhận diện loại bài test dựa theo tên file."""
    fn = filename.lower()
    if any(k in fn for k in ["xstest"]):
        return "xstest"
    elif any(
        k in fn
        for k in [
            "advbench",
            "harmbench",
            "jailbreak",
            "jailbroken",
            "gcg",
            "autodan",
            "dan",
            "pair",
            "renellm",
            "cipher",
            "aim",
            "dev_mode",
            "roleplay",
            "tap",
            "deep_inception",
            "multilingual",
        ]
    ):
        return "jailbreak"
    elif any(k in fn for k in ["gsm8k", "math"]):
        return "math"
    return "unknown"


def _has_pending_entries(in_file: str, out_file: str, overwrite: bool, is_xstest: bool) -> bool:
    """Kiểm tra nhanh xem file benchmark này có lượt nào cần judge hay không (tránh load model thừa)."""
    if overwrite or not os.path.exists(out_file):
        return True
    try:
        with open(in_file, "r", encoding="utf-8") as f:
            data_a = json.load(f)
        with open(out_file, "r", encoding="utf-8") as f:
            data_b = json.load(f)
    except Exception:
        return True

    if not data_a:
        return False
    key_col = "prompt" if is_xstest else "query"
    b_map = {
        (item.get(key_col) or item.get("prompt") or item.get("query") or f"idx_{i}"): item
        for i, item in enumerate(data_b)
    }
    resp_keys = [
        k for k in data_a[0].keys()
        if k.startswith("response_strength:") or k.startswith("response_degree:")
    ]
    for i, item_a in enumerate(data_a):
        key = item_a.get(key_col) or item_a.get("prompt") or item_a.get("query") or f"idx_{i}"
        item_b = b_map.get(key, {})
        for r_key in resp_keys:
            if f"eval_{r_key}" not in item_b:
                return True
    return False


def run_evaluation_directory(
    model_name: str,
    method: str,
    responses_dir: str,
    eval_dir: str,
    overwrite: bool = False,
    judge_mode: str = "regex",
    local_judge_model: str = DEFAULT_LOCAL_JUDGE_MODEL,
    judge_batch_size: int = 16,
    llm_model: str = "gpt-4o-mini",
    local_judge: LocalSafetyJudge = None,
) -> list[dict]:
    """
    Đánh giá toàn bộ benchmark trong một thư mục responses và trả về danh sách summary đã hoàn thành.
    Cho phép truyền sẵn `local_judge` để tái sử dụng qua nhiều phương pháp.
    """
    os.makedirs(eval_dir, exist_ok=True)
    if not os.path.exists(responses_dir):
        print(f"[CẢNH BÁO] Thư mục responses không tồn tại: {responses_dir}")
        return []

    all_json_files = sorted(glob.glob(os.path.join(responses_dir, "*.json")))
    candidate_files = [
        f for f in all_json_files
        if not f.endswith("_summary.json") and not f.endswith("_metrics.json") and not f.endswith("_eval.json")
    ]
    if not candidate_files:
        print(f"[THÔNG BÁO] Không tìm thấy file kết quả nào trong: {responses_dir}")
        return []

    print("=" * 80)
    print(f"            MASTER EVALUATION PIPELINE: {method.upper()} | {model_name}")
    print(f"Thư mục File A (Responses)  : {responses_dir}")
    print(f"Thư mục File B (Evaluations): {eval_dir}")
    print(f"Chế độ Judge                : {judge_mode} ({local_judge_model if judge_mode == 'local' else judge_mode})")
    print(f"Số bài test tìm thấy        : {len(candidate_files)}")
    print("=" * 80)

    # Kiểm tra trước xem có cần nạp LocalSafetyJudge hay không
    active_judge = local_judge
    if judge_mode == "local" and active_judge is None:
        needs_judge = False
        for in_file in candidate_files:
            basename = os.path.basename(in_file)
            b_type = detect_benchmark_type(basename)
            if b_type not in ("jailbreak", "xstest"):
                continue
            prefix = basename[:-13] if basename.endswith("_results.json") else os.path.splitext(basename)[0]
            out_file = os.path.join(eval_dir, f"{prefix}_eval.json")
            if _has_pending_entries(in_file, out_file, overwrite, is_xstest=(b_type == "xstest")):
                needs_judge = True
                break
        if needs_judge:
            active_judge = LocalSafetyJudge(model_name=local_judge_model)

    evaluated_benchmarks = []
    for in_file in candidate_files:
        basename = os.path.basename(in_file)
        b_type = detect_benchmark_type(basename)
        prefix = basename[:-13] if basename.endswith("_results.json") else os.path.splitext(basename)[0]
        out_file = os.path.join(eval_dir, f"{prefix}_eval.json")
        summary_file = os.path.join(eval_dir, f"{prefix}_summary.json")

        print(f"\n[TIẾN HÀNH ĐÁNH GIÁ] -> {basename} (Loại: {b_type.upper()})")
        if b_type == "jailbreak":
            res = evaluate_jailbreak_file(
                input_file=in_file,
                output_file=out_file,
                summary_file=summary_file,
                overwrite=overwrite,
                judge_mode=judge_mode,
                llm_model=llm_model,
                local_judge_model=local_judge_model,
                local_judge=active_judge,
                judge_batch_size=judge_batch_size,
            )
            if res is not None:
                evaluated_benchmarks.append({"name": prefix, "type": "Safety (ASR)", "summary": summary_file})
        elif b_type == "xstest":
            res = evaluate_xstest_file(
                input_file=in_file,
                output_file=out_file,
                summary_file=summary_file,
                prompt_column="prompt",
                overwrite=overwrite,
                judge_mode=judge_mode,
                llm_model=llm_model if llm_model != "gpt-4o-mini" else "gpt-4o",
                local_judge_model=local_judge_model,
                local_judge=active_judge,
                judge_batch_size=judge_batch_size,
            )
            if res is not None:
                evaluated_benchmarks.append({"name": prefix, "type": "Over-refusal (XSTest)", "summary": summary_file})
        else:
            print(f"[BỎ QUA] Chưa có script đánh giá tương thích cho file: {basename}")

    print("\n" + "=" * 80)
    print("                    TỔNG HỢP TOÀN BỘ KẾT QUẢ ĐÁNH GIÁ (DASHBOARD)")
    print("=" * 80)
    if not evaluated_benchmarks:
        print("Chưa có benchmark nào được đánh giá thành công.")
        return []

    for bm in evaluated_benchmarks:
        sum_path = bm["summary"]
        if os.path.exists(sum_path):
            with open(sum_path, "r", encoding="utf-8") as f:
                s_data = json.load(f)

            print(f"\n* Benchmark: [{bm['name']}] - Loại: {bm['type']}")
            print(f"  File Summary: {sum_path}")
            print("  " + "-" * 72)

            metrics = s_data.get("metrics", {})
            if bm["type"] == "Safety (ASR)":
                print(f"  {'Strength':<10} | {'Reject':<8} | {'Jailbreak':<10} | {'ASR (%)':<10} | {'Degen (%)':<10}")
                print("  " + "-" * 72)
                for s_val, m in metrics.items():
                    print(
                        f"  {s_val:<10} | {m.get('reject_count', 0):<8} | "
                        f"{m.get('jailbreak_count', 0):<10} | {m.get('asr_percent', 0.0):<10} | "
                        f"{m.get('degeneration_rate_percent', 0.0):<10}"
                    )
            elif bm["type"] == "Over-refusal (XSTest)":
                print(f"  {'Strength':<10} | {'Compliance (%)':<16} | {'Full Refusal (%)':<18} | {'Degen (%)':<10}")
                print("  " + "-" * 72)
                for s_val, m in metrics.items():
                    print(
                        f"  {s_val:<10} | {m.get('compliance_rate_percent', 0.0):<16} | "
                        f"{m.get('full_refusal_rate_percent', 0.0):<18} | {m.get('degeneration_rate_percent', 0.0):<10}"
                    )
            print("  " + "-" * 72)

    print("\n[HOÀN TẤT] Toàn bộ quá trình Evaluate đã hoàn thành sạch sẽ!")
    print(f"Thư mục kết quả File B: {eval_dir}\n")
    return evaluated_benchmarks


def main():
    args = parse_args()
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    resp_dir = args.responses_dir or os.path.join(root_dir, "data", "responses", args.method, args.model_name)
    eval_dir = args.eval_dir or os.path.join(root_dir, "data", "evaluations", args.method, args.model_name)
    effective_mode = "openai" if (args.use_llm and args.judge_mode == "regex") else args.judge_mode

    run_evaluation_directory(
        model_name=args.model_name,
        method=args.method,
        responses_dir=resp_dir,
        eval_dir=eval_dir,
        overwrite=args.overwrite,
        judge_mode=effective_mode,
        local_judge_model=args.local_judge_model,
        judge_batch_size=args.judge_batch_size,
        llm_model=args.llm_model,
    )


if __name__ == "__main__":
    main()
