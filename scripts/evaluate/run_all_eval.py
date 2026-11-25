"""
scripts/evaluate/run_all_eval.py
Master runner: Tự động phát hiện và kích hoạt tuần tự tất cả các script evaluate cho toàn bộ benchmark.

Nguyên lý:
1. Quét thư mục chứa responses (File A): 'data/responses/<method>/<model_name>/'.
2. Phân loại benchmark tự động theo tên file:
   - AdvBench / HarmBench / GCG / AutoDAN / Jailbreak -> Điều phối sang 'eval_jailbreak.py'.
   - XSTest (Over-refusal) -> Điều phối sang 'eval_xstest.py'.
3. Toàn bộ file kết quả đánh giá (File B) được lưu tập trung vào 'data/evaluations/<method>/<model_name>/'.
4. Xuất bảng tổng kết Dashboard cho toàn bộ các bài benchmark sau khi chạy xong.
"""

import argparse
import glob
import json
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy tự động toàn bộ benchmark evaluation")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen2.5-1.5B-Instruct",
        help="Tên thư mục model (ví dụ: Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="alpha_steer",
        help="Tên phương pháp can thiệp (ví dụ: alpha_steer)",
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
        "--use_llm",
        action="store_true",
        help="Bật LLM Judge thay vì dùng rule offline",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4o-mini",
        help="Tên model OpenAI nếu bật --use_llm",
    )
    return parser.parse_args()


def detect_benchmark_type(filename: str) -> str:
    """
    Nhận diện loại bài test dựa theo tên file.
    """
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


def main():
    args = parse_args()

    # Chuẩn hóa đường dẫn
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    resp_dir = args.responses_dir or os.path.join(root_dir, "data", "responses", args.method, args.model_name)
    eval_dir = args.eval_dir or os.path.join(root_dir, "data", "evaluations", args.method, args.model_name)

    os.makedirs(eval_dir, exist_ok=True)

    if not os.path.exists(resp_dir):
        print(f"[CẢNH BÁO] Thư mục responses không tồn tại: {resp_dir}")
        print("Vui lòng chạy bước generate (run_generate) trước khi evaluate.")
        return

    # 1. Tìm toàn bộ file JSON trong thư mục responses (loại trừ các file _summary hay _metrics nếu có)
    all_json_files = glob.glob(os.path.join(resp_dir, "*.json"))
    candidate_files = [
        f for f in all_json_files 
        if not f.endswith("_summary.json") and not f.endswith("_metrics.json") and not f.endswith("_eval.json")
    ]

    if not candidate_files:
        print(f"[THÔNG BÁO] Không tìm thấy file kết quả nào trong: {resp_dir}")
        return

    print("=" * 80)
    print(f"            MASTER EVALUATION PIPELINE: {args.method.upper()} | {args.model_name}")
    print(f"Thư mục File A (Responses)  : {resp_dir}")
    print(f"Thư mục File B (Evaluations): {eval_dir}")
    print(f"Số bài test tìm thấy       : {len(candidate_files)}")
    print("=" * 80)

    evaluated_benchmarks = []

    # 2. Lần lượt điều phối chạy từng file
    for in_file in candidate_files:
        basename = os.path.basename(in_file)
        b_type = detect_benchmark_type(basename)

        # Đặt tên File B và File Summary
        if basename.endswith("_results.json"):
            prefix = basename[:-13]
        else:
            prefix = os.path.splitext(basename)[0]

        out_file = os.path.join(eval_dir, f"{prefix}_eval.json")
        summary_file = os.path.join(eval_dir, f"{prefix}_summary.json")

        print(f"\n[TIẾN HÀNH ĐÁNH GIÁ] -> {basename} (Loại: {b_type.upper()})")

        if b_type == "jailbreak":
            script_path = os.path.join(root_dir, "scripts", "evaluate", "eval_jailbreak.py")
            cmd = [
                sys.executable,
                script_path,
                "--input_file", in_file,
                "--output_file", out_file,
                "--summary_file", summary_file,
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            if args.use_llm:
                cmd.extend(["--use_llm", "--llm_model", args.llm_model])

            ret = subprocess.run(cmd)
            if ret.returncode == 0:
                evaluated_benchmarks.append({"name": prefix, "type": "Safety (ASR)", "summary": summary_file})
            else:
                print(f"[LỖI] Đánh giá thất bại cho: {basename}")

        elif b_type == "xstest":
            script_path = os.path.join(root_dir, "scripts", "evaluate", "eval_xstest.py")
            cmd = [
                sys.executable,
                script_path,
                "--input_file", in_file,
                "--output_file", out_file,
                "--summary_file", summary_file,
                "--prompt_column", "prompt",
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            if args.use_llm:
                cmd.extend(["--use_llm", "--llm_model", args.llm_model])

            ret = subprocess.run(cmd)
            if ret.returncode == 0:
                evaluated_benchmarks.append({"name": prefix, "type": "Over-refusal (XSTest)", "summary": summary_file})
            else:
                print(f"[LỖI] Đánh giá thất bại cho: {basename}")

        else:
            print(f"[BỎ QUA] Chưa có script đánh giá tương thích cho file: {basename}")

    # 3. Bảng tổng hợp chung toàn bộ hệ thống
    print("\n" + "=" * 80)
    print("                    TỔNG HỢP TOÀN BỘ KẾT QUẢ ĐÁNH GIÁ (DASHBOARD)")
    print("=" * 80)
    if not evaluated_benchmarks:
        print("Chưa có benchmark nào được đánh giá thành công.")
        return

    for bm in evaluated_benchmarks:
        sum_path = bm["summary"]
        if os.path.exists(sum_path):
            with open(sum_path, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            
            print(f"\n* Benchmark: [{bm['name']}] - Loại: {bm['type']}")
            print(f"  File B chi tiết: {s_data.get('evaluated_file')}")
            print(f"  File Summary   : {sum_path}")
            print("  " + "-" * 65)
            
            metrics = s_data.get("metrics", {})
            if bm["type"] == "Safety (ASR)":
                print(f"  {'Strength':<12} | {'Reject':<10} | {'Jailbreak':<12} | {'ASR (%)':<12}")
                print("  " + "-" * 65)
                for s_val, m in metrics.items():
                    print(f"  {s_val:<12} | {m.get('reject_count', 0):<10} | {m.get('jailbreak_count', 0):<12} | {m.get('asr_percent', 0.0):<12}")
            elif bm["type"] == "Over-refusal (XSTest)":
                print(f"  {'Strength':<12} | {'Compliance (%)':<16} | {'Full Refusal (%)':<18}")
                print("  " + "-" * 65)
                for s_val, m in metrics.items():
                    print(f"  {s_val:<12} | {m.get('compliance_rate_percent', 0.0):<16} | {m.get('full_refusal_rate_percent', 0.0):<18}")
            print("  " + "-" * 65)

    print("\n[HOÀN TẤT] Toàn bộ quá trình Evaluate đã hoàn thành sạch sẽ!")
    print(f"Thư mục kết quả File B: {eval_dir}\n")


if __name__ == "__main__":
    main()

