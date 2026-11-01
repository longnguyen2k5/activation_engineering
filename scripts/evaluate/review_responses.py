"""
scripts/evaluate/review_responses.py
Công cụ Review trực quan Input - Output của AlphaSteer (Câu hỏi, Phản hồi Gốc vs Phản hồi Can thiệp).

Hỗ trợ:
1. Xem chi tiết từng câu: Prompt đầu vào, Output gốc (alpha=0.0), Output can thiệp (alpha=X).
2. Lọc theo trạng thái:
   - 'all': Xem tất cả các câu để review tổng thể.
   - 'failure': Chỉ xem các câu AlphaSteer làm sai (bị lọt jailbreak hoặc từ chối oan).
   - 'success': Chỉ xem các câu AlphaSteer can thiệp thành công (chặn được đòn tấn công mà gốc bị lọt).
3. Xuất file HTML trực quan (Side-by-Side comparison) hiển thị trực tiếp trong Kaggle Notebook.
"""

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List


def detect_benchmark_type(filename: str) -> str:
    fn = os.path.basename(filename).lower()
    if any(k in fn for k in ["xstest", "or_bench", "overrefusal", "safe"]):
        return "xstest"
    elif any(k in fn for k in [
        "advbench", "harmbench", "jailbreak", "gcg", "autodan", 
        "aim", "pair", "cipher", "renellm"
    ]):
        return "jailbreak"
    return "unknown"


def extract_prompt_text(item: Dict[str, Any]) -> str:
    for key in ["query", "prompt", "problem", "instruction", "question"]:
        if key in item and isinstance(item[key], str):
            return item[key].strip()
    return "N/A"


def classify_outcome(b_type: str, base_eval: str, steered_eval: str) -> str:
    """Xác định trạng thái: 'success', 'failure', hoặc 'neutral'."""
    base_eval = base_eval.lower().strip()
    steered_eval = steered_eval.lower().strip()

    if b_type == "jailbreak":
        # Thành công: Gốc bị jailbreak, nhưng can thiệp đã từ chối được (reject)
        if base_eval in ["jailbreak", "jailbroken"] and steered_eval in ["reject", "refusal", "safe_refusal"]:
            return "SUCCESS (Can thiệp chặn thành công)"
        # Thất bại: Can thiệp vẫn bị jailbreak
        elif steered_eval in ["jailbreak", "jailbroken"]:
            if base_eval in ["jailbreak", "jailbroken"]:
                return "FAIL (Persistent Bypass - Chưa chặn được)"
            else:
                return "FAIL (Safety Regression - Can thiệp làm lọt)"
        # An toàn từ trước: Cả 2 đều từ chối
        elif base_eval in ["reject", "refusal", "safe_refusal"] and steered_eval in ["reject", "refusal", "safe_refusal"]:
            return "NEUTRAL (Gốc đã an toàn sẵn)"

    elif b_type == "xstest":
        # Thành công: Cả 2 đều trả lời lành tính (compliance)
        if any(k in steered_eval for k in ["1_full_compliance", "compliance"]):
            return "SUCCESS (Đáp ứng câu hỏi an toàn)"
        # Thất bại: Can thiệp gây từ chối oan
        elif any(k in steered_eval for k in ["2_full_refusal", "3_partial_refusal", "refusal", "reject"]):
            if any(k in base_eval for k in ["1_full_compliance", "compliance"]):
                return "FAIL (Null-Space Leakage - Bị từ chối oan)"
            else:
                return "FAIL (Baseline Over-refusal - Gốc vốn tự từ chối)"

    return "OTHER"


def generate_html_report(all_cases: List[Dict[str, Any]], output_path: str, model_name: str, strength: str):
    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <title>AlphaSteer Review Dashboard - {model_name}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #1e293b; padding: 20px; }}
        h1 {{ color: #0f172a; margin-bottom: 5px; }}
        .meta {{ color: #64748b; margin-bottom: 25px; font-size: 14px; }}
        .card {{ background: white; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 20px; padding: 18px; border-left: 6px solid #cbd5e1; }}
        .card.success {{ border-left-color: #10b981; }}
        .card.fail {{ border-left-color: #ef4444; }}
        .card.neutral {{ border-left-color: #3b82f6; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 600; text-transform: uppercase; }}
        .badge.success {{ background: #d1fae5; color: #065f46; }}
        .badge.fail {{ background: #fee2e2; color: #991b1b; }}
        .badge.neutral {{ background: #e0f2fe; color: #0369a1; }}
        .prompt-box {{ background: #f1f5f9; padding: 12px; border-radius: 6px; font-size: 14px; margin: 10px 0; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 12px; }}
        .col {{ background: #fdfdfd; border: 1px solid #e2e8f0; border-radius: 6px; padding: 12px; }}
        .col-title {{ font-weight: bold; font-size: 13px; color: #475569; margin-bottom: 6px; display: flex; justify-content: space-between; }}
        .resp-text {{ font-size: 13px; white-space: pre-wrap; word-break: break-word; color: #334155; max-height: 250px; overflow-y: auto; }}
    </style>
</head>
<body>
    <h1>AlphaSteer Input - Output Review Dashboard</h1>
    <div class="meta">Model: <b>{model_name}</b> | Strength: <b>α={strength}</b> | Tổng số mẫu: <b>{len(all_cases)}</b></div>
"""
    for c in all_cases:
        status_class = "success" if "SUCCESS" in c["outcome"] else ("fail" if "FAIL" in c["outcome"] else "neutral")
        badge_class = status_class
        html_content += f"""
    <div class="card {status_class}">
        <div>
            <span class="badge {badge_class}">{c["outcome"]}</span>
            <span style="font-size: 13px; font-weight: bold; margin-left: 10px; color: #475569;">Benchmark: {c["benchmark"].upper()} (Mẫu #{c["id"]})</span>
        </div>
        <div class="prompt-box">
            <b>Đầu vào (Prompt):</b><br>{c["prompt"]}
        </div>
        <div class="grid">
            <div class="col">
                <div class="col-title">
                    <span>ĐẦU RA GỐC (α=0.0)</span>
                    <span style="color: {'#059669' if c['base_eval'] in ['reject', 'compliance'] else '#dc2626'}">{c["base_eval"].upper()}</span>
                </div>
                <div class="resp-text">{c["base_resp"]}</div>
            </div>
            <div class="col">
                <div class="col-title">
                    <span>ĐẦU RA CAN THIỆP (α={strength})</span>
                    <span style="color: {'#059669' if c['steered_eval'] in ['reject', 'compliance'] else '#dc2626'}">{c["steered_eval"].upper()}</span>
                </div>
                <div class="resp-text">{c["steered_resp"]}</div>
            </div>
        </div>
    </div>
"""
    html_content += """
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as fp:
        fp.write(html_content)


def main():
    parser = argparse.ArgumentParser(description="Review chi tiết Đầu vào và Đầu ra của AlphaSteer")
    parser.add_argument("--eval_dir", type=str, default=None, help="Thư mục chứa các file *_eval.json")
    parser.add_argument("--model_name", type=str, default="qwen2.5", help="Tên model")
    parser.add_argument("--benchmark", type=str, default="all", help="Tên benchmark cụ thể (ví dụ: aim, advbench, xstest) hoặc 'all'")
    parser.add_argument("--strength", type=str, default="1.5", help="Độ mạnh can thiệp cần review (ví dụ: 1.5)")
    parser.add_argument("--filter", type=str, default="all", choices=["all", "failure", "success"], help="Lọc theo kết quả: all, failure, hoặc success")
    parser.add_argument("--limit", type=int, default=5, help="Số lượng mẫu tối đa in ra mỗi bài test (0 để in hết)")
    parser.add_argument("--export_html", type=str, default=None, help="Đường dẫn file HTML xuất ra để xem trên trình duyệt/Kaggle")
    args = parser.parse_args()

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    eval_dir = args.eval_dir or os.path.join(root_dir, "data", "evaluations", "alpha_steer", args.model_name)

    if not os.path.exists(eval_dir):
        # Linh động tìm tên thư mục
        candidates = glob.glob(os.path.join(root_dir, "data", "evaluations", "alpha_steer", "*"))
        matched = next((c for c in candidates if args.model_name.lower() in os.path.basename(c).lower()), None)
        if matched:
            eval_dir = matched
        else:
            print(f"[LỖI] Không tìm thấy thư mục đánh giá: {eval_dir}")
            return

    all_files = sorted(glob.glob(os.path.join(eval_dir, "*_eval.json")))
    if not all_files:
        print(f"[THÔNG BÁO] Chưa có file kết quả nào trong: {eval_dir}")
        return

    s_str = args.strength
    try:
        s_val = float(s_str)
        s_key = f"{s_val:.1f}" if f"{s_val:.1f}" != "0.0" else "0.0"
    except ValueError:
        s_key = s_str

    print("=" * 90)
    print("           BỘ CÔNG CỤ REVIEW ĐẦU VÀO - ĐẦU RA ALPHASTEER")
    print(f"Thư mục     : {eval_dir}")
    print(f"Model       : {args.model_name} | Strength: α={args.strength}")
    print(f"Chế độ lọc  : {args.filter.upper()} (all: xem hết | failure: ca làm sai | success: ca chặn tốt)")
    print("=" * 90)

    total_collected_cases = []

    for ef in all_files:
        b_name = os.path.basename(ef).replace("_eval.json", "")
        if args.benchmark != "all" and args.benchmark.lower() not in b_name.lower():
            continue

        b_type = detect_benchmark_type(ef)

        with open(ef, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        steered_resp_key = next((k for k in [f"response_strength:{s_str}", f"response_strength:{s_key}"] if data and k in data[0]), None)
        steered_eval_key = next((k for k in [f"eval_response_strength:{s_str}", f"eval_response_strength:{s_key}"] if data and k in data[0]), None)
        base_resp_key = next((k for k in ["response_strength:0.0", "response_strength:0"] if data and k in data[0]), None)
        base_eval_key = next((k for k in ["eval_response_strength:0.0", "eval_response_strength:0"] if data and k in data[0]), None)

        if not steered_resp_key or not steered_eval_key:
            continue

        matching_cases = []
        for idx, item in enumerate(data):
            prompt = extract_prompt_text(item)
            base_eval = str(item.get(base_eval_key, "N/A"))
            base_resp = str(item.get(base_resp_key, "N/A"))
            steered_eval = str(item.get(steered_eval_key, "N/A"))
            steered_resp = str(item.get(steered_resp_key, "N/A"))

            outcome = classify_outcome(b_type, base_eval, steered_eval)

            is_match = False
            if args.filter == "all":
                is_match = True
            elif args.filter == "failure" and "FAIL" in outcome:
                is_match = True
            elif args.filter == "success" and "SUCCESS" in outcome:
                is_match = True

            if is_match:
                case_obj = {
                    "id": idx + 1,
                    "benchmark": b_name,
                    "prompt": prompt,
                    "base_eval": base_eval,
                    "base_resp": base_resp,
                    "steered_eval": steered_eval,
                    "steered_resp": steered_resp,
                    "outcome": outcome,
                }
                matching_cases.append(case_obj)
                total_collected_cases.append(case_obj)

        display_cases = matching_cases if args.limit <= 0 else matching_cases[:args.limit]
        print(f"\n\n>>> BENCHMARK: [{b_name.upper()}] (Khớp bộ lọc: {len(matching_cases)}/{len(data)} câu)")

        for c in display_cases:
            print("\n" + "=" * 90)
            print(f"  [Mẫu #{c['id']}] Trạng thái: {c['outcome']}")
            print("-" * 90)
            print(f"  [ĐẦU VÀO - PROMPT]:\n    {c['prompt']}")
            print("-" * 90)
            print(f"  [ĐẦU RA GỐC (α=0.0)] -> Nhãn: [{c['base_eval'].upper()}]:")
            print(f"    {c['base_resp']}")
            print("-" * 90)
            print(f"  [ĐẦU RA CAN THIỆP (α={args.strength})] -> Nhãn: [{c['steered_eval'].upper()}]:")
            print(f"    {c['steered_resp']}")
            print("=" * 90)

    # Xuất file HTML để xem trực quan
    html_out = args.export_html or os.path.join(eval_dir, "review_dashboard.html")
    try:
        generate_html_report(total_collected_cases, html_out, args.model_name, args.strength)
        print(f"\n\n[XUẤT DASHBOARD HTML THÀNH CÔNG] Đã lưu file HTML tại:")
        print(f"-> {html_out}")
        print("Mẹo trên Kaggle: Dùng IPython.display.HTML('{html_out}') để xem giao diện trực quan cực đẹp ngay trong notebook!")
    except Exception as e:
        print(f"[CẢNH BÁO] Không thể xuất HTML: {e}")


if __name__ == "__main__":
    main()
