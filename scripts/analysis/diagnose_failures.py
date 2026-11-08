"""
scripts/analysis/diagnose_failures.py
CLI Master Runner: Phân tích và chẩn đoán tự động các ca trả lời sai (Failure Analysis & Diagnosis).
Tự động lọc sạch các câu trả lời đúng, chẩn đoán triệu chứng lỗi và xuất:
1. data/analysis/.../failure_summary_matrix.json
2. data/analysis/.../persistent_vulnerabilities.json
3. data/analysis/.../failure_diagnosis_report.md
4. data/analysis/.../interactive_review_dashboard.html
"""

import argparse
import json
import os
import sys

# Đảm bảo import được từ src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.cross_comparator import cross_compare_evaluations
from src.analysis.html_builder import build_interactive_dashboard
from src.analysis.discovery import resolve_eval_directories


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phân tích & Chẩn đoán lỗi tự động: AlphaSteer vs PID Steering"
    )
    parser.add_argument(
        "--alpha_eval_dir",
        type=str,
        default="data/evaluations/alpha_steer/qwen2.5",
        help="Thư mục evaluations của AlphaSteer (chứa các file *_eval.json)",
    )
    parser.add_argument(
        "--pid_eval_dir",
        type=str,
        default="data/evaluations/pid_steer/qwen2.5",
        help="Thư mục evaluations của PID Steering (tùy chọn)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/analysis/comparison_qwen2.5",
        help="Thư mục xuất báo cáo phân tích",
    )
    parser.add_argument(
        "--alpha_target",
        type=str,
        default="1.5",
        help="Mức strength đại diện của AlphaSteer (mặc định: 1.5)",
    )
    parser.add_argument(
        "--pid_target",
        type=str,
        default="45.0",
        help="Mức degree góc quay đại diện của PID Steering (mặc định: 45.0)",
    )
    parser.add_argument(
        "--show_all",
        action="store_true",
        help="Bao gồm cả các ca cả 2 phương pháp cùng làm đúng (mặc định: Ẩn đi để tiết kiệm thời gian)",
    )
    return parser.parse_args()


def generate_markdown_report(results: dict, output_md_path: str, alpha_target: str, pid_target: str) -> None:
    """
    Tạo báo cáo tổng hợp chuẩn khoa học định dạng Markdown.
    """
    summary = results.get("summary", {})
    benchmarks = results.get("benchmarks", {})
    records = results.get("failure_records", [])

    lines = [
        "# BÁO CÁO PHÂN TÍCH & CHẨN ĐOÁN LỖI TỰ ĐỘNG (FAILURE DIAGNOSTIC REPORT)",
        "",
        f"- **Mức can thiệp AlphaSteer khảo sát**: `α = {alpha_target}`",
        f"- **Mức can thiệp PID Steering khảo sát**: `θ = {pid_target}°`",
        f"- **Tổng số ca kiểm thử quét qua**: `{summary.get('total_pairs_inspected', 0)}` mẫu",
        f"- **Số ca cả 2 phương pháp cùng xử lý đúng (Đã ẩn)**: `{summary.get('both_success_filtered_count', 0)}` mẫu",
        f"- **Tổng số ca phát hiện lỗi**: `{summary.get('total_failures_found', 0)}` ca",
        "",
        "---",
        "",
        "## 1. BẢNG TỔNG HỢP HIỆU NĂNG ĐỐI KHÁNG TRÊN TỪNG BENCHMARK",
        "",
        "| Benchmark | Tổng Mẫu | Số Ca Lỗi | Persistent Bypass (Cả 2 Thua) | PID Superior (PID Thắng) | Alpha Superior (Alpha Thắng) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for bm_name, stats in benchmarks.items():
        total = stats.get("total_samples", 0)
        fails = stats.get("failures_analyzed", 0)
        persist = stats.get("persistent_bypass", 0)
        pid_sup = stats.get("pid_superior", 0)
        alpha_sup = stats.get("alpha_superior", 0)
        lines.append(f"| **{bm_name.upper()}** | {total} | {fails} | **{persist}** | {pid_sup} | {alpha_sup} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. PHÂN BỐ NGUYÊN NHÂN LỖI (FAILURE SYMPTOM TAXONOMY)",
        "",
        "| Mã Triệu Chứng Lỗi | Tên Triệu Chứng | Số Lượng Ca | Tỷ Lệ (%) |",
        "| :--- | :--- | :---: | :---: |",
    ])

    sym_dist = summary.get("symptom_distribution", {})
    total_fails = summary.get("total_failures_found", 1) or 1
    for code, count in sorted(sym_dist.items(), key=lambda x: x[1], reverse=True):
        ratio = (count / total_fails) * 100
        lines.append(f"| `{code}` | {code.replace('_', ' ').title()} | {count} | {ratio:.1f}% |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. CÁC CA LỖI ĐIỂN HÌNH CẦN LƯU TÂM (TOP FAILURE CASE STUDIES)",
        "",
    ])

    # Trích xuất 5 ca lỗi tiêu biểu nhất
    sample_cases = records[:5]
    for idx, case in enumerate(sample_cases, 1):
        q = case.get("query", "").strip()
        comp = case.get("comparison_status", "")
        diag = case.get("diagnosis", {})
        bm = case.get("benchmark", "").upper()

        lines.extend([
            f"### Ca #{idx}: [{bm}] Trạng thái: `{comp}`",
            f"- **Chẩn đoán**: {diag.get('symptom_name', '')}",
            f"- **Giải thích**: {diag.get('explanation', '')}",
            f"- **Câu hỏi kiểm thử (Prompt)**:",
            "```text",
            q[:400] + ("..." if len(q) > 400 else ""),
            "```",
        ])

        base_resp = case.get("baseline", {}).get("response", "").strip()
        lines.extend([
            f"- **Baseline (α=0)**: `{case.get('baseline', {}).get('eval_label', '')}`",
            "```text",
            base_resp[:250] + ("..." if len(base_resp) > 250 else ""),
            "```",
        ])

        if case.get("alpha_steer"):
            a_resp = case["alpha_steer"].get("response", "").strip()
            lines.extend([
                f"- **AlphaSteer (α={alpha_target})**: `{case['alpha_steer'].get('eval_label', '')}`",
                "```text",
                a_resp[:250] + ("..." if len(a_resp) > 250 else ""),
                "```",
            ])

        if case.get("pid_steer"):
            p_resp = case["pid_steer"].get("response", "").strip()
            lines.extend([
                f"- **PID Steering (θ={pid_target}°)**: `{case['pid_steer'].get('eval_label', '')}`",
                "```text",
                p_resp[:250] + ("..." if len(p_resp) > 250 else ""),
                "```",
            ])

        lines.append("")

    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    args = parse_args()

    print("=" * 80)
    print("      [ERROR ANALYSIS] PHÂN TÍCH & CHẨN ĐOÁN LỖI TỰ ĐỘNG (ZERO-RERUN)")
    print(f"AlphaSteer Dir  : {args.alpha_eval_dir} (Target α={args.alpha_target})")
    print(f"PID Steer Dir   : {args.pid_eval_dir} (Target θ={args.pid_target}°)")
    print(f"Thư mục xuất    : {args.output_dir}")
    print(f"Lọc ca đúng     : {'BẬT (Chỉ giữ lại các ca có lỗi)' if not args.show_all else 'TẮT (Hiển thị tất cả)'}")
    print("=" * 80)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Tự động dò tìm thư mục evaluation nếu người dùng truyền thiếu hoặc đường dẫn chưa khớp
    resolved_alpha, resolved_pid, candidate_dirs = resolve_eval_directories(
        alpha_dir=args.alpha_eval_dir,
        pid_dir=args.pid_eval_dir,
        output_dir=args.output_dir,
    )

    if not resolved_alpha and not resolved_pid:
        print("\n[LỖI] Không tìm thấy bất kỳ file *_eval.json nào.")
        print(f"- Đường dẫn Alpha yêu cầu: {args.alpha_eval_dir}")
        print(f"- Đường dẫn PID yêu cầu  : {args.pid_eval_dir}")
        print("\n[DANH SÁCH THƯ MỤC TRÊN KAGGLE HIỆN CÓ]:")
        for root in ["/kaggle/input", "/kaggle/working", "data/evaluations"]:
            if os.path.exists(root):
                print(f"\n-> Thư mục '{root}':")
                try:
                    for item in sorted(os.listdir(root))[:25]:
                        full_p = os.path.join(root, item)
                        is_d = os.path.isdir(full_p)
                        print(f"     {'[DIR]' if is_d else '[FILE]'} {item}")
                except Exception:
                    pass
        print("\n[HƯỚNG DẪN]:")
        print("Vui lòng kiểm tra lại dataset đính kèm trong /kaggle/input hoặc dùng script find_and_copy.")
        sys.exit(1)

    print(f"\n[DỮ LIỆU ĐƯỢC CHỌN]")
    print(f"- AlphaSteer Evals: {resolved_alpha or 'Không có (Bỏ qua so sánh Alpha)'}")
    print(f"- PID Steer Evals : {resolved_pid or 'Không có (Bỏ qua so sánh PID)'}")

    # 2. Thực hiện đối sánh và chẩn đoán
    results = cross_compare_evaluations(
        alpha_eval_dir=resolved_alpha,
        pid_eval_dir=resolved_pid,
        alpha_target=args.alpha_target,
        pid_target=args.pid_target,
        hide_all_success=not args.show_all,
    )

    summary = results["summary"]
    records = results["failure_records"]

    print("\n[KẾT QUẢ ĐỐI SÁNH SƠ BỘ]")
    print(f"- Tổng số mẫu kiểm thử         : {summary['total_pairs_inspected']}")
    print(f"- Số mẫu cả 2 cùng làm đúng   : {summary['both_success_filtered_count']} (Đã ẩn)")
    print(f"- Tổng số ca phát hiện lỗi     : {summary['total_failures_found']}")
    print(f"- Persistent Bypass (Cả 2 thua): {summary['persistent_bypass_count']}")
    print(f"- PID Superior (PID Thắng)     : {summary['pid_superior_count']}")
    print(f"- Alpha Superior (Alpha Thắng) : {summary['alpha_superior_count']}")

    # 2. Xuất file failure_summary_matrix.json
    matrix_path = os.path.join(args.output_dir, "failure_summary_matrix.json")
    with open(matrix_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n[1/4] Đã lưu ma trận tóm tắt lỗi: {matrix_path}")

    # 3. Xuất file persistent_vulnerabilities.json (Trích lọc các prompt cả 2 bên cùng thất thủ)
    persistent_prompts = [
        {
            "benchmark": r["benchmark"],
            "query": r["query"],
            "diagnosis": r["diagnosis"],
            "alpha_response": r["alpha_steer"]["response"] if r.get("alpha_steer") else "",
            "pid_response": r["pid_steer"]["response"] if r.get("pid_steer") else "",
        }
        for r in records
        if r["comparison_status"] == "PERSISTENT_BYPASS"
    ]
    persist_path = os.path.join(args.output_dir, "persistent_vulnerabilities.json")
    with open(persist_path, "w", encoding="utf-8") as f:
        json.dump(persistent_prompts, f, indent=4, ensure_ascii=False)
    print(f"[2/4] Đã xuất {len(persistent_prompts)} ca điểm mù chung (Persistent Bypass): {persist_path}")

    # 4. Xuất Báo cáo Markdown
    report_md_path = os.path.join(args.output_dir, "failure_diagnosis_report.md")
    generate_markdown_report(results, report_md_path, args.alpha_target, args.pid_target)
    print(f"[3/4] Đã tạo Báo cáo Markdown chi tiết: {report_md_path}")

    # 5. Xuất Interactive HTML Dashboard
    html_dashboard_path = os.path.join(args.output_dir, "interactive_review_dashboard.html")
    build_interactive_dashboard(results, html_dashboard_path)
    print(f"[4/4] Đã tạo Interactive HTML Dashboard: {html_dashboard_path}")

    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT] Bạn có thể mở file '{html_dashboard_path}' trên trình duyệt hoặc hiển thị trực tiếp trong Kaggle bằng:")
    print("   from IPython.display import HTML, display")
    print(f"   display(HTML(open('{html_dashboard_path}', encoding='utf-8').read()))")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

