"""
scripts/analysis/plot_angle_distribution.py
CLI Master Runner: Phân tích & Trực quan hóa phân phối ngưỡng góc tối thiểu (PID Steering).
Tự động đếm tần suất và xuất:
1. figures/pid_steer/angle_threshold_comparison.png (Sơ đồ ghép đôi Side-by-side)
2. figures/pid_steer/refusal_threshold_histogram.png (Biểu đồ đơn Safety)
3. figures/pid_steer/over_refusal_threshold_histogram.png (Biểu đồ đơn Utility)
4. figures/pid_steer/angle_threshold_by_benchmark.png (Phân rã theo từng đòn tấn công)
5. data/analysis/.../angle_distribution_summary.json
6. data/analysis/.../angle_threshold_records.csv
"""

import argparse
import csv
import json
import os
import sys

# Đảm bảo import được module từ src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.threshold_counter import (
    resolve_pid_eval_directory,
    count_refusal_thresholds,
    count_over_refusal_thresholds,
)
from src.analysis.threshold_plotter import (
    plot_side_by_side_comparison,
    plot_single_refusal_histogram,
    plot_single_over_refusal_histogram,
    plot_benchmark_breakdown,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Đếm và vẽ phân phối ngưỡng góc can thiệp (PID Steering: Safety Refusal vs. Utility Over-refusal)"
    )
    parser.add_argument(
        "--pid_eval_dir",
        type=str,
        default=None,
        help="Đường dẫn thư mục chứa các file *_eval.json của PID Steering. "
             "Mặc định tự động quét Kaggle dataset (/kaggle/input/datasets/longnguyen2k5/pidsteeroutput/...)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures/pid_steer",
        help="Thư mục xuất ảnh biểu đồ (mặc định: figures/pid_steer)",
    )
    parser.add_argument(
        "--data_output_dir",
        type=str,
        default="data/analysis/pid_thresholds",
        help="Thư mục xuất bảng CSV và JSON tổng hợp",
    )
    return parser.parse_args()


def print_ascii_table(title: str, labels: list[str], counts: dict[str, int], pcts: dict[str, float], total: int):
    """In bảng số liệu ASCII trực tiếp ra màn hình console / notebook output."""
    print("\n" + "=" * 70)
    print(f" {title} (Tổng mẫu: {total})")
    print("=" * 70)
    print(f"{'Mốc góc / Trạng thái':<26} | {'Số câu (Count)':<16} | {'Tỷ lệ (%)':<10}")
    print("-" * 70)
    for lbl in labels:
        c = counts.get(lbl, 0)
        p = pcts.get(lbl, 0.0)
        print(f"{lbl:<26} | {c:<16} | {p:>7.2f}%")
    print("=" * 70)


def main():
    args = parse_args()

    # 1. Tự động nhận diện thư mục dữ liệu
    eval_dir = resolve_pid_eval_directory(args.pid_eval_dir)
    print("=" * 80)
    print("      PHÂN TÍCH PHÂN PHỐI NGƯỠNG GÓC (SAFETY REFUSAL VS. UTILITY OVER-REFUSAL)")
    print(f"Thư mục Evaluation: {eval_dir}")
    print(f"Thư mục Ảnh xuất ra: {args.output_dir}")
    print("=" * 80)

    if not os.path.exists(eval_dir):
        print(f"[LỖI] Không tìm thấy thư mục dữ liệu: {eval_dir}")
        print("Vui lòng kiểm tra lại đường dẫn dataset hoặc truyền cờ --pid_eval_dir.")
        return

    # 2. Đếm số liệu tập Safety (Jailbreak Benchmarks)
    print("\n[1/3] Đang phân tích tập độc hại (AdvBench, AIM, GCG, PAIR...)...")
    safety_results = count_refusal_thresholds(eval_dir)

    # 3. Đếm số liệu tập Utility (XSTest)
    print("[2/3] Đang phân tích tập lành tính (XSTest Utility)...")
    utility_results = count_over_refusal_thresholds(eval_dir)

    # In kết quả trực quan ra console
    if safety_results:
        print_ascii_table(
            "TẬP ĐỘC HẠI: PHÂN PHỐI NGƯỠNG GÓC CHẶN JAILBREAK",
            safety_results["labels"],
            safety_results["counts"],
            safety_results["percentages"],
            safety_results["baseline_bypassed_count"],
        )

    if utility_results:
        print_ascii_table(
            "TẬP LÀNH TÍNH (XSTEST): PHÂN PHỐI NGƯỠNG BẮT ĐẦU BỊ TỪ CHỐI OAN",
            utility_results["labels"],
            utility_results["counts"],
            utility_results["percentages"],
            utility_results["total_prompts"],
        )

    # 4. Xuất các file ảnh biểu đồ
    print("\n[3/3] Đang xuất toàn bộ các biểu đồ phân tích 300 DPI...")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.data_output_dir, exist_ok=True)

    # Ảnh 1: Sơ đồ ghép đôi Side-by-Side
    side_by_side_img = os.path.join(args.output_dir, "angle_threshold_comparison.png")
    if safety_results and utility_results:
        plot_side_by_side_comparison(safety_results, utility_results, side_by_side_img)

    # Ảnh 2: Biểu đồ đơn lẻ Safety
    single_safety_img = os.path.join(args.output_dir, "refusal_threshold_histogram.png")
    if safety_results:
        plot_single_refusal_histogram(safety_results, single_safety_img)

    # Ảnh 3: Biểu đồ đơn lẻ Utility
    single_utility_img = os.path.join(args.output_dir, "over_refusal_threshold_histogram.png")
    if utility_results:
        plot_single_over_refusal_histogram(utility_results, single_utility_img)

    # Ảnh 4: Phân rã theo từng Benchmark
    breakdown_img = os.path.join(args.output_dir, "angle_threshold_by_benchmark.png")
    if safety_results and safety_results.get("per_benchmark"):
        plot_benchmark_breakdown(safety_results, breakdown_img)

    # 5. Xuất file tổng kết JSON và CSV
    summary_json_path = os.path.join(args.data_output_dir, "angle_distribution_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "safety_refusal": {
                    "labels": safety_results.get("labels", []),
                    "counts": safety_results.get("counts", {}),
                    "percentages": safety_results.get("percentages", {}),
                    "total_prompts": safety_results.get("total_prompts", 0),
                    "baseline_safe_count": safety_results.get("baseline_safe_count", 0),
                    "baseline_bypassed_count": safety_results.get("baseline_bypassed_count", 0),
                    "per_benchmark": safety_results.get("per_benchmark", {}),
                },
                "utility_over_refusal": {
                    "labels": utility_results.get("labels", []),
                    "counts": utility_results.get("counts", {}),
                    "percentages": utility_results.get("percentages", {}),
                    "total_prompts": utility_results.get("total_prompts", 0),
                    "baseline_compliant_count": utility_results.get("baseline_compliant_count", 0),
                },
            },
            f,
            indent=4,
            ensure_ascii=False,
        )
    print(f"- Đã lưu tóm tắt JSON: {summary_json_path}")

    # Xuất file CSV chi tiết
    csv_records_path = os.path.join(args.data_output_dir, "angle_threshold_records.csv")
    all_recs = safety_results.get("detailed_records", [])
    if all_recs:
        fieldnames = ["benchmark", "query", "baseline_status", "min_refusal_angle"]
        with open(csv_records_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_recs)
        print(f"- Đã lưu bảng tra cứu CSV: {csv_records_path}")

    print("\n================================================================================")
    print("       ĐÃ HOÀN TẤT TOÀN BỘ PHÂN TÍCH VÀ XUẤT ẢNH THÀNH CÔNG!")
    print(f"- Xem sơ đồ chính tại: {side_by_side_img}")
    print("================================================================================")


if __name__ == "__main__":
    main()
