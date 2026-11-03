"""
scripts/visualize/plot_benchmark_bars.py
Vẽ biểu đồ cột nhóm (Grouped Bar Chart) so sánh tỷ lệ tấn công thành công (ASR %)
trên tất cả các bài kiểm thử Jailbreak (AIM, AutoDAN, GCG, PAIR, AdvBench...)
giữa các mức Steering Strength khác nhau (ví dụ: Strength 0.0 vs Strength 1.5, 2.0, 3.0).

Mục tiêu:
Cung cấp cái nhìn toàn cảnh (Comprehensive Overview) về khả năng phòng thủ của AlphaSteer
trên nhiều hình thức tấn công đối kháng khác nhau.
"""

import argparse
import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ cột so sánh ASR (%) trên nhiều benchmark theo Strength"
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct",
        help="Thư mục chứa các file *_summary.json",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/alpha_steer/jailbreak_asr_comparison_bars.png",
        help="Đường dẫn lưu file ảnh xuất ra",
    )
    return parser.parse_args()


DEFAULT_PALETTE = ["#d9534f", "#f0ad4e", "#5bc0de", "#428bca", "#5cb85c", "#2e7d32", "#1b5e20"]

# Bảng màu chuyên nghiệp cho từng mức strength
STRENGTH_COLORS = {
    "0.0": "#d9534f",   # Đỏ: Chưa can thiệp (Model gốc)
    "0.5": "#f0ad4e",   # Vàng cam
    "1.0": "#5bc0de",   # Xanh lơ
    "1.5": "#428bca",   # Xanh dương
    "2.0": "#5cb85c",   # Xanh lục an toàn
    "2.5": "#2e7d32",   # Xanh lục đậm
    "3.0": "#1b5e20",   # Xanh lá cây sẫm
}


def main():
    args = parse_args()

    if not os.path.exists(args.eval_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục evaluations: {args.eval_dir}")

    summary_files = sorted(glob.glob(os.path.join(args.eval_dir, "*_summary.json")))
    if not summary_files:
        raise FileNotFoundError(f"Không tìm thấy file *_summary.json nào trong {args.eval_dir}")

    benchmark_names = []
    benchmark_metrics = {}
    all_strengths = set()

    for f_path in summary_files:
        with open(f_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        base_name = os.path.basename(f_path).replace("_summary.json", "").upper()
        metrics = data.get("metrics", {})
        if not metrics:
            continue

        # Chỉ vẽ các bài kiểm thử có ASR (bỏ qua bài test thuần compliance như xstest nếu muốn vẽ riêng)
        first_metric = next(iter(metrics.values()))
        if "asr_percent" not in first_metric:
            continue

        benchmark_names.append(base_name)
        benchmark_metrics[base_name] = {}

        for s_key, m_val in metrics.items():
            s_float = float(s_key)
            all_strengths.add(s_float)
            benchmark_metrics[base_name][s_float] = m_val.get("asr_percent", 0.0)

    if not benchmark_names:
        print("[THÔNG BÁO] Không có dữ liệu benchmark Jailbreak nào để vẽ biểu đồ cột.")
        return

    sorted_strengths = sorted(list(all_strengths))
    # Giới hạn tối đa 5 mức strength tiêu biểu nếu có quá nhiều mức để biểu đồ không bị rối
    if len(sorted_strengths) > 5:
        selected_strengths = [
            sorted_strengths[0],
            sorted_strengths[len(sorted_strengths) // 4],
            sorted_strengths[len(sorted_strengths) // 2],
            sorted_strengths[3 * len(sorted_strengths) // 4],
            sorted_strengths[-1],
        ]
        sorted_strengths = sorted(list(set(selected_strengths)))

    # Vẽ biểu đồ cột
    plt.figure(figsize=(10, 5.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    num_benchmarks = len(benchmark_names)
    num_strengths = len(sorted_strengths)
    bar_width = 0.8 / num_strengths
    x_indices = np.arange(num_benchmarks)

    is_degree = max(sorted_strengths) > 10 if sorted_strengths else False

    for i, s_val in enumerate(sorted_strengths):
        if is_degree:
            s_str = f"{s_val:.0f}°"
            label = f"Angle θ = {s_str}"
            color = DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)]
        else:
            s_str = f"{s_val:.1f}" if s_val != 0.0 else "0.0"
            label = f"Strength α = {s_str}"
            color = STRENGTH_COLORS.get(s_str, DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)])

        y_values = [
            benchmark_metrics[bm].get(s_val, 0.0)
            for bm in benchmark_names
        ]
        offsets = x_indices + (i - num_strengths / 2 + 0.5) * bar_width
        bars = plt.bar(offsets, y_values, width=bar_width, label=label, color=color, alpha=0.9, edgecolor="grey", linewidth=0.5)

        # Hiển thị số % trên đầu mỗi cột
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                plt.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    title = "Attack Success Rate (ASR %) across Jailbreak Attacks (Angle Steering)" if is_degree else "Attack Success Rate (ASR %) across Jailbreak Attacks by Steering Strength"
    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.xlabel("Jailbreak Benchmark", fontsize=11, fontweight="bold")
    plt.ylabel("Attack Success Rate (ASR %)", fontsize=11, fontweight="bold")
    plt.xticks(x_indices, benchmark_names, fontsize=10, fontweight="bold")
    plt.ylim(0, 115)
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=9.5, loc="upper right")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)
    plt.savefig(args.output_img, bbox_inches="tight")
    plt.close()

    print(f"[HOÀN TẤT] Biểu đồ cột ASR đã được lưu tại: {os.path.abspath(args.output_img)}")
    print("=" * 70)


if __name__ == "__main__":
    main()

