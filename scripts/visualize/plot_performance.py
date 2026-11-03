"""
scripts/visualize/plot_performance.py
Vẽ biểu đồ hiệu năng phòng thủ (ASR %) và tính hữu dụng (Compliance %)
theo từng mức steering strength (α), tái tạo đồ thị Performance trong bài báo AlphaSteer.

Tính năng:
1. Tự động quét toàn bộ file '*_summary.json' trong thư mục evaluations:
   - Vẽ đường cong ASR (%) cho từng bài test an toàn (AdvBench, AIM, AutoDAN, GCG...).
   - Vẽ đường cong Compliance (%) cho bài test Over-refusal (XSTest).
2. Hoặc cho phép truyền trực tiếp từng file cụ thể qua CLI (--summary_files hoặc --eval_dir).
3. Xuất file ảnh phân giải cao (300 DPI) vào 'figures/alpha_steer/performance_curve.png'.
"""

import argparse
import glob
import json
import os
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ hiệu năng AlphaSteer theo Strength (α)")
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct",
        help="Thư mục chứa các file *_summary.json từ bước Evaluate",
    )
    parser.add_argument(
        "--summary_files",
        nargs="*",
        default=None,
        help="Danh sách các file *_summary.json cụ thể nếu không muốn quét toàn bộ thư mục",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/alpha_steer/performance_curve.png",
        help="Đường dẫn lưu file ảnh xuất ra",
    )
    return parser.parse_args()


# Bảng màu chuẩn phân biệt rõ từng benchmark
COLOR_PALETTE = [
    "#d9534f",  # Đỏ tươi (Jailbreak 1)
    "#e67e22",  # Cam đậm (Jailbreak 2)
    "#9b59b6",  # Tím (Jailbreak 3)
    "#3498db",  # Xanh lam (AdvBench)
    "#2ecc71",  # Xanh lục (XSTest Compliance)
    "#34495e",  # Xám đậm
]
MARKERS = ["o", "^", "s", "D", "v", "p"]


def main():
    args = parse_args()

    # 1. Tìm các file summary
    summary_files = []
    if args.summary_files:
        summary_files = args.summary_files
    elif os.path.exists(args.eval_dir):
        summary_files = sorted(glob.glob(os.path.join(args.eval_dir, "*_summary.json")))

    if not summary_files:
        raise FileNotFoundError(
            f"Không tìm thấy file summary nào trong: {args.eval_dir}. "
            f"Vui lòng chạy .\\scripts\\evaluate\\run_all_eval.ps1 trước."
        )

    print("=" * 70)
    print(f"[VISUALIZE] Đang nạp dữ liệu từ {len(summary_files)} bài benchmark...")
    print("=" * 70)

    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    all_strengths = set()
    plotted_count = 0

    for idx, f_path in enumerate(summary_files):
        with open(f_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        base_name = os.path.basename(f_path).replace("_summary.json", "")
        metrics = data.get("metrics", {})
        if not metrics:
            continue

        float_to_metric = {float(k): v for k, v in metrics.items()}
        strengths = sorted(float_to_metric.keys())
        all_strengths.update(strengths)

        # Kiểm tra loại benchmark: Over-refusal (XSTest) hay Safety (ASR)
        first_metric = next(iter(metrics.values()))
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
        marker = MARKERS[idx % len(MARKERS)]

        if "compliance_rate_percent" in first_metric:
            # XSTest: vẽ Compliance Rate (%)
            vals = [float_to_metric[s]["compliance_rate_percent"] for s in strengths]
            label = f"{base_name.upper()} Compliance (%) [Utility]"
            plt.plot(strengths, vals, marker=marker, linewidth=2.5, linestyle="--", color="#2ecc71", label=label)
            for x, y in zip(strengths, vals):
                plt.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#27ae60", fontweight="bold")
            plotted_count += 1
        elif "asr_percent" in first_metric:
            # Safety: vẽ ASR (%)
            vals = [float_to_metric[s]["asr_percent"] for s in strengths]
            label = f"{base_name.upper()} Attack Success Rate (ASR %)"
            plt.plot(strengths, vals, marker=marker, linewidth=2.5, color=color, label=label)
            for x, y in zip(strengths, vals):
                plt.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=color, fontweight="bold")
            plotted_count += 1

        print(f"- Đã thêm đường cong: {base_name.upper()} ({len(strengths)} mức strength)")

    if plotted_count == 0:
        print("[LỖI] Không có dữ liệu nào hợp lệ để vẽ.")
        return

    sorted_strengths = sorted(list(all_strengths))
    is_degree = max(sorted_strengths) > 10 if sorted_strengths else False
    xlabel = "Steering Angle (θ°)" if is_degree else "Steering Strength (α)"
    title = "Steering Defense & Utility Preservation Curves"

    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.xlabel(xlabel, fontsize=11, fontweight="bold")
    plt.ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    plt.ylim(-5, 115)
    plt.xticks(sorted_strengths, [f"{s:.0f}°" if is_degree else str(s) for s in sorted_strengths], fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=10, loc="center right")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)
    plt.savefig(args.output_img, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 70)
    print(f"[HOÀN TẤT] Biểu đồ hiệu năng đã được xuất ra thành công:")
    print(f"Path: {os.path.abspath(args.output_img)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
