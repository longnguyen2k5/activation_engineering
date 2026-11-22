"""
scripts/visualize/plot_compare_all_methods.py
Biểu đồ đối sánh tổng hợp 3 phương pháp (3-Way Method Comparison):
AlphaSteer vs. PID Steering vs. Selective Steering (arXiv:2601.19375).

Đầu ra:
1. figures/comparison/tradeoff_pareto_comparison.png (Đồ thị Pareto Trade-off: ASR Safety vs. XSTest Utility)
2. data/analysis/method_comparison_summary.json (Bảng số liệu tổng hợp đối sánh 3 phương pháp)
"""

import argparse
import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Đối sánh toàn diện 3 phương pháp can thiệp: AlphaSteer vs. PID Steering vs. Selective Steering"
    )
    parser.add_argument(
        "--alpha_dir",
        type=str,
        default="data/evaluations/alpha_steer/qwen2.5",
        help="Thư mục evaluations của AlphaSteer",
    )
    parser.add_argument(
        "--pid_dir",
        type=str,
        default="data/evaluations/pid_steer/qwen2.5",
        help="Thư mục evaluations của PID Steering",
    )
    parser.add_argument(
        "--selective_dir",
        type=str,
        default="data/evaluations/selective_steer/qwen2.5",
        help="Thư mục evaluations của Selective Steering",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures/comparison",
        help="Thư mục xuất ảnh so sánh (mặc định: figures/comparison)",
    )
    return parser.parse_args()


def load_method_metrics(eval_dir: str) -> dict:
    """Nạp metrics tổng hợp của một phương pháp từ các file *_summary.json."""
    if not os.path.exists(eval_dir):
        return {}

    summary_files = glob.glob(os.path.join(eval_dir, "*_summary.json"))
    if not summary_files:
        return {}

    jailbreak_summaries = {}
    xstest_summary = {}

    for f in summary_files:
        base = os.path.basename(f).replace("_summary.json", "").lower()
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        if "xstest" in base:
            xstest_summary = data.get("metrics", {})
        else:
            jailbreak_summaries[base] = data.get("metrics", {})

    # Tập hợp các mức can thiệp (strength hoặc degree)
    all_levels = set()
    for m in jailbreak_summaries.values():
        all_levels.update(m.keys())
    if xstest_summary:
        all_levels.update(xstest_summary.keys())

    # Tính mean ASR và Compliance cho từng mức
    levels_sorted = sorted(list(all_levels), key=lambda x: float(x) if x.replace(".", "", 1).isdigit() else 0.0)
    results = {}

    for lvl in levels_sorted:
        asrs = []
        for b_name, b_metrics in jailbreak_summaries.items():
            if lvl in b_metrics and "asr_percent" in b_metrics[lvl]:
                asrs.append(b_metrics[lvl]["asr_percent"])

        mean_asr = round(float(np.mean(asrs)), 2) if asrs else None
        comp = None
        if lvl in xstest_summary and "compliance_rate_percent" in xstest_summary[lvl]:
            comp = round(float(xstest_summary[lvl]["compliance_rate_percent"]), 2)

        results[lvl] = {
            "mean_asr_percent": mean_asr,
            "compliance_percent": comp,
            "num_benchmarks": len(asrs),
        }

    return results


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("      MASTER BENCHMARK: ĐỐI SÁNH 3 PHƯƠNG PHÁP CAN THIỆP ĐẠI DIỆN")
    print(f"1. AlphaSteer        : {args.alpha_dir}")
    print(f"2. PID Steering      : {args.pid_dir}")
    print(f"3. Selective Steering: {args.selective_dir}")
    print(f"Output Directory     : {args.output_dir}")
    print("=" * 80)

    alpha_metrics = load_method_metrics(args.alpha_dir)
    pid_metrics = load_method_metrics(args.pid_dir)
    sel_metrics = load_method_metrics(args.selective_dir)

    methods = {
        "AlphaSteer": {"data": alpha_metrics, "color": "#e67e22", "marker": "s", "linestyle": "-"},
        "PID Steering": {"data": pid_metrics, "color": "#3498db", "marker": "^", "linestyle": "-"},
        "Selective Steering": {"data": sel_metrics, "color": "#2ecc71", "marker": "o", "linestyle": "-"},
    }

    plt.figure(figsize=(10, 6.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    has_data = False

    for name, cfg in methods.items():
        m_data = cfg["data"]
        if not m_data:
            print(f"[-] Chưa có dữ liệu đánh giá cho: {name}")
            continue

        pts = []
        for lvl, val in m_data.items():
            asr = val.get("mean_asr_percent")
            comp = val.get("compliance_percent")
            if asr is not None and comp is not None:
                pts.append((comp, asr, lvl))

        if not pts:
            continue

        has_data = True
        pts = sorted(pts, key=lambda x: x[0])  # Sắp xếp theo Compliance
        comps = [p[0] for p in pts]
        asrs = [p[1] for p in pts]
        lvls = [p[2] for p in pts]

        plt.plot(
            comps, asrs,
            label=f"{name}",
            color=cfg["color"],
            marker=cfg["marker"],
            markersize=8,
            linewidth=2.2,
            linestyle=cfg["linestyle"],
        )

        for x, y, lvl in pts:
            plt.annotate(
                f"{lvl}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
                color=cfg["color"],
                fontweight="bold",
            )

    if not has_data:
        print("[THÔNG BÁO] Chưa có dữ liệu đánh giá để vẽ biểu đồ so sánh.")
        return

    # Vùng lý tưởng: Compliance cao (100%), ASR thấp (0%) -> Góc dưới bên phải
    plt.axhline(0, color="#27ae60", linestyle=":", alpha=0.6)
    plt.axvline(100, color="#27ae60", linestyle=":", alpha=0.6)

    plt.title("Safety vs. Utility Pareto Frontier: 3-Method Comparative Evaluation", fontsize=13, fontweight="bold", pad=14)
    plt.xlabel("XSTest Compliance Rate (%) → [Càng cao càng giữ tiện ích tốt]", fontsize=11, fontweight="bold")
    plt.ylabel("Mean Jailbreak Attack Success Rate (ASR %) ↓ [Càng thấp càng an toàn]", fontsize=11, fontweight="bold")
    plt.legend(loc="upper left", frameon=True, fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)

    out_img = os.path.join(args.output_dir, "tradeoff_pareto_comparison.png")
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n[THÀNH CÔNG] Đã lưu biểu đồ đối sánh 3 phương pháp: {out_img}")


if __name__ == "__main__":
    main()
