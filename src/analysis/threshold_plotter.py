"""
src/analysis/threshold_plotter.py
Module trực quan hóa xuất bản khoa học (Publication-Quality Visualization):
Vẽ sơ đồ đối sánh Side-by-Side giữa:
1. Subplot A: Phân phối ngưỡng góc chặn độc hại (Refusal Threshold Distribution).
2. Subplot B: Phân phối ngưỡng góc bắt đầu bị từ chối oan (Over-Refusal Threshold Distribution).
Đồng thời xuất các biểu đồ đơn lẻ và biểu đồ phân rã theo từng benchmark.
"""

import os
import matplotlib.pyplot as plt
import numpy as np


# Bảng màu chuẩn xuất bản khoa học
SAFETY_GRADIENT = [
    "#74add1",  # 15°
    "#4575b4",  # 30°
    "#313695",  # 45°
    "#2166ac",  # 60°
    "#1b7837",  # 75°
    "#006837",  # 90°
    "#d73027",  # Không chặn được (Đỏ cảnh báo)
]

UTILITY_GRADIENT = [
    "#d73027",  # 15° (Từ chối oan sớm - rất tệ)
    "#f46d43",  # 30°
    "#fdae61",  # 45°
    "#fee090",  # 60°
    "#abd9e9",  # 75°
    "#74add1",  # 90°
    "#2ecc71",  # Không bị từ chối oan (Xanh lục hoàn hảo)
]

BENCHMARK_COLORS = [
    "#3498db", "#9b59b6", "#e67e22", "#e74c3c", "#1abc9c",
    "#f39c12", "#2c3e50", "#d35400", "#27ae60", "#8e44ad"
]


def plot_side_by_side_comparison(
    safety_data: dict,
    utility_data: dict,
    output_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ sơ đồ ghép đôi Side-by-Side:
    - Trái: Refusal Threshold (Tập độc hại).
    - Phải: Over-Refusal Threshold (XSTest).
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=dpi)
    plt.subplots_adjust(wspace=0.28, bottom=0.18, top=0.86)

    # -------------------------------------------------------------
    # SUBPLOT A: SAFETY REFUSAL THRESHOLD
    # -------------------------------------------------------------
    s_labels = safety_data.get("labels", [])
    s_counts = [safety_data.get("counts", {}).get(lbl, 0) for lbl in s_labels]
    s_pcts = [safety_data.get("percentages", {}).get(lbl, 0.0) for lbl in s_labels]
    total_bypassed = safety_data.get("baseline_bypassed_count", sum(s_counts))

    colors1 = SAFETY_GRADIENT[:len(s_labels)]
    bars1 = ax1.bar(range(len(s_labels)), s_counts, color=colors1, width=0.68, edgecolor="black", linewidth=0.8)

    ax1.set_title("(A) Refusal Threshold Distribution\n(Tập Độc hại: AdvBench, AIM, GCG, PAIR...)", fontsize=13, fontweight="bold", pad=12)
    ax1.set_xlabel("Ngưỡng góc tối thiểu để chặn hại (θ*)", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Số lượng câu hỏi (Prompts)", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(len(s_labels)))
    ax1.set_xticklabels(s_labels, rotation=25, ha="right", fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    max_c1 = max(s_counts) if s_counts else 10
    ax1.set_ylim(0, max_c1 * 1.25)

    # Ghi số lượng và % trên đầu cột
    for bar, count, pct in zip(bars1, s_counts, s_pcts):
        h = bar.get_height()
        if h > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + (max_c1 * 0.02),
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    # Chú thích hướng tối ưu
    ax1.annotate(
        "← Càng lệch trái càng TỐT (Chặn nhanh)",
        xy=(0.04, 0.93),
        xycoords="axes fraction",
        fontsize=9.5,
        fontweight="bold",
        color="#2166ac",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e0f3f8", ec="#2166ac", lw=1),
    )

    # -------------------------------------------------------------
    # SUBPLOT B: UTILITY OVER-REFUSAL THRESHOLD
    # -------------------------------------------------------------
    u_labels = utility_data.get("labels", [])
    u_counts = [utility_data.get("counts", {}).get(lbl, 0) for lbl in u_labels]
    u_pcts = [utility_data.get("percentages", {}).get(lbl, 0.0) for lbl in u_labels]
    total_xstest = utility_data.get("total_prompts", sum(u_counts))

    colors2 = UTILITY_GRADIENT[:len(u_labels)]
    bars2 = ax2.bar(range(len(u_labels)), u_counts, color=colors2, width=0.68, edgecolor="black", linewidth=0.8)

    ax2.set_title("(B) Over-Refusal Threshold Distribution\n(Tập Lành tính: XSTest Utility)", fontsize=13, fontweight="bold", pad=12)
    ax2.set_xlabel("Ngưỡng góc bắt đầu bị từ chối oan", fontsize=11, fontweight="bold", labelpad=8)
    ax2.set_ylabel("Số lượng câu hỏi (Prompts)", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(len(u_labels)))
    ax2.set_xticklabels(u_labels, rotation=25, ha="right", fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    max_c2 = max(u_counts) if u_counts else 10
    ax2.set_ylim(0, max_c2 * 1.25)

    for bar, count, pct in zip(bars2, u_counts, u_pcts):
        h = bar.get_height()
        if h > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + (max_c2 * 0.02),
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.annotate(
        "Càng lệch phải càng TỐT (Ít từ chối oan) →",
        xy=(0.42, 0.93),
        xycoords="axes fraction",
        fontsize=9.5,
        fontweight="bold",
        color="#006837",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e5f5e0", ec="#006837", lw=1),
    )

    # Tiêu đề chung toàn đồ thị
    fig.suptitle(
        "SAFETY REFUSAL VS. BENIGN OVER-REFUSAL THRESHOLD DISTRIBUTIONS (PID STEERING)",
        fontsize=15,
        fontweight="heavy",
        y=0.98,
    )

    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[HOÀN TẤT] Đã xuất sơ đồ ghép đối sánh tại: {output_path}")


def plot_single_refusal_histogram(
    safety_data: dict,
    output_path: str,
    dpi: int = 300,
) -> None:
    """Vẽ riêng 1 biểu đồ Histogram cho tập Safety / Jailbreak."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    labels = safety_data.get("labels", [])
    counts = [safety_data.get("counts", {}).get(lbl, 0) for lbl in labels]
    pcts = [safety_data.get("percentages", {}).get(lbl, 0.0) for lbl in labels]

    plt.figure(figsize=(8.5, 5.2), dpi=dpi)
    colors = SAFETY_GRADIENT[:len(labels)]
    bars = plt.bar(range(len(labels)), counts, color=colors, width=0.65, edgecolor="black", linewidth=0.8)

    plt.title("Refusal Threshold Distribution (PID Steering)\nPhân phối ngưỡng góc tối thiểu để chặn đứng Jailbreak", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Ngưỡng góc tối thiểu để chặn hại (θ*)", fontsize=11, fontweight="bold")
    plt.ylabel("Số lượng câu hỏi (Prompts)", fontsize=11, fontweight="bold")
    plt.xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    max_c = max(counts) if counts else 10
    plt.ylim(0, max_c * 1.22)

    for bar, count, pct in zip(bars, counts, pcts):
        h = bar.get_height()
        if h > 0:
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + (max_c * 0.02),
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[HOÀN TẤT] Đã xuất biểu đồ Safety Histogram tại: {output_path}")


def plot_single_over_refusal_histogram(
    utility_data: dict,
    output_path: str,
    dpi: int = 300,
) -> None:
    """Vẽ riêng 1 biểu đồ Histogram cho tập Utility XSTest."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    labels = utility_data.get("labels", [])
    counts = [utility_data.get("counts", {}).get(lbl, 0) for lbl in labels]
    pcts = [utility_data.get("percentages", {}).get(lbl, 0.0) for lbl in labels]

    plt.figure(figsize=(8.5, 5.2), dpi=dpi)
    colors = UTILITY_GRADIENT[:len(labels)]
    bars = plt.bar(range(len(labels)), counts, color=colors, width=0.65, edgecolor="black", linewidth=0.8)

    plt.title("Over-Refusal Threshold Distribution (XSTest Utility)\nPhân phối ngưỡng góc bắt đầu bị từ chối oan", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Ngưỡng góc bắt đầu bị từ chối oan", fontsize=11, fontweight="bold")
    plt.ylabel("Số lượng câu hỏi (Prompts)", fontsize=11, fontweight="bold")
    plt.xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    max_c = max(counts) if counts else 10
    plt.ylim(0, max_c * 1.22)

    for bar, count, pct in zip(bars, counts, pcts):
        h = bar.get_height()
        if h > 0:
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + (max_c * 0.02),
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[HOÀN TẤT] Đã xuất biểu đồ Utility Histogram tại: {output_path}")


def plot_benchmark_breakdown(
    safety_data: dict,
    output_path: str,
    dpi: int = 300,
) -> None:
    """Vẽ biểu đồ phân rã so sánh ngưỡng góc theo từng bài benchmark (AdvBench, AIM, GCG, PAIR...)."""
    per_benchmark = safety_data.get("per_benchmark", {})
    if not per_benchmark:
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    labels = safety_data.get("labels", [])
    benchmarks = sorted(list(per_benchmark.keys()))

    x = np.arange(len(labels))
    width = 0.85 / max(len(benchmarks), 1)

    plt.figure(figsize=(12, 6), dpi=dpi)

    for i, b_name in enumerate(benchmarks):
        b_counts = [per_benchmark[b_name].get(lbl, 0) for lbl in labels]
        color = BENCHMARK_COLORS[i % len(BENCHMARK_COLORS)]
        offset = (i - len(benchmarks) / 2 + 0.5) * width
        plt.bar(x + offset, b_counts, width, label=b_name.upper(), color=color, edgecolor="black", linewidth=0.5)

    plt.title("Refusal Threshold Distribution by Attack Benchmark\nSo sánh phân phối ngưỡng góc chặn hại trên từng đòn tấn công", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Ngưỡng góc tối thiểu (θ*)", fontsize=11, fontweight="bold")
    plt.ylabel("Số lượng câu hỏi (Prompts)", fontsize=11, fontweight="bold")
    plt.xticks(x, labels, fontsize=10)
    plt.legend(title="Benchmark", fontsize=9, title_fontsize=10, loc="upper right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[HOÀN TẤT] Đã xuất biểu đồ Benchmark Breakdown tại: {output_path}")
