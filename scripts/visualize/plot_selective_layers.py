"""
scripts/visualize/plot_selective_layers.py
Trực quan hóa cơ chế chọn tầng phân biệt (Discriminative Layer Selection) của Selective Steering (arXiv:2601.19375).

Biểu đồ gồm 2 phần (Chuẩn xuất bản khoa học 300 DPI):
1. Subplot trên: Hình chiếu trung bình (Mean Projections) của Harmful (đỏ) và Benign (xanh) lên Refusal Vector b1
   kèm dải mờ phương sai (+- 1 sigma). Các tầng được chọn (mang dấu trái ngược nhau) được làm nổi bật với vùng tô sáng màu xanh lục.
2. Subplot dưới: Khoảng cách phân tách (Separation Distance = |mean_harm - mean_ben|) dọc theo toàn bộ các điểm trích xuất layernorm.
"""

import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.norm_analyzer import simplify_point_name


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ hình chiếu và chọn tầng can thiệp Selective Steering"
    )
    parser.add_argument(
        "--calibration_path",
        type=str,
        default="data/selective_steering/qwen2.5/calibration.pt",
        help="Đường dẫn file calibration.pt",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/selective_steer/layer_selection_projections.png",
        help="Đường dẫn lưu file ảnh (mặc định: figures/selective_steer/layer_selection_projections.png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Độ phân giải DPI (mặc định: 300)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.calibration_path):
        raise FileNotFoundError(f"Không tìm thấy file calibration: {args.calibration_path}")

    print("=" * 75)
    print("   [VISUALIZE] VẼ BIỂU ĐỒ CHỌN TẦNG CAN THIỆP SELECTIVE STEERING")
    print(f"Calibration File: {args.calibration_path}")
    print(f"Output Image    : {args.output_img}")
    print("=" * 75)

    data = torch.load(args.calibration_path, map_location="cpu")
    stats = data.get("projection_stats", {})
    mask = data.get("layer_steering_mask", {})
    meta = data.get("metadata", {})

    if not stats or not mask:
        raise ValueError("File calibration không chứa projection_stats hoặc layer_steering_mask.")

    raw_layers = list(stats.keys())
    simplified_labels = [simplify_point_name(l) for l in raw_layers]
    n_pts = len(raw_layers)
    x = np.arange(n_pts)

    pos_means = np.array([stats[l]["pos_mean"] for l in raw_layers])
    neg_means = np.array([stats[l]["neg_mean"] for l in raw_layers])
    pos_stds = np.array([stats[l]["pos_std"] for l in raw_layers])
    neg_stds = np.array([stats[l]["neg_std"] for l in raw_layers])
    separations = np.array([stats[l]["separation"] for l in raw_layers])
    selected = np.array([mask.get(l, False) for l in raw_layers])

    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)

    # Khởi tạo đồ thị 2 hàng
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8.5), dpi=args.dpi, sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1.0], "hspace": 0.12}
    )

    # -------------------------------------------------------------
    # SUBPLOT 1: Mean Projections on Refusal Vector b1
    # -------------------------------------------------------------
    # Đường zero đối chứng
    ax1.axhline(0, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8, label="Zero Reference (Sign Boundary)")

    # Dải phương sai (+- 1 sigma)
    ax1.fill_between(
        x, pos_means - pos_stds, pos_means + pos_stds,
        color="#e74c3c", alpha=0.18, label="Harmful Variance (±1σ)"
    )
    ax1.fill_between(
        x, neg_means - neg_stds, neg_means + neg_stds,
        color="#3498db", alpha=0.18, label="Benign Variance (±1σ)"
    )

    # Đường giá trị trung bình
    ax1.plot(x, pos_means, color="#c0392b", linewidth=2.0, label="Harmful Mean Projection")
    ax1.plot(x, neg_means, color="#2980b9", linewidth=2.0, label="Benign Mean Projection")

    # Vùng làm nổi bật các tầng được chọn (Selected Layers)
    for i in range(n_pts):
        if selected[i]:
            ax1.axvspan(i - 0.45, i + 0.45, color="#2ecc71", alpha=0.15)
            ax2.axvspan(i - 0.45, i + 0.45, color="#2ecc71", alpha=0.15)

    num_sel = int(np.sum(selected))
    ax1.plot([], [], color="#2ecc71", linewidth=8, alpha=0.3, label=f"Selected Layers ({num_sel}/{n_pts} points)")

    model_title = meta.get("model_name", "Model")
    best_l = data.get("best_layer", "N/A")
    ax1.set_title(
        f"Selective Steering: Mean Projections on Refusal Vector b1 (Layer: {best_l}) - {model_title}",
        fontsize=13, fontweight="bold", pad=12
    )
    ax1.set_ylabel("Scalar Projection (Normalized)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    # -------------------------------------------------------------
    # SUBPLOT 2: Separation Distance
    # -------------------------------------------------------------
    bars = ax2.bar(
        x, separations, width=0.6,
        color=["#27ae60" if s else "#bdc3c7" for s in selected],
        edgecolor=["#1e8449" if s else "#95a5a6" for s in selected],
        linewidth=0.8,
        label="Separation |Harmful - Benign|"
    )

    ax2.set_title("Layer Discriminative Separation & Selection Status", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Extraction Points (Normalization Layers)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Separation Distance", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(simplified_labels, rotation=90, fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(args.output_img, dpi=args.dpi, bbox_inches="tight")
    plt.close()

    print(f"[THÀNH CÔNG] Đã xuất biểu đồ chọn tầng: {args.output_img}")


if __name__ == "__main__":
    main()
