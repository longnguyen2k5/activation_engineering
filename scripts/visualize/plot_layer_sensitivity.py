"""
scripts/visualize/plot_layer_sensitivity.py
Vẽ biểu đồ phân tích độ nhạy của ma trận W theo từng tầng Decoder (Layer Sensitivity Analysis).

Mục tiêu khoa học:
1. Thể hiện chuẩn Frobenius norm ||W_l||_F của ma trận lái AlphaSteer qua các tầng (Layer 0 -> Layer L-1).
2. Minh chứng cơ sở lý thuyết: Các tầng giữa (Middle Layers: 10-18) là trung tâm can thiệp chính
   (chuẩn ma trận đạt đỉnh), trong khi các tầng đầu (0-4: cú pháp) và tầng cuối (un-embedding)
   được giữ nguyên ||W|| = 0 để bảo tồn hoàn toàn năng lực ngôn ngữ tự nhiên.
"""

import argparse
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ phân tích độ lớn ma trận W và vector r theo từng layer"
    )
    parser.add_argument(
        "--matrix_path",
        type=str,
        default="data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt",
        help="Đường dẫn file steering_matrix.pt",
    )
    parser.add_argument(
        "--refusal_vector_path",
        type=str,
        default=None,
        help="Tùy chọn: Đường dẫn file refusal_vector.pt",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/alpha_steer/layer_sensitivity.png",
        help="Đường dẫn lưu file ảnh xuất ra",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.matrix_path):
        raise FileNotFoundError(f"Không tìm thấy file ma trận: {args.matrix_path}")

    steering_matrices = torch.load(args.matrix_path, map_location="cpu", weights_only=False).float()
    num_layers = steering_matrices.shape[0]

    # Tính chuẩn Frobenius norm ||W_l||_F cho từng layer
    w_norms = [torch.norm(steering_matrices[l], p="fro").item() for l in range(num_layers)]

    layers = list(range(num_layers))

    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Vẽ cột Frobenius Norm của ma trận W
    color_bar = "#3498db"
    bars = ax1.bar(layers, w_norms, color=color_bar, alpha=0.8, edgecolor="#2980b9", width=0.6, label="Steering Matrix Norm $||W_l||_F$")

    ax1.set_xlabel("Decoder Layer Index", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Frobenius Norm $||W_l||_F$", fontsize=11, fontweight="bold", color="#2980b9")
    ax1.tick_params(axis="y", labelcolor="#2980b9")
    ax1.set_xticks(layers)
    ax1.set_xticklabels([str(l) for l in layers], fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Tô sáng các layer trọng tâm can thiệp
    active_layers = [l for l in layers if w_norms[l] > 0]
    if active_layers:
        min_active = min(active_layers)
        max_active = max(active_layers)
        ax1.axvspan(min_active - 0.5, max_active + 0.5, color="#f39c12", alpha=0.12, label="Active Steering Window")

    # Nếu có refusal vector, vẽ thêm đường độ lớn vector r
    if args.refusal_vector_path and os.path.exists(args.refusal_vector_path):
        r_vecs = torch.load(args.refusal_vector_path, map_location="cpu", weights_only=False).float()
        r_norms = [torch.norm(r_vecs[l]).item() for l in range(num_layers)]
        ax2 = ax1.twinx()
        ax2.plot(layers, r_norms, color="#e74c3c", marker="o", linewidth=2, label="Refusal Vector Norm $||r_l||_2$")
        ax2.set_ylabel("Vector Norm $||r_l||_2$", fontsize=11, fontweight="bold", color="#e74c3c")
        ax2.tick_params(axis="y", labelcolor="#e74c3c")
        ax2.grid(False)

    plt.title("AlphaSteer Intervention Magnitude across Transformer Layers", fontsize=13, fontweight="bold", pad=12)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    plt.legend(lines_1, labels_1, loc="upper left", frameon=True, fontsize=10)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)
    plt.savefig(args.output_img, bbox_inches="tight")
    plt.close()

    print("=" * 70)
    print(f"[HOÀN TẤT] Biểu đồ độ nhạy theo tầng đã được lưu tại:")
    print(f"Path: {os.path.abspath(args.output_img)}")
    print(f"Các tầng can thiệp tích cực: {active_layers}")
    print("=" * 70)


if __name__ == "__main__":
    main()

