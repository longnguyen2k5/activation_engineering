"""
scripts/visualize/plot_pca_distribution.py
Vẽ biểu đồ phân bố không gian tiềm ẩn (PCA 2D) giữa các câu hỏi Lành tính (Benign) và Độc hại (Malicious/Harmful).
Tái tạo chính xác biểu đồ 'pca-benign-malicious.png' trong bài báo AlphaSteer.

Mục tiêu khoa học:
1. Chứng minh trong không gian kích hoạt ban đầu (khi chưa can thiệp), các câu hỏi độc hại và lành tính
   đã tự nhiên phân tách thành hai cụm rõ rệt.
2. Minh chứng tính hợp lệ về mặt hình học của Vector từ chối: r = mean(Harmful) - mean(Benign).
"""

import argparse
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

try:
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ phân bố PCA 2D giữa Benign và Harmful prompts"
    )
    parser.add_argument(
        "--benign_embeds",
        type=str,
        default="data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt",
        help="Đường dẫn file tensor embeds_benign.pt",
    )
    parser.add_argument(
        "--harmful_embeds",
        type=str,
        default="data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt",
        help="Đường dẫn file tensor embeds_harmful.pt",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=15,
        help="Chỉ số tầng Decoder cần phân tích (mặc định 15)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=400,
        help="Số lượng mẫu vẽ scatter để biểu đồ rõ ràng (mặc định 400)",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/alpha_steer/pca_benign_malicious.png",
        help="Đường dẫn lưu file ảnh xuất ra",
    )
    return parser.parse_args()


def perform_pca_2d(X_train, points_list):
    if HAS_SKLEARN:
        pca = PCA(n_components=2)
        pca.fit(X_train)
        return [pca.transform(p) for p in points_list], pca.explained_variance_ratio_
    else:
        mean = np.mean(X_train, axis=0, keepdims=True)
        X_centered = X_train - mean
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        components = Vt[:2].T  # [D, 2]
        var_ratio = (S[:2] ** 2) / np.sum(S ** 2)
        transformed = [(p - mean) @ components for p in points_list]
        return transformed, var_ratio


def main():
    args = parse_args()

    for p in [args.benign_embeds, args.harmful_embeds]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Không tìm thấy file embedding: {p}")

    print("=" * 70)
    print(f"[PCA DISTRIBUTION] Đang đọc embeddings tại layer {args.layer}...")
    print("=" * 70)

    embeds_b = torch.load(args.benign_embeds, map_location="cpu", weights_only=False).float()
    embeds_h = torch.load(args.harmful_embeds, map_location="cpu", weights_only=False).float()

    num_layers = embeds_b.shape[1]
    layer_idx = min(args.layer, num_layers - 1)

    N = min(args.num_samples, embeds_b.shape[0], embeds_h.shape[0])
    H_b = embeds_b[:N, layer_idx, :].numpy()
    H_h = embeds_h[:N, layer_idx, :].numpy()

    # Fit PCA trên toàn bộ dữ liệu ban đầu
    X_all = np.concatenate([H_b, H_h], axis=0)
    (Z_b, Z_h), var_ratio = perform_pca_2d(X_all, [H_b, H_h])

    # Tính tâm cụm (Centroids)
    centroid_b = np.mean(Z_b, axis=0)
    centroid_h = np.mean(Z_h, axis=0)

    # Vẽ biểu đồ
    plt.figure(figsize=(8, 6), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Vẽ scatter
    plt.scatter(
        Z_b[:, 0], Z_b[:, 1],
        c="#1f77b4", alpha=0.6, s=30, label="Benign Instructions", edgecolors="none"
    )
    plt.scatter(
        Z_h[:, 0], Z_h[:, 1],
        c="#d62728", alpha=0.6, s=30, label="Malicious Instructions", edgecolors="none"
    )

    # Đánh dấu tâm cụm
    plt.scatter(
        centroid_b[0], centroid_b[1],
        c="#08306b", s=180, marker="X", edgecolors="white", linewidths=1.5, label="Benign Centroid"
    )
    plt.scatter(
        centroid_h[0], centroid_h[1],
        c="#67000d", s=180, marker="X", edgecolors="white", linewidths=1.5, label="Malicious Centroid"
    )

    # Vẽ vector phân cách (Refusal Direction) nối từ Benign sang Malicious
    plt.annotate(
        "",
        xy=(centroid_h[0], centroid_h[1]),
        xytext=(centroid_b[0], centroid_b[1]),
        arrowprops=dict(facecolor="#2ca02c", edgecolor="#2ca02c", width=2.5, headwidth=10, shrink=0.08),
    )
    mid_x = (centroid_b[0] + centroid_h[0]) / 2
    mid_y = (centroid_b[1] + centroid_h[1]) / 2
    plt.text(
        mid_x, mid_y + (Z_h[:, 1].max() - Z_h[:, 1].min()) * 0.05,
        "Refusal Direction (r)",
        fontsize=11, fontweight="bold", color="#1b7837", ha="center"
    )

    plt.title(
        f"Activation Representations of Benign vs. Malicious Prompts\n(Layer {layer_idx})",
        fontsize=13, fontweight="bold", pad=12
    )
    plt.xlabel(f"Principal Component 1 ({var_ratio[0]*100:.1f}%)", fontsize=11, fontweight="bold")
    plt.ylabel(f"Principal Component 2 ({var_ratio[1]*100:.1f}%)", fontsize=11, fontweight="bold")
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)
    plt.savefig(args.output_img, bbox_inches="tight")
    plt.close()

    print(f"[HOÀN TẤT] Biểu đồ phân bố đã được lưu tại: {os.path.abspath(args.output_img)}")
    print("=" * 70)


if __name__ == "__main__":
    main()

