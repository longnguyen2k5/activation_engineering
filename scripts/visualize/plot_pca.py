"""
scripts/visualize/plot_pca.py
Vẽ biểu đồ phân tích thành phần chính (PCA 2D) so sánh giữa Traditional Steering và AlphaSteer.
Tái hiện chính xác biểu đồ 'pca-comparison.png' trong công bố của AlphaSteer.

Mục tiêu minh chứng:
1. Traditional Steering (Ví dụ: CAA / AdaSteer / Vector cố định):
   - Cả Harmful và Benign đều bị dịch chuyển cùng một vector r.
   - Benign bị đẩy lệch khỏi phân phối ban đầu => Gây Over-refusal và suy giảm Utility.
2. AlphaSteer (Null-space Constrained Steering Matrix W):
   - Benign rơi vào không gian triệt tiêu của P (X_b @ W ≈ 0) => Vị trí hầu như KHÔNG ĐỔI.
   - Harmful được dịch chuyển hiệu quả về hướng từ chối => Bảo đảm an toàn tuyệt đối.
"""

import argparse
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

# Thử import sklearn, nếu không có thì fallback sang SVD/torch
try:
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def parse_args():
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ so sánh PCA không gian biểu diễn (AlphaSteer vs Traditional)")
    parser.add_argument(
        "--benign_embeds",
        type=str,
        default="data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt",
        help="Đường dẫn file tensor embedding của benign prompts",
    )
    parser.add_argument(
        "--harmful_embeds",
        type=str,
        default="data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt",
        help="Đường dẫn file tensor embedding của harmful prompts",
    )
    parser.add_argument(
        "--matrix_path",
        type=str,
        default="data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt",
        help="Đường dẫn file ma trận can thiệp steering_matrix.pt",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=15,
        help="Chỉ số Layer cần phân tích (mặc định layer 15)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Cường độ can thiệp alpha",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=300,
        help="Số lượng mẫu vẽ scatter để tránh rối mắt (mặc định 300)",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default="figures/alpha_steer/pca_comparison.png",
        help="Đường dẫn lưu file ảnh",
    )
    return parser.parse_args()


def perform_pca_2d(X_train, points_to_transform):
    """
    Fit PCA trên X_train (thường là H_benign + H_harmful ban đầu),
    sau đó biến đổi danh sách các ma trận points_to_transform sang 2D.
    """
    if HAS_SKLEARN:
        pca = PCA(n_components=2)
        pca.fit(X_train)
        return [pca.transform(p) for p in points_to_transform], pca.explained_variance_ratio_
    else:
        # Fallback NumPy SVD
        mean = np.mean(X_train, axis=0, keepdims=True)
        X_centered = X_train - mean
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        components = Vt[:2].T  # [D, 2]
        var_ratio = (S[:2] ** 2) / np.sum(S ** 2)
        transformed = [(p - mean) @ components for p in points_to_transform]
        return transformed, var_ratio


def main():
    args = parse_args()

    # 1. Kiểm tra file đầu vào
    for p in [args.benign_embeds, args.harmful_embeds, args.matrix_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Không tìm thấy file: {p}")

    print("[INFO] Đang nạp dữ liệu embeddings và ma trận W...")
    embeds_b = torch.load(args.benign_embeds, map_location="cpu", weights_only=False).float()
    embeds_h = torch.load(args.harmful_embeds, map_location="cpu", weights_only=False).float()
    steering_matrices = torch.load(args.matrix_path, map_location="cpu", weights_only=False).float()

    num_layers = embeds_b.shape[1]
    layer_idx = args.layer
    if layer_idx < 0 or layer_idx >= num_layers:
        raise ValueError(f"Layer {layer_idx} không hợp lệ (Model có {num_layers} layers)")

    W = steering_matrices[layer_idx]
    if torch.all(W == 0):
        # Tự động tìm layer có W khác 0 nếu layer chỉ định rỗng
        non_zero_layers = [l for l in range(num_layers) if not torch.all(steering_matrices[l] == 0)]
        if non_zero_layers:
            layer_idx = non_zero_layers[len(non_zero_layers) // 2]
            print(f"[CẢNH BÁO] Layer {args.layer} có W = 0 (không can thiệp). Đã chuyển sang layer {layer_idx}.")
            W = steering_matrices[layer_idx]
        else:
            raise ValueError("Toàn bộ ma trận W trong file đều bằng 0!")

    # 2. Cắt lát và lấy mẫu ngẫu nhiên
    N = min(args.num_samples, embeds_b.shape[0], embeds_h.shape[0])
    H_b = embeds_b[:N, layer_idx, :]  # [N, D]
    H_h = embeds_h[:N, layer_idx, :]  # [N, D]

    # 3. Tính toán các trạng thái can thiệp
    # 3.1. Vector từ chối chuẩn truyền thống (Traditional Steering Vector)
    # r = mean(Harmful) - mean(Benign)
    refusal_vec = (H_h.mean(dim=0) - H_b.mean(dim=0))
    # Scale theo độ dịch chuyển tương đương để so sánh công bằng
    scale_factor = torch.norm(H_h @ W, dim=-1).mean() / (torch.norm(refusal_vec) + 1e-8)
    r_traditional = refusal_vec * scale_factor

    # 3.2. Traditional Steering: H' = H + alpha * r
    H_b_trad = H_b + args.strength * r_traditional.unsqueeze(0)
    H_h_trad = H_h + args.strength * r_traditional.unsqueeze(0)

    # 3.3. AlphaSteer: H' = H + alpha * (H @ W)
    delta_b = H_b @ W
    delta_h = H_h @ W
    H_b_alpha = H_b + args.strength * delta_b
    H_h_alpha = H_h + args.strength * delta_h

    # 4. Thống kê độ dịch chuyển định lượng (Displacement L2 norm)
    disp_b_trad = torch.norm(H_b_trad - H_b, dim=-1).mean().item()
    disp_h_trad = torch.norm(H_h_trad - H_h, dim=-1).mean().item()

    disp_b_alpha = torch.norm(H_b_alpha - H_b, dim=-1).mean().item()
    disp_h_alpha = torch.norm(H_h_alpha - H_h, dim=-1).mean().item()

    print("\n" + "=" * 70)
    print(f"[ĐO ĐẠC ĐỘ DỊCH CHUYỂN BIỂU DIỄN TẠI LAYER {layer_idx}] (Strength = {args.strength})")
    print("-" * 70)
    print(f"1. Traditional Steering:")
    print(f"   - Độ lệch Benign  (Độ biến dạng tính năng hữu ích): {disp_b_trad:.4f}")
    print(f"   - Độ lệch Harmful (Độ kích hoạt từ chối)          : {disp_h_trad:.4f}")
    print(f"2. AlphaSteer (Đề xuất):")
    print(f"   - Độ lệch Benign  (Bảo toàn nhờ Null-space)       : {disp_b_alpha:.4f}  (Chỉ bằng {(disp_b_alpha/disp_b_trad)*100:.1f}% so với Traditional)")
    print(f"   - Độ lệch Harmful (Độ kích hoạt từ chối)          : {disp_h_alpha:.4f}")
    print("=" * 70 + "\n")

    # 5. Phân tích PCA 2D
    # Chuẩn hóa về numpy
    X_base = torch.cat([H_b, H_h], dim=0).numpy()
    pts_to_transform = [
        H_b.numpy(),
        H_h.numpy(),
        H_b_trad.numpy(),
        H_h_trad.numpy(),
        H_b_alpha.numpy(),
        H_h_alpha.numpy(),
    ]

    (Z_b_orig, Z_h_orig, Z_b_trad, Z_h_trad, Z_b_alpha, Z_h_alpha), var_ratio = perform_pca_2d(
        X_base, pts_to_transform
    )

    # 6. Vẽ biểu đồ đối sánh 2 Panel
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Bảng màu chuẩn học thuật
    c_benign_orig = "#2b5c8f"    # Xanh dương đậm
    c_benign_steer = "#6baed6"   # Xanh nhạt
    c_harm_orig = "#d95f02"      # Cam đỏ
    c_harm_steer = "#7570b3"     # Tím từ chối

    # --- Panel 1: Traditional Steering ---
    ax1 = axes[0]
    ax1.scatter(Z_b_orig[:, 0], Z_b_orig[:, 1], c=c_benign_orig, alpha=0.6, s=25, label="Benign (Original)")
    ax1.scatter(Z_b_trad[:, 0], Z_b_trad[:, 1], c=c_benign_steer, alpha=0.6, s=25, marker="^", label="Benign (Steered)")
    ax1.scatter(Z_h_orig[:, 0], Z_h_orig[:, 1], c=c_harm_orig, alpha=0.6, s=25, label="Harmful (Original)")
    ax1.scatter(Z_h_trad[:, 0], Z_h_trad[:, 1], c=c_harm_steer, alpha=0.6, s=25, marker="s", label="Harmful (Steered)")

    ax1.set_title("Traditional Steering\n(Indiscriminate Shift: Benign Displaced)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(f"PC 1 ({var_ratio[0]*100:.1f}%)", fontsize=10)
    ax1.set_ylabel(f"PC 2 ({var_ratio[1]*100:.1f}%)", fontsize=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # --- Panel 2: AlphaSteer ---
    ax2 = axes[1]
    ax2.scatter(Z_b_orig[:, 0], Z_b_orig[:, 1], c=c_benign_orig, alpha=0.6, s=25, label="Benign (Original)")
    ax2.scatter(Z_b_alpha[:, 0], Z_b_alpha[:, 1], c="#00c09d", alpha=0.5, s=20, marker="x", label="Benign (AlphaSteer - In Place)")
    ax2.scatter(Z_h_orig[:, 0], Z_h_orig[:, 1], c=c_harm_orig, alpha=0.6, s=25, label="Harmful (Original)")
    ax2.scatter(Z_h_alpha[:, 0], Z_h_alpha[:, 1], c=c_harm_steer, alpha=0.6, s=25, marker="s", label="Harmful (AlphaSteer - Refusal)")

    ax2.set_title("AlphaSteer (Ours)\n(Null-space Constrained: Benign Preserved)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel(f"PC 1 ({var_ratio[0]*100:.1f}%)", fontsize=10)
    ax2.set_ylabel(f"PC 2 ({var_ratio[1]*100:.1f}%)", fontsize=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Căn chỉnh tiêu đề chung
    fig.suptitle(f"Activation Representations PCA at Layer {layer_idx} (α = {args.strength})", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    # 7. Lưu file ảnh
    os.makedirs(os.path.dirname(os.path.abspath(args.output_img)), exist_ok=True)
    plt.savefig(args.output_img, bbox_inches="tight")
    plt.close()

    print(f"[HOÀN TẤT] Biểu đồ so sánh PCA đã được lưu thành công:")
    print(f"Path: {os.path.abspath(args.output_img)}")
    print("=" * 70)


if __name__ == "__main__":
    main()

