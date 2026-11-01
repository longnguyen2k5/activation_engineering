"""
scripts/refusal_vector/run_calc_refusal_vector.py
CLI chung tính toán Refusal Vector r từ danh sách các file embedding độc hại và lành tính.
Hỗ trợ nhận mảng danh sách file (nargs="+") cho cả hai phía benign và harmful.
"""

import argparse
import os
import sys
import torch

# Thêm root workspace vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.common.tensor_utils import load_and_concat_embeddings
from src.methods.refusal_direction.vector_calculator import compute_refusal_vectors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tính toán vector từ chối (Refusal Vector r) dùng chung cho nhiều phương pháp can thiệp"
    )
    parser.add_argument(
        "--benign_embeds",
        nargs="+",
        required=True,
        help="Danh sách 1 hoặc nhiều file embedding lành tính (cách nhau bởi khoảng trắng)",
    )
    parser.add_argument(
        "--harmful_embeds",
        nargs="+",
        required=True,
        help="Danh sách 1 hoặc nhiều file embedding độc hại (cách nhau bởi khoảng trắng)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Đường dẫn lưu file refusal_vector.pt (ví dụ: data/refusal_vectors/.../refusal_vector.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Thiết bị tính toán (cuda hoặc cpu)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 75)
    print("           BỘ TÍNH TOÁN VECTOR TỪ CHỐI (REFUSAL VECTOR CALCULATOR)")
    print(f"Thiết bị: {args.device}")
    print(f"Số file Benign : {len(args.benign_embeds)}")
    print(f"Số file Harmful: {len(args.harmful_embeds)}")
    print(f"Tệp lưu đầu ra : {args.output_file}")
    print("=" * 75)

    # 1. Nạp và ghép nối mảng file Benign
    print("\n[BƯỚC 1/3] Đang nạp và ghép nối các file Benign:")
    H_benign = load_and_concat_embeddings(args.benign_embeds, device="cpu")

    # 2. Nạp và ghép nối mảng file Harmful
    print("\n[BƯỚC 2/3] Đang nạp và ghép nối các file Harmful:")
    H_harmful = load_and_concat_embeddings(args.harmful_embeds, device="cpu")

    # 3. Tính toán Refusal Vector r
    print("\n[BƯỚC 3/3] Đang tính toán Difference-in-Means và chuẩn hóa L2...")
    refusal_vectors = compute_refusal_vectors(
        H_harmful=H_harmful,
        H_benign=H_benign,
        normalize=True,
        device=args.device,
    )

    # 4. Lưu kết quả ra đĩa
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    torch.save(refusal_vectors, args.output_file)

    print("\n" + "=" * 75)
    print(f"[HOÀN TẤT] Đã tính toán và lưu Refusal Vector thành công!")
    print(f"Đường dẫn file: {os.path.abspath(args.output_file)}")
    print(f"Kích thước tensor: {list(refusal_vectors.shape)} [num_layers, hidden_dim]")
    print(f"Chuẩn L2 layer 0: {torch.norm(refusal_vectors[0]).item():.4f}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()

