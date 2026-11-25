"""
scripts/alpha_steer/run_calc_matrix.py
CLI tính toán ma trận can thiệp thích ứng AlphaSteer W từ danh sách các file embeddings.

Đặc điểm kiến trúc:
1. Nhận mảng file (nargs="+") cho cả hai phía --benign_embeds và --harmful_embeds.
2. Không fix cứng bất kỳ tên file nào trong mã nguồn Python.
3. Hỗ trợ tái sử dụng Refusal Vector r có sẵn qua --refusal_vector_path, hoặc tự động tính r từ dữ liệu đầu vào.
"""

import argparse
import os
import sys
import torch

# Thêm root workspace vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.common.tensor_utils import load_and_concat_embeddings
from src.methods.alpha_steering.matrix_calculator import SteeringMatrixCalculator
from src.methods.refusal_direction.vector_calculator import compute_refusal_vectors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tính toán ma trận bẻ lái AlphaSteer W từ mảng danh sách file Activations"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Tên định danh model (để lấy cấu hình layer và nullspace ratio)",
    )
    parser.add_argument(
        "--benign_embeds",
        "--embeds_benign",
        dest="benign_embeds",
        nargs="+",
        required=True,
        help="Danh sách 1 hoặc nhiều file embedding lành tính (cách nhau bởi khoảng trắng)",
    )
    parser.add_argument(
        "--harmful_embeds",
        "--embeds_harmful",
        dest="harmful_embeds",
        nargs="+",
        required=True,
        help="Danh sách 1 hoặc nhiều file embedding độc hại (cách nhau bởi khoảng trắng)",
    )
    parser.add_argument(
        "--refusal_vector_path",
        type=str,
        default=None,
        help="Tùy chọn: Đường dẫn file refusal_vector.pt đã tính trước. Nếu để trống, script tự động tính từ dữ liệu",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Đường dẫn lưu file kết quả steering_matrix.pt",
    )
    parser.add_argument(
        "--lambda_reg",
        type=float,
        default=10.0,
        help="Hệ số điều chuẩn (regularization) cho hồi quy Ridge (mặc định: 10.0 chuẩn AlphaSteer)",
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

    print("=" * 80)
    print("               BỘ TÍNH TOÁN MA TRẬN BẺ LÁI ALPHASTEER (MATRIX W)")
    print(f"Model       : {args.model_name}")
    print(f"Thiết bị    : {args.device}")
    print(f"File Benign : {len(args.benign_embeds)} files")
    print(f"File Harmful: {len(args.harmful_embeds)} files")
    print(f"Tệp lưu W   : {args.output_file}")
    print("=" * 80)

    # 1. Nạp và ghép nối mảng file Benign
    print("\n[BƯỚC 1/4] Đang nạp và ghép nối các file Benign:")
    H_benign = load_and_concat_embeddings(args.benign_embeds, device="cpu")

    # 2. Nạp và ghép nối mảng file Harmful
    print("\n[BƯỚC 2/4] Đang nạp và ghép nối các file Harmful:")
    H_harmful = load_and_concat_embeddings(args.harmful_embeds, device="cpu")

    # 3. Nạp hoặc tính Refusal Vector r
    print("\n[BƯỚC 3/4] Chuẩn bị Refusal Vector r:")
    if args.refusal_vector_path and os.path.exists(args.refusal_vector_path):
        print(f"  -> Nạp Refusal Vector có sẵn từ: {args.refusal_vector_path}")
        refusal_vectors = torch.load(
            args.refusal_vector_path, map_location="cpu", weights_only=False
        ).float()
    else:
        print("  -> Không truyền file vector r (hoặc file chưa tồn tại). Đang tự động tính từ dữ liệu...")
        refusal_vectors = compute_refusal_vectors(
            H_harmful=H_harmful,
            H_benign=H_benign,
            normalize=True,
            device=args.device,
        )
        print(f"  -> Đã tính toán xong vector r: shape {list(refusal_vectors.shape)}")

    # 4. Tính toán ma trận can thiệp W
    print(f"\n[BƯỚC 4/4] Bắt đầu tính toán ma trận W qua Không gian hạch & Hồi quy Ridge...")
    calculator = SteeringMatrixCalculator(
        model_name=args.model_name, device=args.device
    )
    steering_matrix = calculator.calculate(
        H_harmful=H_harmful,
        H_benign=H_benign,
        refusal_vector=refusal_vectors,
        lambda_reg=args.lambda_reg,
    )

    # 5. Lưu ra đĩa
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    torch.save(steering_matrix.cpu(), args.output_file)

    print("\n" + "=" * 80)
    print("[THÀNH CÔNG] Đã tính toán và lưu Steering Matrix W thành công!")
    print(f"Đường dẫn file: {os.path.abspath(args.output_file)}")
    print(f"Kích thước ma trận: {list(steering_matrix.shape)} [num_layers, hidden_dim, hidden_dim]")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
