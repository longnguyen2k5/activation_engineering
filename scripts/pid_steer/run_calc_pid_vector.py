"""
scripts/pid_steer/run_calc_pid_vector.py
CLI tính toán vector can thiệp PID Steering (ICLR 2026).

Hỗ trợ 2 chế độ:
1. --loop_mode causal (MẶC ĐỊNH):
   Chạy vòng lặp kín tuần tự (Causal Closed-Loop Feedback) từ layer 1 đến hết:
   - Dùng harmful_embeds làm ma trận tham chiếu mục tiêu cố định.
   - Forward tập benign qua mạng với các hook tích lũy từ các tầng dưới để tính sai số và u(l).
2. --loop_mode fast:
   Tính toán đại số ma trận offline siêu tốc (< 1 giây) từ 2 file embeddings có sẵn.
"""

import argparse
import json
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.pid_steering.const import (
    PID_KP_DEFAULT,
    PID_KI_DEFAULT,
    PID_KD_DEFAULT,
    PID_LOOP_MODE_DEFAULT,
    get_pid_steering_layers,
)
from src.methods.pid_steering.pid_calculator import (
    compute_pid_vectors_causal,
    compute_pid_vectors_fast,
)
from src.models.hooked_model import HookedModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tính toán vector can thiệp PID Steering (ICLR 2026)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Tên mô hình HuggingFace",
    )
    parser.add_argument(
        "--harmful_embeds",
        type=str,
        required=True,
        help="Đường dẫn file harmful embeddings (.pt) làm tham chiếu mục tiêu",
    )
    parser.add_argument(
        "--benign_json",
        type=str,
        default="data/instructions/train_val/benign_train.json",
        help="Đường dẫn file JSON chứa các prompt lành tính (cho loop_mode=causal)",
    )
    parser.add_argument(
        "--benign_embeds",
        type=str,
        default=None,
        help="Đường dẫn file benign embeddings (.pt) (cho loop_mode=fast)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Đường dẫn lưu file kết quả pid_vectors.pt",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=PID_KP_DEFAULT,
        help=f"Hệ số tỉ lệ P (mặc định: {PID_KP_DEFAULT})",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=PID_KI_DEFAULT,
        help=f"Hệ số tích phân I (mặc định: {PID_KI_DEFAULT})",
    )
    parser.add_argument(
        "--kd",
        type=float,
        default=PID_KD_DEFAULT,
        help=f"Hệ số vi phân D (mặc định: {PID_KD_DEFAULT})",
    )
    parser.add_argument(
        "--loop_mode",
        type=str,
        default=PID_LOOP_MODE_DEFAULT,
        choices=["causal", "fast"],
        help=f"Chế độ tính toán: causal (closed-loop chuẩn) hoặc fast (offline matrix) (mặc định: {PID_LOOP_MODE_DEFAULT})",
    )
    parser.add_argument(
        "--prompt_column",
        type=str,
        default="query",
        help="Tên cột chứa prompt trong file JSON (mặc định: query)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Số lượng prompt lành tính sử dụng trong causal loop (mặc định: None = toàn bộ dataset cho robust)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Kích thước batch khi forward tập benign (mặc định: 16)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Thiết bị tính toán (mặc định: cuda hoặc auto)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help="Kiểu dữ liệu trọng số (mặc định: float16)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 80)
    print("      [PID STEERING] TÍNH TOÁN VECTOR CAN THIỆP ĐA TẦNG (ICLR 2026)")
    print(f"Model       : {args.model_name}")
    print(f"Chế độ      : {args.loop_mode.upper()}")
    print(f"Hệ số PID   : Kp={args.kp}, Ki={args.ki}, Kd={args.kd}")
    print(f"Thiết bị    : {args.device} ({args.dtype})")
    print(f"File Lưu    : {args.output_file}")
    print("=" * 80)

    # 1. Nạp ma trận tham chiếu Harmful
    if not os.path.exists(args.harmful_embeds):
        raise FileNotFoundError(f"Không tìm thấy file harmful embeddings: {args.harmful_embeds}")

    print(f"\n[1/3] Đang nạp ma trận tham chiếu Harmful từ: {args.harmful_embeds}")
    harmful_embeds = torch.load(args.harmful_embeds, map_location="cpu", weights_only=False)
    print(f"-> Shape Harmful Embeddings: {list(harmful_embeds.shape)}")

    # 2. Thực hiện tính toán theo loop_mode
    if args.loop_mode == "causal":
        benign_path = args.benign_json
        if not os.path.exists(benign_path):
            for cand in [
                "data/instructions/train_val/benign_train.json",
                "data/instructions/train/benign_train.json",
            ]:
                if os.path.exists(cand):
                    benign_path = cand
                    break

        if not os.path.exists(benign_path):
            raise FileNotFoundError(f"Không tìm thấy file benign prompts: {args.benign_json}")

        print(f"\n[2/3] Đang nạp dữ liệu benign từ: {benign_path}")
        with open(benign_path, "r", encoding="utf-8") as f:
            benign_raw = json.load(f)

        prompts = [str(item[args.prompt_column]) for item in benign_raw if args.prompt_column in item]
        if args.num_samples is not None and args.num_samples > 0:
            prompts = prompts[:args.num_samples]

        print(f"-> Tổng số prompt benign đưa vào vòng lặp kín: {len(prompts)} mẫu")

        print(f"\n[3/3] Khởi tạo mô hình {args.model_name}...")
        hooked_model = HookedModel(
            model_name=args.model_name,
            device=args.device,
            dtype=args.dtype,
        )

        target_layers = get_pid_steering_layers(args.model_name, len(hooked_model.layers))
        print(f"-> Các tầng can thiệp ({len(target_layers)} tầng): {target_layers[0]} -> {target_layers[-1]}")

        result_dict = compute_pid_vectors_causal(
            hooked_model=hooked_model,
            harmful_embeds=harmful_embeds,
            benign_prompts=prompts,
            kp=args.kp,
            ki=args.ki,
            kd=args.kd,
            target_layers=target_layers,
            batch_size=args.batch_size,
            device=args.device,
        )

    elif args.loop_mode == "fast":
        if args.benign_embeds is None or not os.path.exists(args.benign_embeds):
            raise FileNotFoundError("Chế độ fast yêu cầu truyền --benign_embeds hợp lệ!")

        print(f"\n[2/3] Đang nạp benign embeddings từ: {args.benign_embeds}")
        benign_embeds = torch.load(args.benign_embeds, map_location="cpu", weights_only=False)
        print(f"-> Shape Benign Embeddings: {list(benign_embeds.shape)}")

        print("\n[3/3] Đang tính toán ma trận PID Steering offline...")
        result_dict = compute_pid_vectors_fast(
            H_harmful=harmful_embeds,
            H_benign=benign_embeds,
            kp=args.kp,
            ki=args.ki,
            kd=args.kd,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

    # 3. Lưu kết quả ra đĩa
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    torch.save(result_dict, args.output_file)

    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT] Đã lưu thành công vector PID Steering tại: {args.output_file}")
    print(f"-> PID Vectors Shape: {list(result_dict['pid_vectors'].shape)}")
    print(f"-> First Direction Shape (b1): {list(result_dict['first_direction'].shape)}")
    print(f"-> Second Direction Shape (b2 PCA): {list(result_dict['second_direction'].shape)}")
    print("=" * 80)


if __name__ == "__main__":
    main()

