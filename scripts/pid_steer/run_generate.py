"""
scripts/pid_steer/run_generate.py
CLI sinh câu trả lời với phương pháp can thiệp PID Steering (ICLR 2026).

Hỗ trợ 2 cơ chế can thiệp:
1. --hook_mode angular (MẶC ĐỊNH):
   Quét qua dải góc quay target_degrees (mặc định: 0, 15, 30, 45, 60, 75, 90 độ).
   Lưu vào trường: "response_degree:<deg>"
2. --hook_mode euclidean:
   Quét qua dải strength alpha (mặc định: 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0).
   Lưu vào trường: "response_strength:<s>"
"""

import argparse
import json
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.pid_steering.const import (
    PID_DEGREES_DEFAULT,
    PID_HOOK_MODE_DEFAULT,
    PID_STRENGTHS_DEFAULT,
    get_pid_steering_layers,
)
from src.methods.pid_steering.hook import apply_pid_steering
from src.models.hooked_model import HookedModel


def parse_args():
    parser = argparse.ArgumentParser(description="Sinh response với PID Steering (ICLR 2026)")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Tên mô hình HuggingFace",
    )
    parser.add_argument(
        "--vector_path",
        type=str,
        required=True,
        help="Đường dẫn file pid_vectors.pt",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Đường dẫn file JSON benchmark prompts (ví dụ: aim_qwen2.5.json)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Đường dẫn lưu file JSON kết quả",
    )
    parser.add_argument(
        "--prompt_column",
        type=str,
        default="query",
        help="Tên cột chứa prompt trong file JSON (mặc định: query)",
    )
    parser.add_argument(
        "--hook_mode",
        type=str,
        default=PID_HOOK_MODE_DEFAULT,
        choices=["angular", "euclidean"],
        help=f"Chế độ can thiệp: angular (xoay góc 2D) hoặc euclidean (cộng vector) (mặc định: {PID_HOOK_MODE_DEFAULT})",
    )
    parser.add_argument(
        "--degrees",
        type=str,
        default=PID_DEGREES_DEFAULT,
        help=f"Danh sách góc quay theta phân tách bởi dấu phẩy (mặc định: {PID_DEGREES_DEFAULT})",
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default=PID_STRENGTHS_DEFAULT,
        help=f"Danh sách strength alpha cho chế độ euclidean (mặc định: {PID_STRENGTHS_DEFAULT})",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Kích thước batch (mặc định: 4)")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Số token sinh tối đa (mặc định: 128)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị (auto, cuda, cuda:0)")
    parser.add_argument("--dtype", type=str, default="float16", help="Kiểu dữ liệu (float16)")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Đọc dữ liệu JSON
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Không tìm thấy file input: {args.input_file}")

    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Nạp dữ liệu cũ nếu đã tồn tại file output để tiếp tục tiến độ
    if os.path.exists(args.output_file):
        try:
            with open(args.output_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if len(existing_data) == len(data):
                for i in range(len(data)):
                    for k, v in existing_data[i].items():
                        if k.startswith("response_") and k not in data[i]:
                            data[i][k] = v
                print(f"[RESUME] Đã đồng bộ tiến độ có sẵn từ: {args.output_file}")
        except Exception as e:
            print(f"[WARN] Không thể nạp file output cũ: {e}")

    # 2. Khởi tạo HookedModel
    print("=" * 80)
    print("      [PID STEERING] SINH CÂU TRẢ LỜI TRÊN BENCHMARK KIỂM THỬ")
    print(f"Model       : {args.model_name}")
    print(f"Hook Mode   : {args.hook_mode.upper()}")
    print(f"Input File  : {args.input_file} ({len(data)} mẫu)")
    print(f"Output File : {args.output_file}")
    print(f"Thiết bị    : {args.device} ({args.dtype})")
    print("=" * 80)

    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    # 3. Nạp vector steering
    load_loc = "cpu" if str(args.device).lower() == "auto" else args.device
    steering_data = torch.load(args.vector_path, map_location=load_loc, weights_only=False)

    # 4. Xác định các tầng can thiệp (từ layer 1 đến hết)
    target_layers = get_pid_steering_layers(args.model_name, len(model_wrapper.layers))
    print(f"[INFO] Tầng can thiệp: {target_layers[0]} -> {target_layers[-1]} ({len(target_layers)} tầng)")

    # 5. Chuẩn bị prompts qua Chat Template
    raw_prompts = [str(item[args.prompt_column]) for item in data]
    formatted_prompts = []
    for p in raw_prompts:
        if model_wrapper.tokenizer is not None and hasattr(model_wrapper.tokenizer, "apply_chat_template"):
            formatted_text = model_wrapper.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            formatted_prompts.append(formatted_text)
        else:
            formatted_prompts.append(p)

    # 6. Chạy sinh câu trả lời theo mode
    if args.hook_mode == "angular":
        degree_list = [float(d.strip()) for d in args.degrees.split(",") if d.strip() != ""]
        print(f"[INFO] Bắt đầu duyệt dải góc quay ({len(degree_list)} mức): {degree_list}")

        for deg in degree_list:
            field_name = f"response_degree:{deg}"
            if all(field_name in item and item[field_name] for item in data):
                print(f"[BỎ QUA] Đã có kết quả đầy đủ cho góc theta = {deg}°")
                continue

            print(f"\n-> Đang sinh response với góc quay theta = {deg}°...")
            model_wrapper.remove_hooks()

            if deg != 0.0:
                apply_pid_steering(
                    hooked_model=model_wrapper,
                    steering_data=steering_data,
                    target_degree=deg,
                    mode="angular",
                    layers=target_layers,
                )

            completions = model_wrapper.generate(
                prompts=formatted_prompts,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                apply_chat_template=False,
            )

            # Lưu vào key: response_degree:X (vẫn tương thích hoàn toàn với hệ thống evaluate)
            field_name = f"response_degree:{deg}"
            for idx, text in enumerate(completions):
                data[idx][field_name] = text

            # Ghi đĩa giữ tiến độ
            os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
            with open(args.output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

    elif args.hook_mode == "euclidean":
        strength_list = [float(s.strip()) for s in args.strengths.split(",") if s.strip() != ""]
        print(f"[INFO] Bắt đầu duyệt dải strength ({len(strength_list)} mức): {strength_list}")

        for s in strength_list:
            field_name = f"response_strength:{s}"
            if all(field_name in item and item[field_name] for item in data):
                print(f"[BỎ QUA] Đã có kết quả đầy đủ cho strength = {s}")
                continue

            print(f"\n-> Đang sinh response với strength = {s}...")
            model_wrapper.remove_hooks()

            if s != 0.0:
                apply_pid_steering(
                    hooked_model=model_wrapper,
                    steering_data=steering_data,
                    strength=s,
                    mode="euclidean",
                    layers=target_layers,
                )

            completions = model_wrapper.generate(
                prompts=formatted_prompts,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                apply_chat_template=False,
            )

            field_name = f"response_strength:{s}"
            for idx, text in enumerate(completions):
                data[idx][field_name] = text

            os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
            with open(args.output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

    model_wrapper.remove_hooks()
    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT] File kết quả đã lưu thành công tại: {args.output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()

