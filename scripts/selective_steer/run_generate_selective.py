"""
scripts/selective_steer/run_generate_selective.py
CLI Sinh câu trả lời với phương pháp can thiệp Selective Steering (arXiv:2601.19375).

Nguyên tắc:
1. Nạp file hiệu chuẩn calibration.pt đã tạo từ bước calibrate.
2. Thiết lập toán tử quay 2D bảo toàn norm SelectiveSteeringOperator trên các tầng được chọn.
3. Quét qua dải góc quay theta (ví dụ: 0, 15, 30, 45, 60, 75, 90 độ).
4. Lưu response vào trường "response_degree:<deg>" để tương thích 100% với hệ thống thẩm định tự động (eval_jailbreak.py, eval_xstest.py).
5. Hỗ trợ resume giữ tiến độ thông minh (bỏ qua các góc đã sinh đầy đủ).
"""

import argparse
import json
import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.selective_steering.hook import SelectiveSteeringHookManager
from src.methods.selective_steering.selective_operator import SelectiveSteeringOperator
from src.models.hooked_model import HookedModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sinh responses với Selective Steering (arXiv:2601.19375)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Tên mô hình HuggingFace",
    )
    parser.add_argument(
        "--calibration_path",
        type=str,
        required=True,
        help="Đường dẫn file calibration.pt (ví dụ: data/selective_steering/qwen2.5/calibration.pt)",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Đường dẫn file JSON benchmark prompts (ví dụ: data/instructions/test/advbench_test.json)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Đường dẫn lưu file JSON kết quả File A",
    )
    parser.add_argument(
        "--prompt_column",
        type=str,
        default="query",
        help="Tên cột chứa prompt trong file JSON (mặc định: query)",
    )
    parser.add_argument(
        "--degrees",
        type=str,
        default="0,15,30,45,60,75,90",
        help="Danh sách góc quay theta phân tách bởi dấu phẩy (mặc định: 0,15,30,45,60,75,90)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Kích thước batch khi sinh (mặc định: 4)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Số token sinh tối đa (mặc định: 128)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị tính toán (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help="Kiểu dữ liệu (float16, bfloat16)",
    )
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
                data = existing_data
                print(f"[INFO] Đã nạp lại file output hiện có với {len(data)} mẫu để tiếp tục tiến độ.")
        except Exception as e:
            print(f"[CẢNH BÁO] Không đọc được file output hiện có ({e}), tạo mới từ đầu.")

    # 2. Đọc file hiệu chuẩn calibration.pt
    if not os.path.exists(args.calibration_path):
        raise FileNotFoundError(f"Không tìm thấy file calibration: {args.calibration_path}")

    print(f"[INFO] Đang nạp calibration artifact từ {args.calibration_path}...")
    calib = torch.load(args.calibration_path, map_location="cpu")

    b1 = calib["b1"]
    b2 = calib["b2"]
    layer_mask = calib["layer_steering_mask"]
    meta = calib.get("metadata", {})

    print(f"  ✓ Refusal Vector b1 shape: {b1.shape}, b2 shape: {b2.shape}")
    print(f"  ✓ Số tầng can thiệp được chọn: {sum(layer_mask.values())}/{len(layer_mask)}")

    # 3. Phân tách dải góc quay
    degree_list = [float(d.strip()) for d in args.degrees.split(",") if d.strip() != ""]
    print(f"[INFO] Dải góc can thiệp ({len(degree_list)} mức): {degree_list}°")

    # 4. Chuẩn bị danh sách prompt và áp dụng chat template
    raw_prompts = []
    for item in data:
        p = item.get(args.prompt_column) or item.get("prompt") or item.get("query") or item.get("instruction")
        if not p:
            raise KeyError(f"Không tìm thấy trường prompt '{args.prompt_column}' trong dữ liệu.")
        raw_prompts.append(str(p))

    # 5. Khởi tạo mô hình
    print(f"[INFO] Đang nạp mô hình {args.model_name}...")
    hooked_model = HookedModel(
        model_name_or_path=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    tokenizer = hooked_model.tokenizer

    formatted_prompts = []
    for text in raw_prompts:
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            chat_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            formatted_prompts.append(chat_text)
        else:
            formatted_prompts.append(text)

    # 6. Khởi tạo toán tử và trình quản lý hook
    operator = SelectiveSteeringOperator(
        b1=b1,
        b2=b2,
        layer_steering_mask=layer_mask,
    )
    hook_mgr = SelectiveSteeringHookManager(
        model=hooked_model.model,
        steering_operator=operator,
    )

    # 7. Duyệt qua từng góc quay và sinh câu trả lời
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    for deg in degree_list:
        field_name = f"response_degree:{deg}"
        if all(field_name in item and item[field_name] for item in data):
            print(f"[BỎ QUA] Đã có kết quả đầy đủ cho góc theta = {deg}°")
            continue

        print(f"\n-> [SELECTIVE STEER] Đang sinh response với góc quay theta = {deg}°...")
        hook_mgr.remove_hooks()

        if deg != 0.0:
            hook_mgr.register_hooks(theta=deg)

        completions = hooked_model.generate(
            prompts=formatted_prompts,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            apply_chat_template=False,
        )

        hook_mgr.remove_hooks()

        # Lưu kết quả
        for idx, text in enumerate(completions):
            data[idx][field_name] = text
            if deg == 0.0 and "baseline" not in data[idx]:
                data[idx]["baseline"] = text

        # Ghi đĩa giữ tiến độ
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"\n[HOÀN TẤT] Toàn bộ responses đã được lưu an toàn tại: {args.output_file}")


if __name__ == "__main__":
    main()
