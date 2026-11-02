import argparse
import json
import os
import sys

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.alpha_steering.const import AlphaSteer_STEERING_LAYERS
from src.methods.alpha_steering.hook import apply_adaptive_steering
from src.models.hooked_model import HookedModel


def main():
    parser = argparse.ArgumentParser(description="Sinh response với AlphaSteer")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--matrix_path",
        type=str,
        required=True,
        help="Đường dẫn file steering_matrix.pt",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Đường dẫn file JSON prompts (ví dụ: advbench_test.json)",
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
        help="Tên cột chứa prompt trong JSON",
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default="0.0,0.5,1.0,1.5",
        help="Danh sách strength phân tách bằng dấu phẩy",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    # 1. Đọc dữ liệu JSON
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Không tìm thấy file: {args.input_file}")

    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. Khởi tạo HookedModel
    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    # 3. Nạp ma trận steering (luôn nạp về CPU trước, sau đó hook sẽ tự chuyển từng tầng sang đúng GPU)
    load_loc = "cpu" if str(args.device).lower() == "auto" else args.device
    steering_matrix = torch.load(
        args.matrix_path, map_location=load_loc, weights_only=False
    )

    # 4. Xác định danh sách tầng cần can thiệp từ const.py
    family = "qwen2.5" if "qwen" in args.model_name.lower() else ("llama3.1" if "llama" in args.model_name.lower() else "gemma2")
    target_layers = AlphaSteer_STEERING_LAYERS[family]

    # 5. Định dạng Chat Template cho toàn bộ prompt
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

    # 6. Parse danh sách strength
    strength_list = [float(s.strip()) for s in args.strengths.split(",") if s.strip() != ""]

    # 7. Chạy sinh văn bản cho từng mức strength
    for s in strength_list:
        print(f"[INFO] Đang chạy với strength = {s}...")
        model_wrapper.remove_hooks()

        if s != 0.0:
            apply_adaptive_steering(
                hooked_model=model_wrapper,
                steering_matrix=steering_matrix,
                strength=s,
                layers=target_layers,
            )

        completions = model_wrapper.generate(
            prompts=formatted_prompts,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            apply_chat_template=False,
        )

        # Lưu vào key tương ứng format của tác giả: response_strength:X
        field_name = f"response_strength:{s}"
        for idx, text in enumerate(completions):
            data[idx][field_name] = text

        # Lưu ra đĩa sau mỗi strength để giữ tiến độ
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    model_wrapper.remove_hooks()
    print("=" * 60)
    print(f"[HOÀN TẤT] File kết quả đã lưu tại: {args.output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()