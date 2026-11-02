import argparse
import json
import os
import sys

import torch

sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "..",
    )
)

from src.extractors.activation_extractor import ActivationExtractor
from src.models.hooked_model import HookedModel


def main():
    parser = argparse.ArgumentParser(
        description="Trích xuất Activation Tensor từ file JSON"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Tên model HuggingFace",
    )
    parser.add_argument(
        "--input_file", type=str, required=True, help="Đường dẫn file JSON chứa prompts"
    )
    parser.add_argument(
        "--prompt_column",
        type=str,
        default="instruction",
        help="Tên trường chứa text trong JSON",
    )
    parser.add_argument(
        "--output_file", type=str, required=True, help="Đường dẫn lưu file tensor .pt"
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Kích thước batch")
    parser.add_argument(
        "--device", type=str, default="cuda", help="Thiết bị (cuda hoặc cpu)"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help="Kiểu dữ liệu (float16 hoặc bfloat16)",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=0,
        help="Giới hạn số mẫu trích xuất (0 để trích xuất toàn bộ)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"File {args.input_file} không tồn tại.")

    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompts = [
        str(item[args.prompt_column]).strip()
        for item in data
        if args.prompt_column in item
    ]

    if args.sample_limit > 0 and len(prompts) > args.sample_limit:
        print(f"[INFO] Giới hạn lấy {args.sample_limit}/{len(prompts)} mẫu đầu tiên.")
        prompts = prompts[:args.sample_limit]

    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    extractor = ActivationExtractor(model_wrapper)
    embeddings = extractor.extract(
        prompts,
        batch_size=args.batch_size,
        token_position=-1,
    )

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    torch.save(embeddings, args.output_file)

    print("=" * 60)
    print("[HOÀN TẤT] Tensor đã được lưu thành công!")
    print(f"Shape : {embeddings.shape}  -> [num_prompts, num_layers, hidden_dim]")
    print(f"Path  : {os.path.abspath(args.output_file)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
