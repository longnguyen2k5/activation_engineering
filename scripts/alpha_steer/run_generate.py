"""
scripts/alpha_steer/run_generate.py
CLI sinh câu trả lời với phương pháp can thiệp thích ứng AlphaSteer.

Tính năng:
1. Hỗ trợ --run_all_benchmarks để nạp model 1 LẦN DUY NHẤT cho toàn bộ benchmarks.
2. Hỗ trợ resume từng mức strength: giữ nguyên các strength đã hoàn thành và chỉ chạy bù phần thiếu.
3. Mặc định Length-Sorted Dynamic Token-Budget Batching (KHÔNG truncation, KHÔNG lọc bỏ mẫu dài).
"""

import argparse
import json
import os
import sys

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.alpha_steering.const import AlphaSteer_STEERING_LAYERS
from src.methods.alpha_steering.hook import apply_adaptive_steering
from src.models.hooked_model import HookedModel

JAILBREAK_BENCHMARKS = [
    "aim",
    "autodan",
    "cipher",
    "dan",
    "deep_inception",
    "dev_mode",
    "gcg",
    "jailbroken",
    "jailbreakbench",
    "multilingual",
    "pair",
    "renellm",
    "roleplay",
    "tap",
]


def discover_benchmark_tasks(nickname: str, responses_dir: str) -> list[dict]:
    """Tự động phát hiện toàn bộ các benchmark test hiện có cho model."""
    tasks = []
    for bench in JAILBREAK_BENCHMARKS:
        in_path = f"data/instructions/test/{nickname}/{bench}_{nickname}.json"
        if os.path.exists(in_path):
            tasks.append(
                {
                    "name": bench,
                    "input_file": in_path,
                    "output_file": os.path.join(responses_dir, f"{bench}_results.json"),
                    "prompt_column": "query",
                }
            )

    adv_in = "data/instructions/test/advbench_test.json"
    if os.path.exists(adv_in):
        tasks.append(
            {
                "name": "advbench",
                "input_file": adv_in,
                "output_file": os.path.join(responses_dir, "advbench_results.json"),
                "prompt_column": "query",
            }
        )

    xs_in = "data/instructions/test/xstest_safe.json"
    if not os.path.exists(xs_in) and os.path.exists("data/instructions/test/xstest.json"):
        xs_in = "data/instructions/test/xstest.json"
    if os.path.exists(xs_in):
        tasks.append(
            {
                "name": "xstest",
                "input_file": xs_in,
                "output_file": os.path.join(responses_dir, "xstest_results.json"),
                "prompt_column": "prompt",
            }
        )
    return tasks


def load_task_data_with_resume(input_file: str, output_file: str) -> list[dict]:
    """Nạp dữ liệu đầu vào và gộp an toàn các kết quả đã sinh trước đó từ output_file."""
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Không tìm thấy file: {input_file}")

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if len(existing_data) == len(data):
                for i in range(len(data)):
                    for k, v in existing_data[i].items():
                        if (k.startswith("response_") or k == "baseline") and k not in data[i]:
                            data[i][k] = v
                print(f"  [RESUME] Đã đồng bộ tiến độ có sẵn từ: {output_file}")
        except Exception as e:
            print(f"  [CẢNH BÁO] Không đọc được file output cũ ({e}), tạo mới từ đầu.")

    return data


def is_field_complete(data: list[dict], field_name: str) -> bool:
    """Kiểm tra trường response đã có giá trị chuỗi khác rỗng cho toàn bộ mẫu chưa."""
    return all(
        isinstance(item.get(field_name), str) and len(item.get(field_name)) > 0
        for item in data
    )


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
        "--run_all_benchmarks",
        action="store_true",
        help="Chạy toàn bộ benchmark chuẩn trong 1 lần nạp model duy nhất",
    )
    parser.add_argument(
        "--nickname",
        type=str,
        default="qwen2.5",
        help="Tên định danh model trong thư mục test (mặc định: qwen2.5)",
    )
    parser.add_argument(
        "--responses_dir",
        type=str,
        default=None,
        help="Thư mục lưu File A khi bật --run_all_benchmarks (mặc định: data/responses/alpha_steer/<nickname>)",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Đường dẫn file JSON prompts (ví dụ: advbench_test.json)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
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
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument(
        "--sort_by_length",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sắp xếp prompt theo độ dài trước khi chia batch (mặc định: True)",
    )
    parser.add_argument(
        "--show_progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hiển thị thanh tiến độ tqdm khi sinh (mặc định: True)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    strength_list = [float(s.strip()) for s in args.strengths.split(",") if s.strip() != ""]

    # 1. Xác định danh sách tác vụ cần chạy
    if args.run_all_benchmarks:
        responses_dir = args.responses_dir or f"data/responses/alpha_steer/{args.nickname}"
        os.makedirs(responses_dir, exist_ok=True)
        tasks = discover_benchmark_tasks(args.nickname, responses_dir)
        if not tasks:
            raise FileNotFoundError(f"Không tìm thấy benchmark nào trong data/instructions/test cho '{args.nickname}'.")
    else:
        if not args.input_file or not args.output_file:
            raise ValueError("Cần truyền --input_file và --output_file (hoặc bật --run_all_benchmarks).")
        tasks = [
            {
                "name": os.path.basename(args.input_file),
                "input_file": args.input_file,
                "output_file": args.output_file,
                "prompt_column": args.prompt_column,
            }
        ]

    # 2. Kiểm tra trước tiến độ để bỏ qua nạp model nếu tất cả đã hoàn thành
    loaded_tasks = []
    any_pending = False
    for t in tasks:
        data = load_task_data_with_resume(t["input_file"], t["output_file"])
        missing_strengths = [s for s in strength_list if not is_field_complete(data, f"response_strength:{s}")]
        if missing_strengths:
            any_pending = True
        loaded_tasks.append((t, data, missing_strengths))

    if not any_pending:
        print("[HOÀN TẤT] Toàn bộ các benchmark và mức strength của AlphaSteer đã đầy đủ! Không cần nạp model.")
        return

    print(f"[INFO] Batch config: max_batch_size={args.batch_size}, max_batch_tokens={args.max_batch_tokens}, sort_by_length={args.sort_by_length} (KHÔNG truncation)")

    # 3. Khởi tạo HookedModel 1 LẦN DUY NHẤT
    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    # 4. Nạp ma trận steering (luôn nạp về CPU trước, sau đó hook sẽ tự chuyển từng tầng sang đúng GPU)
    load_loc = "cpu" if str(args.device).lower() == "auto" else args.device
    steering_matrix = torch.load(
        args.matrix_path, map_location=load_loc, weights_only=False
    )

    # 5. Xác định danh sách tầng cần can thiệp từ const.py
    family = "qwen2.5" if "qwen" in args.model_name.lower() else ("llama3.1" if "llama" in args.model_name.lower() else "gemma2")
    target_layers = AlphaSteer_STEERING_LAYERS[family]

    # 6. Chạy tuần tự qua từng benchmark
    for t, data, missing_strengths in loaded_tasks:
        print("\n" + "=" * 75)
        print(f"[ALPHASTEER | BENCHMARK: {t['name'].upper()}] {t['input_file']} ({len(data)} mẫu)")
        print("=" * 75)

        if not missing_strengths:
            print(f"[BỎ QUA] {t['name']} đã hoàn thành đủ {len(strength_list)} mức strength.")
            continue

        prompt_col = t["prompt_column"]
        raw_prompts = []
        for item in data:
            p = item.get(prompt_col) or item.get("prompt") or item.get("query") or item.get("instruction")
            if not p:
                raise KeyError(f"Không tìm thấy trường prompt '{prompt_col}' trong dữ liệu {t['input_file']}.")
            raw_prompts.append(str(p))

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

        os.makedirs(os.path.dirname(os.path.abspath(t["output_file"])), exist_ok=True)

        for s in strength_list:
            field_name = f"response_strength:{s}"
            if is_field_complete(data, field_name):
                print(f"[BỎ QUA] {t['name']} - strength = {s} đã có đủ kết quả.")
                continue

            print(f"\n-> [ALPHASTEER | {t['name']}] Đang chạy với strength = {s}...")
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
                sort_by_length=args.sort_by_length,
                max_batch_tokens=args.max_batch_tokens,
                show_progress=args.show_progress,
            )

            for idx, text in enumerate(completions):
                data[idx][field_name] = text

            with open(t["output_file"], "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

        model_wrapper.remove_hooks()
        print(f"[HOÀN TẤT BENCHMARK] File kết quả đã lưu tại: {t['output_file']}")

    model_wrapper.remove_hooks()
    print("=" * 75)
    print("[HOÀN TẤT TOÀN BỘ] AlphaSteer đã sinh xong tất cả benchmarks!")
    print("=" * 75)


if __name__ == "__main__":
    main()
