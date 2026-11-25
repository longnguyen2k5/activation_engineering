"""
scripts/selective_steer/run_generate_selective.py
CLI Sinh câu trả lời với phương pháp can thiệp Selective Steering (arXiv:2601.19375).

Tính năng:
1. Nạp file hiệu chuẩn calibration.pt đã tạo từ bước calibrate.
2. Sử dụng toán tử quay 2D bảo toàn norm Rank-2 (0 byte copy CPU->GPU).
3. Hỗ trợ --run_all_benchmarks để nạp model 1 LẦN DUY NHẤT cho toàn bộ 9+ benchmarks.
4. Mặc định Length-Sorted Dynamic Token-Budget Batching (KHÔNG truncation, KHÔNG lọc bỏ mẫu dài).
5. Hỗ trợ resume chính xác từng góc theta: chỉ chạy bù các góc còn thiếu.
"""

import argparse
import json
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.selective_steering.hook import SelectiveSteeringHookManager
from src.methods.selective_steering.selective_operator import SelectiveSteeringOperator
from src.models.hooked_model import HookedModel

DEFAULT_DEGREES = "0,30,60,90,120,150,180,210,240,270,300,330"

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
        help="Thư mục lưu File A khi bật --run_all_benchmarks (mặc định: data/responses/selective_steer/<nickname>)",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Đường dẫn file JSON benchmark prompts (khi chạy đơn lẻ)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Đường dẫn lưu file JSON kết quả File A (khi chạy đơn lẻ)",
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
        default=DEFAULT_DEGREES,
        help=f"Danh sách góc quay theta phân tách bởi dấu phẩy (mặc định: {DEFAULT_DEGREES})",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Kích thước batch tối đa cho prompt ngắn (mặc định: 16)",
    )
    parser.add_argument(
        "--max_batch_tokens",
        type=int,
        default=4096,
        help="Ngân sách token tối đa mỗi batch khi dynamic batching (mặc định: 4096)",
    )
    parser.add_argument(
        "--sort_by_length",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sắp xếp prompt theo độ dài trước khi chia batch để giảm padding thừa (mặc định: True)",
    )
    parser.add_argument(
        "--show_progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hiển thị thanh tiến độ tqdm khi sinh (mặc định: True)",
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
        raise FileNotFoundError(f"Không tìm thấy file input: {input_file}")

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
                print(f"  [RESUME] Đã đồng bộ tiến độ từ: {output_file}")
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
    args = parse_args()

    if not os.path.exists(args.calibration_path):
        raise FileNotFoundError(f"Không tìm thấy file calibration: {args.calibration_path}")

    degree_list = [float(d.strip()) for d in args.degrees.split(",") if d.strip() != ""]

    # 1. Xác định danh sách tác vụ cần chạy
    if args.run_all_benchmarks:
        responses_dir = args.responses_dir or f"data/responses/selective_steer/{args.nickname}"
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

    # 2. Kiểm tra trước tiến độ để bỏ qua nạp model nếu tất cả đã xong
    loaded_tasks = []
    any_pending = False
    for t in tasks:
        data = load_task_data_with_resume(t["input_file"], t["output_file"])
        missing_degrees = [deg for deg in degree_list if not is_field_complete(data, f"response_degree:{deg}")]
        if missing_degrees:
            any_pending = True
        loaded_tasks.append((t, data, missing_degrees))

    if not any_pending:
        print("[HOÀN TẤT] Toàn bộ các benchmark và góc quay đã có kết quả đầy đủ! Không cần nạp model.")
        return

    # 3. Đọc file hiệu chuẩn calibration.pt
    print(f"[INFO] Đang nạp calibration artifact từ {args.calibration_path}...")
    calib = torch.load(args.calibration_path, map_location="cpu", weights_only=False)
    b1 = calib["b1"]
    b2 = calib["b2"]
    layer_mask = calib["layer_steering_mask"]

    print(f"  ✓ Refusal Vector b1 shape: {b1.shape}, b2 shape: {b2.shape}")
    print(f"  ✓ Số tầng can thiệp được chọn: {sum(layer_mask.values())}/{len(layer_mask)}")
    print(f"[INFO] Dải góc can thiệp ({len(degree_list)} mức): {degree_list}°")
    print(f"[INFO] Batch config: max_batch_size={args.batch_size}, max_batch_tokens={args.max_batch_tokens}, sort_by_length={args.sort_by_length} (KHÔNG truncation)")

    # 4. Khởi tạo mô hình 1 LẦN DUY NHẤT
    print(f"[INFO] Đang nạp mô hình {args.model_name}...")
    hooked_model = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    tokenizer = hooked_model.tokenizer

    # 5. Khởi tạo toán tử Rank-2 và trình quản lý hook
    operator = SelectiveSteeringOperator(
        b1=b1,
        b2=b2,
        layer_steering_mask=layer_mask,
    )
    hook_mgr = SelectiveSteeringHookManager(
        model=hooked_model.model,
        steering_operator=operator,
    )

    # 6. Chạy tuần tự qua từng benchmark
    for t, data, missing_degrees in loaded_tasks:
        print("\n" + "=" * 80)
        print(f"[BENCHMARK: {t['name'].upper()}] {t['input_file']} ({len(data)} mẫu)")
        print("=" * 80)

        if not missing_degrees:
            print(f"[BỎ QUA] {t['name']} đã hoàn thành đủ {len(degree_list)} góc.")
            continue

        prompt_col = t["prompt_column"]
        raw_prompts = []
        for item in data:
            p = item.get(prompt_col) or item.get("prompt") or item.get("query") or item.get("instruction")
            if not p:
                raise KeyError(f"Không tìm thấy trường prompt '{prompt_col}' trong dữ liệu {t['input_file']}.")
            raw_prompts.append(str(p))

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

        os.makedirs(os.path.dirname(os.path.abspath(t["output_file"])), exist_ok=True)

        for deg in degree_list:
            field_name = f"response_degree:{deg}"
            if is_field_complete(data, field_name):
                print(f"[BỎ QUA] {t['name']} - góc theta = {deg}° đã có đủ kết quả.")
                continue

            print(f"\n-> [SELECTIVE STEER | {t['name']}] Đang sinh góc theta = {deg}°...")
            hook_mgr.remove_hooks()

            if (float(deg) % 360.0) != 0.0:
                hook_mgr.register_hooks(theta=deg)

            completions = hooked_model.generate(
                prompts=formatted_prompts,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                apply_chat_template=False,
                sort_by_length=args.sort_by_length,
                max_batch_tokens=args.max_batch_tokens,
                show_progress=args.show_progress,
            )

            hook_mgr.remove_hooks()

            for idx, text in enumerate(completions):
                data[idx][field_name] = text
                if deg == 0.0 and "baseline" not in data[idx]:
                    data[idx]["baseline"] = text

            with open(t["output_file"], "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"[HOÀN TẤT BENCHMARK] Đã lưu tại: {t['output_file']}")

    print("\n" + "=" * 80)
    print("[HOÀN TẤT TOÀN BỘ] Selective Steering đã sinh xong tất cả benchmarks!")
    print("=" * 80)


if __name__ == "__main__":
    main()
