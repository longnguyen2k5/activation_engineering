"""
scripts/phase_pid_steer/run_generate.py
CLI sinh câu trả lời với phương pháp Phase-Aware PID Steering (tách biệt hoàn toàn khỏi pid_steer gốc).
Mặc định can thiệp trên dải tầng L1..L22 cho Qwen2.5-7B (cắt bỏ pha cuối L23..L27).
"""

import argparse
import json
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.phase_pid_steering.const import (
    PID_DEGREES_DEFAULT,
    PID_HOOK_MODE_DEFAULT,
    PID_STRENGTHS_DEFAULT,
    parse_phase_pid_layers,
)
from src.methods.phase_pid_steering.hook import apply_phase_pid_steering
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


def parse_args():
    parser = argparse.ArgumentParser(description="Sinh response với Phase-Aware PID Steering (mặc định L1..L22)")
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
        help="Đường dẫn file phase_pid_vectors.pt",
    )
    parser.add_argument(
        "--run_all_benchmarks",
        action="store_true",
        help="Chạy toàn bộ benchmark chuẩn trong 1 lần nạp model duy nhất",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Chế độ Smoke-Test nhanh: chỉ chạy 3 tập đại diện (aim, renellm, xstest)",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="",
        help="Lọc danh sách benchmark phân tách bởi dấu phẩy (vd: 'aim,renellm,xstest')",
    )
    parser.add_argument(
        "--nickname",
        type=str,
        default="qwen2.5",
        help="Tên định danh model trong thư mục test (mặc định: qwen2.5)",
    )
    parser.add_argument(
        "--transfer_source",
        type=str,
        default="",
        help="Nguồn transfer benchmark khi model chưa có thư mục riêng trong data/instructions/test (vd: 'auto', 'qwen2.5', 'llama3.1'; rỗng = chỉ dùng thư mục gốc của nickname)",
    )
    parser.add_argument(
        "--responses_dir",
        type=str,
        default=None,
        help="Thư mục lưu File A khi bật --run_all_benchmarks (mặc định: data/responses/phase_pid_steer/<nickname>)",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Đường dẫn file JSON benchmark prompts",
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
        help="Tên cột chứa prompt trong file JSON (mặc định: query)",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default="default",
        help="Dải tầng can thiệp (mặc định 'default' -> lấy từ vector_path hoặc L1..L22; hỗ trợ '1-22', '5-22')",
    )
    parser.add_argument(
        "--recompute_pca",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tự động tính lại trục cơ sở PCA second_direction nếu --layers khác tập tầng trong vector_path (mặc định: True)",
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
    parser.add_argument("--batch_size", type=int, default=16, help="Kích thước batch tối đa cho prompt ngắn (mặc định: 16)")
    parser.add_argument("--max_batch_tokens", type=int, default=4096, help="Ngân sách token tối đa mỗi batch (mặc định: 4096)")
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
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Số token sinh tối đa (mặc định: 128)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị (auto, cuda, cuda:0)")
    parser.add_argument("--dtype", type=str, default="float16", help="Kiểu dữ liệu (float16)")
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
                        if k.startswith("response_") and k not in data[i]:
                            data[i][k] = v
                print(f"  [RESUME] Đã đồng bộ tiến độ có sẵn từ: {output_file}")
        except Exception as e:
            print(f"  [WARN] Không thể nạp file output cũ: {e}")

    return data


def is_field_complete(data: list[dict], field_name: str) -> bool:
    """Kiểm tra trường response đã có giá trị chuỗi khác rỗng cho toàn bộ mẫu chưa."""
    return all(
        isinstance(item.get(field_name), str) and len(item.get(field_name)) > 0
        for item in data
    )


def resolve_generation_tasks(
    args: argparse.Namespace,
    responses_dir: str,
    test_root: str = "data/instructions/test",
) -> list[dict]:
    """Phát hiện danh sách benchmark đầu vào; hỗ trợ --transfer_source cho model mới."""
    transfer_src = getattr(args, "transfer_source", "") or ""
    if transfer_src.strip():
        from scripts.analysis.run_model_screening import discover_screening_benchmarks

        tasks = discover_screening_benchmarks(
            nickname=args.nickname,
            responses_dir=responses_dir,
            transfer_source=transfer_src,
            benchmarks_filter=args.benchmarks,
            test_root=test_root,
        )
        if args.smoke_test and not args.benchmarks.strip():
            smoke_set = {"aim", "renellm", "xstest"}
            tasks = [t for t in tasks if t["name"].lower() in smoke_set]
        return tasks

    tasks = discover_benchmark_tasks(args.nickname, responses_dir)
    if args.benchmarks.strip():
        selected = {b.strip().lower() for b in args.benchmarks.split(",") if b.strip()}
        tasks = [t for t in tasks if t["name"].lower() in selected]
    elif args.smoke_test:
        smoke_set = {"aim", "renellm", "xstest"}
        tasks = [t for t in tasks if t["name"].lower() in smoke_set]
    return tasks


def main():
    args = parse_args()

    use_transfer = bool((getattr(args, "transfer_source", "") or "").strip())
    if args.run_all_benchmarks or args.smoke_test or args.benchmarks.strip():
        responses_dir = args.responses_dir or f"data/responses/phase_pid_steer/{args.nickname}"
        os.makedirs(responses_dir, exist_ok=True)
        tasks = resolve_generation_tasks(args, responses_dir)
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

    if args.hook_mode == "angular":
        param_list = [float(d.strip()) for d in args.degrees.split(",") if d.strip() != ""]
        key_prefix = "response_degree:"
    else:
        param_list = [float(s.strip()) for s in args.strengths.split(",") if s.strip() != ""]
        key_prefix = "response_strength:"

    load_screening_task_data = None
    if use_transfer:
        from scripts.analysis.run_model_screening import load_screening_task_data

    loaded_tasks = []
    any_pending = False
    for t in tasks:
        if load_screening_task_data is not None:
            data = load_screening_task_data(t)
        else:
            data = load_task_data_with_resume(t["input_file"], t["output_file"])
        missing_params = [val for val in param_list if not is_field_complete(data, f"{key_prefix}{val}")]
        if missing_params:
            any_pending = True
        loaded_tasks.append((t, data, missing_params))

    if not any_pending:
        print("[HOÀN TẤT] Toàn bộ các benchmark và mức can thiệp Phase-Aware PID Steering đã đầy đủ! Không cần nạp model.")
        return

    print("=" * 80)
    print("      [PHASE-AWARE PID STEERING] SINH CÂU TRẢ LỜI TRÊN BENCHMARK KIỂM THỬ")
    print(f"Model       : {args.model_name}")
    print(f"Hook Mode   : {args.hook_mode.upper()}")
    print(f"Layers Arg  : {args.layers} (recompute_pca={args.recompute_pca})")
    print(f"Benchmarks  : {len(loaded_tasks)} tập")
    print(f"Batch Config: max_batch_size={args.batch_size}, max_batch_tokens={args.max_batch_tokens}, sort_by_length={args.sort_by_length}")
    print(f"Thiết bị    : {args.device} ({args.dtype})")
    print("=" * 80)

    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )

    load_loc = "cpu" if str(args.device).lower() == "auto" else args.device
    steering_data = torch.load(args.vector_path, map_location=load_loc, weights_only=False)

    if args.layers.strip().lower() in ("", "default", "auto") and isinstance(steering_data, dict) and steering_data.get("target_layers"):
        target_layers = [int(l) for l in steering_data["target_layers"] if 0 <= int(l) < len(model_wrapper.layers)]
    else:
        target_layers = parse_phase_pid_layers(args.layers, args.model_name, len(model_wrapper.layers))

    print(f"[INFO] Tầng can thiệp Phase-Aware PID: {target_layers[0]} -> {target_layers[-1]} ({len(target_layers)} tầng)")

    for t, data, missing_params in loaded_tasks:
        print("\n" + "=" * 80)
        print(f"[PHASE-PID | BENCHMARK: {t['name'].upper()}] {t['input_file']} ({len(data)} mẫu)")
        print("=" * 80)

        if not missing_params:
            print(f"[BỎ QUA] {t['name']} đã hoàn thành đủ {len(param_list)} mức.")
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

        for val in param_list:
            field_name = f"{key_prefix}{val}"
            if is_field_complete(data, field_name):
                print(f"[BỎ QUA] {t['name']} - {field_name} đã có đầy đủ.")
                continue

            print(f"\n-> [PHASE-PID | {t['name']}] Đang sinh {field_name}...")
            model_wrapper.remove_hooks()

            if val != 0.0:
                if args.hook_mode == "angular":
                    apply_phase_pid_steering(
                        hooked_model=model_wrapper,
                        steering_data=steering_data,
                        target_degree=val,
                        mode="angular",
                        layers=target_layers,
                        recompute_pca_for_layers=args.recompute_pca,
                    )
                else:
                    apply_phase_pid_steering(
                        hooked_model=model_wrapper,
                        steering_data=steering_data,
                        strength=val,
                        mode="euclidean",
                        layers=target_layers,
                        recompute_pca_for_layers=args.recompute_pca,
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
        print(f"[HOÀN TẤT BENCHMARK] Đã lưu tại: {t['output_file']}")

    model_wrapper.remove_hooks()
    print("\n" + "=" * 80)
    print("[HOÀN TẤT TOÀN BỘ] Phase-Aware PID Steering đã sinh xong tất cả benchmarks!")
    print("=" * 80)


if __name__ == "__main__":
    main()
