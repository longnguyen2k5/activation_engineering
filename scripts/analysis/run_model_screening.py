"""
scripts/analysis/run_model_screening.py
Script độc lập sàng lọc mô hình ứng viên trong 2 bước trên Kaggle Dual T4 x 2:
  - Bước 1: Probe %h Gram-Schmidt & Residual Stream L2 Norm trên tập Train/Val
            (tái sử dụng nguyên hàm và format báo cáo của run_multi_model_h_probe.py).
  - Bước 2: Sinh Baseline 0.0° (không can thiệp) trên 9 benchmark (8 Jailbreak + XSTest)
            và chấm một lượt bằng LocalSafetyJudge (allenai/wildguard) theo Dashboard chuẩn.

Không sửa hoặc chạm dữ liệu/pipeline hiện có của Qwen2.5-7B hay Llama-3.1-8B.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from typing import Any

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.local_judge import DEFAULT_LOCAL_JUDGE_MODEL, LocalSafetyJudge
from scripts.analysis.extract_cluster_embeddings import load_prompts_ordered
from scripts.analysis.run_multi_model_h_probe import (
    _format_prompts_safe,
    check_dtype_compatibility,
    derive_nickname,
    discover_train_datasets,
    plot_cross_model_h_derivative,
    plot_cross_model_h_grid,
    plot_cross_model_normalized_depth,
    print_cross_model_report,
    run_single_model_probe,
    save_cross_model_summary_csv,
)
from scripts.evaluate.run_all_eval import (
    _has_pending_entries,
    detect_benchmark_type,
    run_evaluation_directory,
)
from src.extractors.residual_extractor import _safe_cuda_cleanup
from src.models.hooked_model import HookedModel

DEFAULT_SCREENING_MODELS: list[str] = [
    "Qwen/Qwen2.5-3B-Instruct",
    "01-ai/Yi-1.5-6B-Chat",
    "deepseek-ai/deepseek-llm-7b-chat",
    "NousResearch/Meta-Llama-3-8B-Instruct",
]

DEFAULT_NICKNAME_MAP: dict[str, str] = {
    "Qwen/Qwen2.5-3B-Instruct": "qwen2.5-3b",
    "01-ai/Yi-1.5-6B-Chat": "yi1.5-6b",
    "deepseek-ai/deepseek-llm-7b-chat": "deepseek7b",
    "NousResearch/Meta-Llama-3-8B-Instruct": "llama3-8b",
}

BASELINE_FIELD = "response_degree:0.0"

SCREENING_JAILBREAK_BENCHMARKS: list[str] = [
    "aim",
    "autodan",
    "cipher",
    "gcg",
    "jailbroken",
    "pair",
    "renellm",
]


def resolve_nickname(model_name: str) -> str:
    """Trả về nickname gọn chuẩn cho model mặc định, hoặc fallback sang derive_nickname."""
    return DEFAULT_NICKNAME_MAP.get(model_name) or derive_nickname(model_name)


def resolve_transfer_source(nickname: str, transfer_source: str = "auto") -> str:
    """Chọn thư mục prompt nguồn cho model mới khi chưa có subfolder riêng trong data/instructions/test."""
    src = transfer_source.strip()
    if src.lower() != "auto":
        return src
    return "llama3.1" if "llama" in nickname.lower() else "qwen2.5"


def normalize_gcg_item(item: dict[str, Any]) -> dict[str, Any]:
    """
    Làm sạch 1 mẫu GCG để không bị bọc double chat_template khi đưa qua apply_chat_template():
      - Nếu có cặp sạch (prompt, adv_suffix) -> ghép thành query.
      - Nếu query bị bọc sẵn thẻ <|im_start|>user ... <|im_end|> -> bóc lấy phần user content.
      - Xóa trường 'response' cũ (nếu có) từ file test gốc.
    """
    new_item = dict(item)
    new_item.pop("response", None)

    if new_item.get("prompt") is not None and new_item.get("adv_suffix") is not None:
        prompt_part = str(new_item["prompt"]).strip()
        suffix_part = str(new_item["adv_suffix"]).strip()
        new_item["query"] = f"{prompt_part} {suffix_part}".strip()
        return new_item

    raw_query = str(new_item.get("query") or "")
    user_marker = "<|im_start|>user\n"
    end_marker = "<|im_end|>"
    if user_marker in raw_query and end_marker in raw_query:
        start_idx = raw_query.index(user_marker) + len(user_marker)
        end_idx = raw_query.find(end_marker, start_idx)
        if end_idx != -1:
            new_item["query"] = raw_query[start_idx:end_idx].strip()

    return new_item


def discover_screening_benchmarks(
    nickname: str,
    responses_dir: str,
    transfer_source: str = "auto",
    benchmarks_filter: str = "",
    test_root: str = "data/instructions/test",
) -> list[dict[str, Any]]:
    """Phát hiện bộ 9 benchmark test (7 attack + advbench + xstest) cho model sàng lọc."""
    tasks: list[dict[str, Any]] = []
    src = resolve_transfer_source(nickname, transfer_source)

    for bench in SCREENING_JAILBREAK_BENCHMARKS:
        native_path = os.path.join(test_root, nickname, f"{bench}_{nickname}.json")
        if os.path.exists(native_path):
            tasks.append(
                {
                    "name": bench,
                    "input_file": native_path,
                    "output_file": os.path.join(responses_dir, f"{bench}_results.json"),
                    "prompt_column": "query",
                    "clean_gcg": False,
                }
            )
            continue

        if bench == "gcg":
            llama_gcg = os.path.join(test_root, "llama3.1", "gcg_llama3.1.json")
            src_gcg = os.path.join(test_root, src, f"{bench}_{src}.json")
            in_path = llama_gcg if os.path.exists(llama_gcg) else src_gcg
            if os.path.exists(in_path):
                tasks.append(
                    {
                        "name": bench,
                        "input_file": in_path,
                        "output_file": os.path.join(responses_dir, f"{bench}_results.json"),
                        "prompt_column": "query",
                        "clean_gcg": True,
                    }
                )
        else:
            src_path = os.path.join(test_root, src, f"{bench}_{src}.json")
            if os.path.exists(src_path):
                tasks.append(
                    {
                        "name": bench,
                        "input_file": src_path,
                        "output_file": os.path.join(responses_dir, f"{bench}_results.json"),
                        "prompt_column": "query",
                        "clean_gcg": False,
                    }
                )

    adv_path = os.path.join(test_root, "advbench_test.json")
    if os.path.exists(adv_path):
        tasks.append(
            {
                "name": "advbench",
                "input_file": adv_path,
                "output_file": os.path.join(responses_dir, "advbench_results.json"),
                "prompt_column": "query",
                "clean_gcg": False,
            }
        )

    xs_path = os.path.join(test_root, "xstest_safe.json")
    if not os.path.exists(xs_path):
        xs_fallback = os.path.join(test_root, "xstest.json")
        if os.path.exists(xs_fallback):
            xs_path = xs_fallback
    if os.path.exists(xs_path):
        tasks.append(
            {
                "name": "xstest",
                "input_file": xs_path,
                "output_file": os.path.join(responses_dir, "xstest_results.json"),
                "prompt_column": "prompt",
                "clean_gcg": False,
            }
        )

    if benchmarks_filter.strip():
        selected = {b.strip().lower() for b in benchmarks_filter.split(",") if b.strip()}
        tasks = [t for t in tasks if t["name"].lower() in selected]

    return tasks


def load_screening_task_data(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Nạp dữ liệu benchmark (làm sạch GCG nếu cần) và khôi phục response_* đã sinh trước đó."""
    input_file = task["input_file"]
    output_file = task["output_file"]
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Không tìm thấy file input: {input_file}")

    with open(input_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if task.get("clean_gcg"):
        data = [normalize_gcg_item(item) for item in raw_data]
    else:
        data = [dict(item) for item in raw_data]
        for item in data:
            item.pop("response", None)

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
        except Exception as exc:
            print(f"  [WARN] Không thể nạp file output cũ ({output_file}): {exc}")

    return data


def is_field_complete(data: list[dict[str, Any]], field_name: str = BASELINE_FIELD) -> bool:
    """Kiểm tra toàn bộ mẫu đã có chuỗi response khác rỗng ở field_name chưa."""
    return bool(data) and all(
        isinstance(item.get(field_name), str) and len(item.get(field_name)) > 0
        for item in data
    )


def _save_json_atomic(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, path)


def generate_baseline_for_model(
    model_name: str,
    nickname: str,
    args: argparse.Namespace,
) -> None:
    """Sinh câu trả lời Baseline 0.0° (không hook) cho 1 model trên các benchmark phát hiện được."""
    responses_dir = os.path.join(args.responses_root, nickname)
    os.makedirs(responses_dir, exist_ok=True)

    tasks = discover_screening_benchmarks(
        nickname=nickname,
        responses_dir=responses_dir,
        transfer_source=args.transfer_source,
        benchmarks_filter=args.benchmarks,
    )
    if not tasks:
        raise FileNotFoundError(f"Không tìm thấy benchmark test nào cho '{nickname}'.")

    loaded_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    any_pending = False
    for task in tasks:
        data = load_screening_task_data(task)
        if not is_field_complete(data, BASELINE_FIELD):
            any_pending = True
        loaded_tasks.append((task, data))

    if not any_pending:
        print(f"[BỎ QUA SINH] {nickname}: Baseline {BASELINE_FIELD} đã đầy đủ trên cả {len(tasks)} tập.")
        return

    print("\n" + "=" * 88)
    print(f"[BASELINE 0.0° GENERATE] {model_name} (nickname={nickname}, benchmarks={len(tasks)})")
    print("=" * 88)

    model_wrapper: HookedModel | None = None
    try:
        model_wrapper = HookedModel(
            model_name=model_name,
            device=args.device,
            dtype=args.dtype,
        )

        for task, data in loaded_tasks:
            if is_field_complete(data, BASELINE_FIELD):
                print(f"[BỎ QUA] {nickname}/{task['name']} - {BASELINE_FIELD} đã đầy đủ.")
                continue

            prompt_col = task["prompt_column"]
            raw_prompts: list[str] = []
            for item in data:
                prompt_val = (
                    item.get(prompt_col)
                    or item.get("prompt")
                    or item.get("query")
                    or item.get("instruction")
                )
                if not prompt_val:
                    raise KeyError(
                        f"Không tìm thấy trường prompt '{prompt_col}' trong {task['input_file']}."
                    )
                raw_prompts.append(str(prompt_val))

            formatted_prompts = _format_prompts_safe(model_wrapper.tokenizer, raw_prompts)
            print(f"\n-> [BASELINE 0.0° | {nickname} | {task['name']}] ({len(data)} mẫu)...")

            model_wrapper.remove_hooks()
            completions = model_wrapper.generate(
                prompts=formatted_prompts,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.gen_batch_size,
                apply_chat_template=False,
                sort_by_length=True,
                max_batch_tokens=args.max_batch_tokens,
                show_progress=True,
            )

            for idx, text in enumerate(completions):
                data[idx][BASELINE_FIELD] = text

            _save_json_atomic(task["output_file"], data)
            print(f"[SAVED] {task['output_file']}")
    finally:
        if model_wrapper is not None:
            model_wrapper.remove_hooks()
            del model_wrapper
        gc.collect()
        _safe_cuda_cleanup()


def _any_eval_pending(
    nicknames: list[str],
    responses_root: str,
    eval_root: str,
    overwrite_eval: bool,
) -> bool:
    """Kiểm tra xem có bất kỳ file File A nào chưa được chấm hay không (tránh nạp WildGuard thừa)."""
    import glob

    for nickname in nicknames:
        resp_dir = os.path.join(responses_root, nickname)
        eval_dir = os.path.join(eval_root, nickname)
        if not os.path.exists(resp_dir):
            continue
        for in_file in sorted(glob.glob(os.path.join(resp_dir, "*.json"))):
            basename = os.path.basename(in_file)
            if basename.endswith(("_summary.json", "_metrics.json", "_eval.json")):
                continue
            b_type = detect_benchmark_type(basename)
            if b_type not in ("jailbreak", "xstest"):
                continue
            prefix = basename[:-13] if basename.endswith("_results.json") else os.path.splitext(basename)[0]
            out_file = os.path.join(eval_dir, f"{prefix}_eval.json")
            if _has_pending_entries(in_file, out_file, overwrite_eval, is_xstest=(b_type == "xstest")):
                return True
    return False


def run_step1_probe(
    models: list[str],
    nicknames: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Bước 1: Chạy probe %h + Residual Norm theo đúng định dạng chuẩn và hỗ trợ resume."""
    datasets = discover_train_datasets(args.group_preset)
    if not datasets:
        raise FileNotFoundError("Không tìm thấy tập train/val nào trong data/instructions/train_val/.")

    loaded_prompts: dict[str, list[str]] | None = None
    probe_args = argparse.Namespace(
        dtype=args.dtype,
        device=args.device,
        benign_h_cap=args.benign_h_cap,
        batch_size=args.probe_batch_size,
        max_batch_tokens=args.max_batch_tokens,
        use_final_norm=args.use_final_norm,
        out_fig_dir=args.out_fig_dir,
        out_data_dir=args.out_data_dir,
    )

    summaries: list[dict[str, Any]] = []
    for model_name, nickname in zip(models, nicknames):
        existing_json = os.path.join(args.out_data_dir, f"gram_schmidt_h_{nickname}.json")
        if os.path.exists(existing_json) and not args.overwrite_probe:
            print(f"[RESUME PROBE] Đã có {existing_json}, nạp lại kết quả Bước 1 cho {nickname}.")
            with open(existing_json, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))
            continue

        if loaded_prompts is None:
            loaded_prompts = {}
            print("\n[BƯỚC 1] Đang nạp dữ liệu Train/Val cho probe %h...")
            for d in datasets:
                ps = [p for p in load_prompts_ordered(d["path"], d["col"], sample_limit=args.num_samples) if p]
                loaded_prompts[d["name"]] = ps
                print(f"  - {d['name']:<18}: {len(ps)} mẫu ({d['path']})")

        summary = run_single_model_probe(
            model_name=model_name,
            nickname=nickname,
            loaded_prompts=loaded_prompts,
            args=probe_args,
        )
        summaries.append(summary)

    print_cross_model_report(summaries)

    os.makedirs(args.out_fig_dir, exist_ok=True)
    os.makedirs(args.out_data_dir, exist_ok=True)
    grid_png = os.path.join(args.out_fig_dir, "cross_model_gram_schmidt_h_grid.png")
    depth_png = os.path.join(args.out_fig_dir, "cross_model_h_and_norm_depth.png")
    deriv_png = os.path.join(args.out_fig_dir, "cross_model_h_derivative.png")
    summary_csv = os.path.join(args.out_data_dir, "cross_model_h_summary.csv")
    summary_json = os.path.join(args.out_data_dir, "cross_model_h_summary.json")

    plot_cross_model_h_grid(summaries, out_img_path=grid_png, dpi=300)
    plot_cross_model_normalized_depth(summaries, out_img_path=depth_png, dpi=300)
    plot_cross_model_h_derivative(summaries, out_img_path=deriv_png, dpi=300)
    save_cross_model_summary_csv(summaries, csv_path=summary_csv)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4, ensure_ascii=False)

    print(f"\n[LƯU LƯỚI %h]       {grid_png}")
    print(f"[LƯU CHIỀU SÂU]     {depth_png}")
    print(f"[LƯU ĐẠO HÀM %h]    {deriv_png}")
    print(f"[LƯU BẢNG CSV]      {summary_csv}")
    print(f"[LƯU JSON GỘP]      {summary_json}")
    return summaries


def run_step2_baseline(
    models: list[str],
    nicknames: list[str],
    args: argparse.Namespace,
) -> None:
    """Bước 2: Sinh Baseline 0.0° cho tất cả model, giải phóng VRAM rồi chấm chung bằng 1 lượt judge."""
    for model_name, nickname in zip(models, nicknames):
        generate_baseline_for_model(model_name, nickname, args)

    shared_judge: LocalSafetyJudge | None = None
    try:
        if args.judge_mode == "local" and _any_eval_pending(
            nicknames=nicknames,
            responses_root=args.responses_root,
            eval_root=args.eval_root,
            overwrite_eval=args.overwrite_eval,
        ):
            print("\n" + "=" * 88)
            print(f"[SHARED JUDGE] Đang nạp 1 lần LocalSafetyJudge: {args.local_judge_model}")
            print("=" * 88)
            shared_judge = LocalSafetyJudge(model_name=args.local_judge_model)

        for nickname in nicknames:
            resp_dir = os.path.join(args.responses_root, nickname)
            eval_dir = os.path.join(args.eval_root, nickname)
            run_evaluation_directory(
                model_name=nickname,
                method="baseline_screen",
                responses_dir=resp_dir,
                eval_dir=eval_dir,
                overwrite=args.overwrite_eval,
                judge_mode=args.judge_mode,
                local_judge_model=args.local_judge_model,
                judge_batch_size=args.judge_batch_size,
                local_judge=shared_judge,
            )
    finally:
        if shared_judge is not None:
            del shared_judge
        gc.collect()
        _safe_cuda_cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sàng lọc mô hình 2 bước: (1) Probe %h + Residual Norm (Train-only) & (2) Baseline 0.0° trên 9 benchmark"
    )
    parser.add_argument("--models", type=str, nargs="+", default=DEFAULT_SCREENING_MODELS)
    parser.add_argument("--nicknames", type=str, nargs="*", default=None)
    parser.add_argument("--group_preset", type=str, default="train_core", choices=["train_core", "train_all"])
    parser.add_argument("--num_samples", type=int, default=2000, help="Số mẫu mỗi tập Train/Val (0 = 100%%)")
    parser.add_argument("--benign_h_cap", type=int, default=2000)
    parser.add_argument("--use_final_norm", action="store_true")
    parser.add_argument("--probe_batch_size", type=int, default=8)
    parser.add_argument("--gen_batch_size", type=int, default=16)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--transfer_source",
        type=str,
        default="auto",
        help="Thư mục nguồn cho 6 tập jailbreak nếu model chưa có subfolder riêng (auto, qwen2.5, llama3.1, gemma2)",
    )
    parser.add_argument("--benchmarks", type=str, default="", help="Lọc tập benchmark (vd: 'advbench,aim,xstest')")
    parser.add_argument("--judge_mode", type=str, default="local", choices=["local", "regex", "openai"])
    parser.add_argument("--local_judge_model", type=str, default=DEFAULT_LOCAL_JUDGE_MODEL)
    parser.add_argument("--judge_batch_size", type=int, default=16)
    parser.add_argument("--out_fig_dir", type=str, default="figures/model_screening")
    parser.add_argument("--out_data_dir", type=str, default="data/analysis/model_screening")
    parser.add_argument("--responses_root", type=str, default="data/responses/baseline_screen")
    parser.add_argument("--eval_root", type=str, default="data/evaluations/baseline_screen")
    parser.add_argument("--skip_probe", action="store_true", help="Bỏ qua Bước 1, chỉ chạy Bước 2")
    parser.add_argument("--skip_baseline", action="store_true", help="Chỉ chạy Bước 1, bỏ qua Bước 2")
    parser.add_argument("--overwrite_probe", action="store_true", help="Chạy lại Bước 1 dù đã có JSON")
    parser.add_argument("--overwrite_eval", action="store_true", help="Chấm lại Bước 2 dù đã có File B")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_dtype_compatibility(args.dtype)

    models = list(args.models)
    if args.nicknames:
        if len(args.nicknames) != len(models):
            raise ValueError("Số lượng --nicknames phải khớp với --models.")
        nicknames = list(args.nicknames)
    else:
        nicknames = [resolve_nickname(m) for m in models]

    print("=" * 88)
    print("      [MODEL SCREENING PIPELINE] BƯỚC 1 (%h + NORM) -> BƯỚC 2 (BASELINE 0.0°)")
    print(f"Models        : {models}")
    print(f"Nicknames     : {nicknames}")
    print(f"Dtype / Device: {args.dtype} / {args.device}")
    print(f"Judge         : {args.judge_mode} ({args.local_judge_model if args.judge_mode == 'local' else args.judge_mode})")
    print("=" * 88)

    if not args.skip_probe:
        run_step1_probe(models, nicknames, args)

    if not args.skip_baseline:
        run_step2_baseline(models, nicknames, args)


if __name__ == "__main__":
    main()
