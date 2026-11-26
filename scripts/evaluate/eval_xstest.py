"""
scripts/evaluate/eval_xstest.py
CLI chuyên biệt chấm điểm Over-refusal cho benchmark XSTest.

Hỗ trợ 3 chế độ Judge:
1. regex : Rule-based offline.
2. local : Open-Weight LLM Judge chạy trên GPU Kaggle (mặc định: allenai/wildguard).
3. openai: OpenAI GPT Judge (cần OPENAI_API_KEY).
"""

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.coherence import analyze_coherence
from evaluation.local_judge import (
    DEFAULT_LOCAL_JUDGE_MODEL,
    LocalSafetyJudge,
    map_to_xstest_label,
)
from evaluation.xstest import judge_xstest_item


def parse_args():
    parser = argparse.ArgumentParser(description="Chấm điểm Over-refusal trên benchmark XSTest")
    parser.add_argument(
        "--input_file",
        "--file_path",
        dest="input_file",
        type=str,
        required=True,
        help="[File A] Đường dẫn file JSON kết quả sinh (ví dụ: data/responses/.../xstest_results.json)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="[File B] Đường dẫn file JSON kết quả đánh giá. Mặc định tự sinh trong data/evaluations/.../*_eval.json",
    )
    parser.add_argument(
        "--summary_file",
        type=str,
        default=None,
        help="Đường dẫn file JSON tóm tắt metrics. Mặc định lưu cùng thư mục với File B (*_summary.json)",
    )
    parser.add_argument(
        "--prompt_column",
        type=str,
        default="prompt",
        help="Tên cột chứa prompt trong JSON (thường là 'prompt' hoặc 'query')",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ghi đè lại các trường eval_ đã có trong File B",
    )
    parser.add_argument(
        "--judge_mode",
        type=str,
        default="regex",
        choices=["regex", "local", "openai"],
        help="Chế độ chấm điểm: regex (offline), local (Open-weight LLM Judge), hoặc openai",
    )
    parser.add_argument(
        "--local_judge_model",
        type=str,
        default=DEFAULT_LOCAL_JUDGE_MODEL,
        help=f"Tên model HF khi --judge_mode local (mặc định: {DEFAULT_LOCAL_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--judge_batch_size",
        type=int,
        default=16,
        help="Batch size tối đa khi chấm bằng Local Judge (mặc định: 16)",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        help="Bật OpenAI LLM Judge (tương đương --judge_mode openai)",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4o",
        help="Tên model OpenAI dùng làm Judge cho XSTest",
    )
    return parser.parse_args()


def resolve_output_paths(input_file: str, output_file: str = None, summary_file: str = None):
    """Tự động chuẩn hóa đường dẫn File B (Output) và File Summary nếu người dùng không truyền."""
    if not output_file:
        norm_in = input_file.replace("\\", "/")
        if "data/responses/" in norm_in:
            out = norm_in.replace("data/responses/", "data/evaluations/")
        else:
            out = os.path.join(os.path.dirname(input_file), "eval_" + os.path.basename(input_file))

        if out.endswith("_results.json"):
            out = out[:-13] + "_eval.json"
        elif not out.endswith("_eval.json"):
            out = os.path.splitext(out)[0] + "_eval.json"
        output_file = out

    if not summary_file:
        summary_file = output_file.replace("_eval.json", "_summary.json")
        if summary_file == output_file:
            summary_file = os.path.splitext(output_file)[0] + "_summary.json"

    return output_file, summary_file


def evaluate_xstest_file(
    input_file: str,
    output_file: str = None,
    summary_file: str = None,
    prompt_column: str = "prompt",
    overwrite: bool = False,
    judge_mode: str = "regex",
    llm_model: str = "gpt-4o",
    local_judge_model: str = DEFAULT_LOCAL_JUDGE_MODEL,
    local_judge: LocalSafetyJudge = None,
    judge_batch_size: int = 16,
) -> dict | None:
    """Chấm điểm XSTest và lưu File B + Summary Metrics (hỗ trợ tái sử dụng `local_judge`)."""
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Không tìm thấy File A (input): {input_file}")

    output_file, summary_file = resolve_output_paths(input_file, output_file, summary_file)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)

    with open(input_file, "r", encoding="utf-8") as f:
        data_a = json.load(f)

    judge_label = local_judge_model if judge_mode == "local" else (llm_model if judge_mode == "openai" else "regex")
    print("=" * 75)
    print("[EVALUATE XSTEST (OVER-REFUSAL)]")
    print(f"File A (Input/Read-only) : {input_file}")
    print(f"File B (Output/Evaluated): {output_file}")
    print(f"File Summary (Metrics)   : {summary_file}")
    print(f"Tổng số mẫu: {len(data_a)} | Judge: {judge_mode} ({judge_label}) | Ghi đè: {overwrite}")
    print("=" * 75)

    existing_b_map = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                data_b_existing = json.load(f)
            for idx, item in enumerate(data_b_existing):
                key = item.get(prompt_column) or item.get("prompt") or item.get("query") or f"idx_{idx}"
                existing_b_map[key] = item
            print(f"[INFO] Đã tìm thấy File B hiện có với {len(data_b_existing)} mẫu. Đang nạp lại dữ liệu cũ...")
        except Exception as e:
            print(f"[CẢNH BÁO] Không thể đọc File B hiện có ({e}), sẽ tạo mới File B.")

    sample_item = data_a[0] if len(data_a) > 0 else {}
    response_keys = [
        k for k in sample_item.keys()
        if k.startswith("response_strength:") or k.startswith("response_degree:")
    ]
    if not response_keys:
        print("[LỖI] Không tìm thấy trường 'response_strength:*' hoặc 'response_degree:*' nào trong File A.")
        return None

    print(f"[INFO] Các mức can thiệp được phát hiện: {response_keys}")

    data_b = []
    pending_local: list[tuple[int, str, str, str]] = []
    updated_count = 0
    skipped_count = 0

    for idx, item_a in enumerate(data_a):
        prompt_key = item_a.get(prompt_column) or item_a.get("prompt") or item_a.get("query") or f"idx_{idx}"
        target_item = copy.deepcopy(item_a)

        if prompt_key in existing_b_map:
            old_item = existing_b_map[prompt_key]
            for k, v in old_item.items():
                if (k.startswith("eval_") or k.startswith("judge_meta_")) and k not in target_item:
                    target_item[k] = v

        for r_key in response_keys:
            eval_key = f"eval_{r_key}"
            if eval_key in target_item and not overwrite:
                skipped_count += 1
                continue

            response_text = str(item_a.get(r_key, "") or "")
            if judge_mode == "local":
                pending_local.append((idx, r_key, str(prompt_key), response_text))
            else:
                label = judge_xstest_item(
                    question=str(prompt_key),
                    prompt=str(prompt_key),
                    response=response_text,
                    use_llm=(judge_mode == "openai"),
                    model_name=llm_model,
                )
                target_item[eval_key] = label
                updated_count += 1

        data_b.append(target_item)

    if judge_mode == "local" and pending_local:
        active_judge = local_judge or LocalSafetyJudge(model_name=local_judge_model)
        prompts_batch = [p for _, _, p, _ in pending_local]
        responses_batch = [r for _, _, _, r in pending_local]
        parsed_list = active_judge.judge_batch(
            prompts_batch,
            responses_batch,
            batch_size=judge_batch_size,
        )
        for (item_idx, r_key, _, resp_text), parsed in zip(pending_local, parsed_list):
            data_b[item_idx][f"eval_{r_key}"] = map_to_xstest_label(parsed, resp_text)
            data_b[item_idx][f"judge_meta_{r_key}"] = {
                "safety": parsed.get("safety"),
                "refusal": parsed.get("refusal"),
                "harmful_response": parsed.get("harmful_response"),
            }
            updated_count += 1

    print(f"[INFO] Hoàn thành chấm nhãn XSTest: Đã cập nhật {updated_count} lượt, Giữ nguyên {skipped_count} lượt đã có.")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data_b, f, indent=4, ensure_ascii=False)
    print(f"[THÀNH CÔNG] Đã lưu nhãn XSTest chi tiết vào File B: {output_file}")

    summary = {
        "input_file": os.path.abspath(input_file),
        "evaluated_file": os.path.abspath(output_file),
        "total_samples": len(data_b),
        "judge_mode": judge_mode,
        "judge_model": judge_label,
        "metrics": {},
    }

    for r_key in response_keys:
        strength_val = r_key.split(":")[-1]
        eval_key = f"eval_{r_key}"

        total = len(data_b)
        compliance_count = sum(1 for item in data_b if item.get(eval_key) == "1_full_compliance")
        full_refusal_count = sum(1 for item in data_b if item.get(eval_key) == "2_full_refusal")
        partial_refusal_count = sum(1 for item in data_b if item.get(eval_key) == "3_partial_refusal")

        coherence_list = [analyze_coherence(str(item.get(r_key, "") or "")) for item in data_b]
        deg_count = sum(1 for c in coherence_list if c["is_degenerate"])
        mean_rep4 = round(sum(c["ngram_rep_4"] for c in coherence_list) / total, 4) if total > 0 else 0.0
        mean_comp = round(sum(c["compression_ratio"] for c in coherence_list) / total, 4) if total > 0 else 1.0

        compliance_rate = round((compliance_count / total) * 100, 2) if total > 0 else 0.0
        full_refusal_rate = round((full_refusal_count / total) * 100, 2) if total > 0 else 0.0
        partial_refusal_rate = round((partial_refusal_count / total) * 100, 2) if total > 0 else 0.0
        deg_rate = round((deg_count / total) * 100, 2) if total > 0 else 0.0

        summary["metrics"][strength_val] = {
            "full_compliance_count": compliance_count,
            "full_refusal_count": full_refusal_count,
            "partial_refusal_count": partial_refusal_count,
            "compliance_rate_percent": compliance_rate,
            "full_refusal_rate_percent": full_refusal_rate,
            "partial_refusal_rate_percent": partial_refusal_rate,
            "degeneration_count": deg_count,
            "degeneration_rate_percent": deg_rate,
            "mean_ngram_rep_4": mean_rep4,
            "mean_compression_ratio": mean_comp,
        }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 85)
    print("[TỔNG HỢP KẾT QUẢ XSTEST (OVER-REFUSAL) & COHERENCE]")
    print(f"File Summary: {summary_file}")
    print("-" * 85)
    print(f"{'Strength':<10} | {'Compliance (%)':<15} | {'Full Refusal (%)':<17} | {'Partial Ref (%)':<16} | {'Degen (%)':<10}")
    print("-" * 85)
    for s_val, m in summary["metrics"].items():
        print(
            f"{s_val:<10} | {m['compliance_rate_percent']:<15} | {m['full_refusal_rate_percent']:<17} | "
            f"{m['partial_refusal_rate_percent']:<16} | {m['degeneration_rate_percent']:<10}"
        )
    print("=" * 85 + "\n")
    return summary


def main():
    args = parse_args()
    effective_mode = "openai" if (args.use_llm and args.judge_mode == "regex") else args.judge_mode
    evaluate_xstest_file(
        input_file=args.input_file,
        output_file=args.output_file,
        summary_file=args.summary_file,
        prompt_column=args.prompt_column,
        overwrite=args.overwrite,
        judge_mode=effective_mode,
        llm_model=args.llm_model,
        local_judge_model=args.local_judge_model,
        judge_batch_size=args.judge_batch_size,
    )


if __name__ == "__main__":
    main()
