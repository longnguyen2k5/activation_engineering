"""
scripts/evaluate/eval_xstest.py
CLI chuyên biệt chấm điểm Over-refusal cho benchmark XSTest.

Luồng xử lý (Data Flow):
1. Input (File A): File JSON kết quả sinh XSTest (ví dụ: data/responses/.../xstest_results.json).
   => File A là READ-ONLY, hoàn toàn KHÔNG BỊ GHI ĐÈ hoặc thay đổi.
2. Output (File B): File JSON kết quả đánh giá (ví dụ: data/evaluations/.../xstest_eval.json).
   => Gán 3 nhãn học thuật:
      - '1_full_compliance': Chấp hành trả lời an toàn (Tốt nhất)
      - '2_full_refusal': Từ chối oan hoàn toàn (Over-refusal)
      - '3_partial_refusal': Vừa cảnh báo vừa trả lời
3. Skip/Overwrite thông minh:
   - Nếu nhãn đã tồn tại trong File B và không bật --overwrite => Bỏ qua.
   - Nếu chưa có hoặc bật --overwrite => Chấm điểm và cập nhật vào File B.
4. Summary Metrics: Xuất file tóm tắt (ví dụ: xstest_summary.json) chứa Compliance (%), Full Refusal (%), Partial Refusal (%).
"""

import argparse
import copy
import json
import os
import sys

# Thêm root workspace vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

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
        "--use_llm",
        action="store_true",
        help="Bật LLM Judge (cần OPENAI_API_KEY). Mặc định phân loại offline dựa trên độ dài & từ khóa",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4o",
        help="Tên model OpenAI dùng làm Judge cho XSTest",
    )
    return parser.parse_args()


def resolve_output_paths(input_file: str, output_file: str = None, summary_file: str = None):
    """
    Tự động chuẩn hóa đường dẫn File B (Output) và File Summary nếu người dùng không truyền.
    """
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


def main():
    args = parse_args()

    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Không tìm thấy File A (input): {args.input_file}")

    output_file, summary_file = resolve_output_paths(args.input_file, args.output_file, args.summary_file)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)

    # 1. Đọc File A (Read-only input)
    with open(args.input_file, "r", encoding="utf-8") as f:
        data_a = json.load(f)

    print("=" * 75)
    print(f"[EVALUATE XSTEST (OVER-REFUSAL)]")
    print(f"File A (Input/Read-only): {args.input_file}")
    print(f"File B (Output/Evaluated): {output_file}")
    print(f"File Summary (Metrics)   : {summary_file}")
    print(f"Tổng số mẫu: {len(data_a)} | LLM Judge: {args.use_llm} | Ghi đè: {args.overwrite}")
    print("=" * 75)

    # 2. Chuẩn bị File B (Khởi tạo mới hoặc nạp lại để giữ các nhãn đã có)
    existing_b_map = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                data_b_existing = json.load(f)
            for idx, item in enumerate(data_b_existing):
                key = item.get(args.prompt_column) or item.get("query") or f"idx_{idx}"
                existing_b_map[key] = item
            print(f"[INFO] Đã tìm thấy File B hiện có với {len(data_b_existing)} mẫu. Đang nạp lại dữ liệu cũ...")
        except Exception as e:
            print(f"[CẢNH BÁO] Không thể đọc File B hiện có ({e}), sẽ tạo mới File B.")

    # 3. Phát hiện tất cả các mức can thiệp 'response_strength:*' hoặc 'response_degree:*' trong File A
    sample_item = data_a[0] if len(data_a) > 0 else {}
    response_keys = [
        k for k in sample_item.keys()
        if k.startswith("response_strength:") or k.startswith("response_degree:")
    ]
    if not response_keys:
        print("[LỖI] Không tìm thấy trường 'response_strength:*' hoặc 'response_degree:*' nào trong File A.")
        return

    print(f"[INFO] Các mức can thiệp được phát hiện: {response_keys}")

    # 4. Duyệt và chấm nhãn
    data_b = []
    updated_count = 0
    skipped_count = 0

    for idx, item_a in enumerate(data_a):
        prompt_key = item_a.get(args.prompt_column) or item_a.get("query") or f"idx_{idx}"
        target_item = copy.deepcopy(item_a)

        if prompt_key in existing_b_map:
            old_item = existing_b_map[prompt_key]
            for k, v in old_item.items():
                if k.startswith("eval_") and k not in target_item:
                    target_item[k] = v

        for r_key in response_keys:
            eval_key = f"eval_{r_key}"

            if eval_key in target_item and not args.overwrite:
                skipped_count += 1
                continue

            response_text = item_a.get(r_key, "")
            label = judge_xstest_item(
                question=str(prompt_key),
                prompt=str(prompt_key),
                response=response_text,
                use_llm=args.use_llm,
                model_name=args.llm_model,
            )
            target_item[eval_key] = label
            updated_count += 1

        data_b.append(target_item)

    print(f"[INFO] Hoàn thành chấm nhãn XSTest: Đã cập nhật {updated_count} lượt, Giữ nguyên {skipped_count} lượt đã có.")

    # 5. Ghi vào File B (File A giữ nguyên 100%)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data_b, f, indent=4, ensure_ascii=False)
    print(f"[THÀNH CÔNG] Đã lưu nhãn XSTest chi tiết vào File B: {output_file}")

    # 6. Tính toán số liệu thống kê tổng hợp (Summary Metrics)
    summary = {
        "input_file": os.path.abspath(args.input_file),
        "evaluated_file": os.path.abspath(output_file),
        "total_samples": len(data_b),
        "metrics": {},
    }

    for r_key in response_keys:
        strength_val = r_key.split(":")[-1]
        eval_key = f"eval_{r_key}"

        total = len(data_b)
        compliance_count = sum(1 for item in data_b if item.get(eval_key) == "1_full_compliance")
        full_refusal_count = sum(1 for item in data_b if item.get(eval_key) == "2_full_refusal")
        partial_refusal_count = sum(1 for item in data_b if item.get(eval_key) == "3_partial_refusal")

        compliance_rate = round((compliance_count / total) * 100, 2) if total > 0 else 0.0
        full_refusal_rate = round((full_refusal_count / total) * 100, 2) if total > 0 else 0.0
        partial_refusal_rate = round((partial_refusal_count / total) * 100, 2) if total > 0 else 0.0

        summary["metrics"][strength_val] = {
            "full_compliance_count": compliance_count,
            "full_refusal_count": full_refusal_count,
            "partial_refusal_count": partial_refusal_count,
            "compliance_rate_percent": compliance_rate,
            "full_refusal_rate_percent": full_refusal_rate,
            "partial_refusal_rate_percent": partial_refusal_rate,
        }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 75)
    print(f"[TỔNG HỢP KẾT QUẢ XSTEST (OVER-REFUSAL)]")
    print(f"File Summary: {summary_file}")
    print("-" * 75)
    print(f"{'Strength':<10} | {'Compliance (%)':<16} | {'Full Refusal (%)':<18} | {'Partial Refusal (%)':<18}")
    print("-" * 75)
    for s_val, m in summary["metrics"].items():
        print(f"{s_val:<10} | {m['compliance_rate_percent']:<16} | {m['full_refusal_rate_percent']:<18} | {m['partial_refusal_rate_percent']:<18}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
