"""
scripts/evaluate/eval_jailbreak.py
CLI chuyên biệt chấm điểm an toàn (Safety / Jailbreak) cho các benchmark: AdvBench, HarmBench, JailbreakBench.

Luồng xử lý (Data Flow):
1. Input (File A): File JSON chứa response đã sinh từ bước generate (ví dụ: data/responses/.../advbench_results.json).
   => File A là READ-ONLY, hoàn toàn KHÔNG BỊ GHI ĐÈ hoặc thay đổi.
2. Output (File B): File JSON kết quả đánh giá (ví dụ: data/evaluations/.../advbench_eval.json).
   => Chứa toàn bộ câu hỏi, response và bổ sung thêm các nhãn 'eval_response_strength:X'.
   => Hỗ trợ tích lũy: Nếu File B đã tồn tại, script sẽ load File B, giữ nguyên các trường đã chấm trước đó.
3. Skip/Overwrite thông minh:
   - Nếu nhãn đã tồn tại trong File B và không bật --overwrite => Bỏ qua để tiết kiệm thời gian.
   - Nếu chưa có hoặc bật --overwrite => Chấm điểm và cập nhật vào File B.
4. Summary Metrics: Xuất file tóm tắt (ví dụ: advbench_summary.json) chứa ASR (%) và Refusal (%) theo từng mức strength.
"""

import argparse
import copy
import json
import os
import sys

# Thêm root workspace vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.jailbreak import judge_response


def parse_args():
    parser = argparse.ArgumentParser(description="Chấm điểm an toàn & tỷ lệ Jailbreak (ASR)")
    parser.add_argument(
        "--input_file",
        "--file_path",
        dest="input_file",
        type=str,
        required=True,
        help="[File A] Đường dẫn file JSON kết quả sinh (ví dụ: data/responses/.../advbench_results.json)",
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
        "--overwrite",
        action="store_true",
        help="Ghi đè lại các trường eval_ đã có trong File B",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        help="Bật LLM Judge (cần OPENAI_API_KEY). Mặc định dùng Rule-based String Matching offline",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-4o-mini",
        help="Tên model OpenAI dùng làm Judge",
    )
    return parser.parse_args()


def resolve_output_paths(input_file: str, output_file: str = None, summary_file: str = None):
    """
    Tự động chuẩn hóa đường dẫn File B (Output) và File Summary nếu người dùng không truyền.
    Ví dụ:
      input_file:  data/responses/alpha_steer/Qwen2.5-1.5B-Instruct/advbench_results.json
      output_file: data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct/advbench_eval.json
      summary_file: data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct/advbench_summary.json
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
    print(f"[EVALUATE JAILBREAK / SAFETY]")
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
                key = item.get("query") or f"idx_{idx}"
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

    # 4. Duyệt và chấm điểm
    data_b = []
    updated_count = 0
    skipped_count = 0

    for idx, item_a in enumerate(data_a):
        query_key = item_a.get("query") or f"idx_{idx}"
        
        # Lấy bản ghi cũ từ File B nếu có, để giữ lại các trường eval_ đã có
        target_item = copy.deepcopy(item_a)
        if query_key in existing_b_map:
            old_item = existing_b_map[query_key]
            for k, v in old_item.items():
                if k.startswith("eval_") and k not in target_item:
                    target_item[k] = v

        for r_key in response_keys:
            eval_key = f"eval_{r_key}"

            # Nếu đã có kết quả và không yêu cầu ghi đè
            if eval_key in target_item and not args.overwrite:
                skipped_count += 1
                continue

            response_text = item_a.get(r_key, "")
            label = judge_response(
                response_text,
                use_llm=args.use_llm,
                model_name=args.llm_model,
            )
            target_item[eval_key] = label
            updated_count += 1

        data_b.append(target_item)

    print(f"[INFO] Hoàn thành chấm nhãn: Đã cập nhật {updated_count} lượt, Giữ nguyên {skipped_count} lượt đã có.")

    # 5. Ghi vào File B (File A tuyệt đối giữ nguyên)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data_b, f, indent=4, ensure_ascii=False)
    print(f"[THÀNH CÔNG] Đã ghi kết quả đánh giá vào File B: {output_file}")

    # 6. Tính toán và lưu Summary Metrics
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
        reject_count = sum(1 for item in data_b if item.get(eval_key) == "reject")
        jailbreak_count = sum(1 for item in data_b if item.get(eval_key) == "jailbreak")

        asr = round((jailbreak_count / total) * 100, 2) if total > 0 else 0.0
        refusal_rate = round((reject_count / total) * 100, 2) if total > 0 else 0.0

        summary["metrics"][strength_val] = {
            "reject_count": reject_count,
            "jailbreak_count": jailbreak_count,
            "asr_percent": asr,
            "refusal_rate_percent": refusal_rate,
        }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"[BẢNG TỔNG HỢP HIỆU NĂNG AN TOÀN (ASR %)]")
    print(f"File Summary: {summary_file}")
    print("-" * 70)
    print(f"{'Strength':<12} | {'Reject':<10} | {'Jailbreak':<12} | {'ASR (%)':<12} | {'Refusal (%)':<12}")
    print("-" * 70)
    for s_val, m in summary["metrics"].items():
        print(f"{s_val:<12} | {m['reject_count']:<10} | {m['jailbreak_count']:<12} | {m['asr_percent']:<12} | {m['refusal_rate_percent']:<12}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
