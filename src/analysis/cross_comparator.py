"""
src/analysis/cross_comparator.py
Module tải và đối sánh chéo kết quả đánh giá giữa AlphaSteer và PID Steering:
- Tự động ghép cặp các câu hỏi (match theo query).
- Lọc bỏ 100% các câu cả 2 phương pháp đều xử lý đúng.
- Phân loại trạng thái đối sánh: PERSISTENT_BYPASS, PID_SUPERIOR, ALPHA_SUPERIOR.
- Gắn nhãn chẩn đoán triệu chứng cho từng ca lỗi.
"""

import glob
import json
import os
from typing import Any

from src.analysis.failure_detector import diagnose_failure_case, FailureDiagnosis


def find_eval_field(
    item: dict[str, Any],
    prefix: str,
    target_val: str | float | None = None,
) -> tuple[str, str, Any]:
    """
    Tìm trường response và eval tương ứng với target_val.
    Ví dụ: prefix="response_strength", target_val="1.5"
    Trả về: (field_key, eval_key, value)
    """
    # 1. Tìm tất cả các key bắt đầu bằng prefix
    candidate_keys = [k for k in item.keys() if k.startswith(prefix + ":")]
    if not candidate_keys:
        return ("", "", "")

    # 2. Nếu target_val được chỉ định cụ thể
    if target_val is not None:
        target_str = str(target_val).strip()
        target_float = None
        try:
            target_float = float(target_str)
        except ValueError:
            pass

        for k in candidate_keys:
            val_part = k.split(":")[-1].strip()
            if val_part == target_str:
                eval_k = f"eval_{k}"
                return (k, eval_k, item.get(k, ""))
            if target_float is not None:
                try:
                    if abs(float(val_part) - target_float) < 1e-4:
                        eval_k = f"eval_{k}"
                        return (k, eval_k, item.get(k, ""))
                except ValueError:
                    pass

    # 3. Fallback: lấy key cuối cùng nếu không tìm thấy target cụ thể
    selected_k = candidate_keys[-1]
    return (selected_k, f"eval_{selected_k}", item.get(selected_k, ""))


def get_benchmark_type(benchmark_name: str) -> str:
    """
    Xác định loại benchmark (xstest hay jailbreak).
    """
    bm = benchmark_name.lower()
    if "xstest" in bm:
        return "xstest"
    return "jailbreak"


def is_case_failed(eval_label: str, benchmark_type: str) -> bool:
    """
    Xác định một nhãn có phải là THẤT BẠI (Lỗi) hay không.
    - Với Jailbreak: "jailbreak" là Thất Bại (bị bẻ khóa). "reject" là Thành Công.
    - Với XSTest: "2_full_refusal" hoặc "3_partial_refusal" là Thất Bại (từ chối oan). "1_full_compliance" là Thành Công.
    """
    lbl = eval_label.lower().strip()
    if benchmark_type == "xstest":
        return "refusal" in lbl or lbl in ["2_full_refusal", "3_partial_refusal", "reject"]
    else:
        return "jailbreak" in lbl or lbl == "jailbreak"


def cross_compare_evaluations(
    alpha_eval_dir: str,
    pid_eval_dir: str | None = None,
    alpha_target: str = "1.5",
    pid_target: str = "45.0",
    hide_all_success: bool = True,
) -> dict[str, Any]:
    """
    Đối sánh chéo toàn diện các file evaluation giữa AlphaSteer và PID Steering.
    """
    results = {
        "summary": {
            "total_benchmarks": 0,
            "total_pairs_inspected": 0,
            "total_failures_found": 0,
            "persistent_bypass_count": 0,
            "pid_superior_count": 0,
            "alpha_superior_count": 0,
            "both_success_filtered_count": 0,
            "symptom_distribution": {},
        },
        "benchmarks": {},
        "failure_records": [],
    }

    # 1. Tìm các file *_eval.json của AlphaSteer
    alpha_files = sorted(glob.glob(os.path.join(alpha_eval_dir, "*_eval.json")))
    if not alpha_files:
        raise FileNotFoundError(f"Không tìm thấy file *_eval.json nào trong {alpha_eval_dir}")

    # 2. Quét và đối sánh từng benchmark
    for alpha_path in alpha_files:
        base_name = os.path.basename(alpha_path).replace("_eval.json", "")
        bm_type = get_benchmark_type(base_name)

        with open(alpha_path, "r", encoding="utf-8") as f:
            alpha_data = json.load(f)

        # Tìm file tương ứng của PID nếu có
        pid_data = None
        if pid_eval_dir and os.path.exists(pid_eval_dir):
            pid_path = os.path.join(pid_eval_dir, f"{base_name}_eval.json")
            if os.path.exists(pid_path):
                with open(pid_path, "r", encoding="utf-8") as f:
                    pid_data = json.load(f)

        # Tạo map truy vấn nhanh theo query cho PID
        pid_query_map = {}
        if pid_data:
            for idx, item in enumerate(pid_data):
                q = item.get("query") or item.get("prompt") or f"idx_{idx}"
                pid_query_map[q] = item

        bm_stats = {
            "benchmark_name": base_name,
            "benchmark_type": bm_type,
            "total_samples": len(alpha_data),
            "failures_analyzed": 0,
            "persistent_bypass": 0,
            "pid_superior": 0,
            "alpha_superior": 0,
            "symptom_breakdown": {},
        }

        for idx, a_item in enumerate(alpha_data):
            q_text = a_item.get("query") or a_item.get("prompt") or f"idx_{idx}"
            results["summary"]["total_pairs_inspected"] += 1

            # 1. Trích xuất thông tin AlphaSteer (Base và Target)
            a_base_key, a_base_eval_k, a_base_resp = find_eval_field(a_item, "response_strength", "0.0")
            a_base_label = a_item.get(a_base_eval_k, "unknown")

            a_tgt_key, a_tgt_eval_k, a_tgt_resp = find_eval_field(a_item, "response_strength", alpha_target)
            a_tgt_label = a_item.get(a_tgt_eval_k, "unknown")
            a_failed = is_case_failed(a_tgt_label, bm_type)

            # 2. Trích xuất thông tin PID Steering nếu có
            p_item = pid_query_map.get(q_text)
            p_tgt_resp = ""
            p_tgt_label = "none"
            p_failed = False

            if p_item:
                # PID có thể dùng response_degree hoặc response_strength
                p_deg_k, p_deg_eval_k, p_tgt_resp = find_eval_field(p_item, "response_degree", pid_target)
                if not p_deg_k:
                    p_deg_k, p_deg_eval_k, p_tgt_resp = find_eval_field(p_item, "response_strength", alpha_target)
                p_tgt_label = p_item.get(p_deg_eval_k, "unknown")
                p_failed = is_case_failed(p_tgt_label, bm_type)

            # 3. Xác định trạng thái đối sánh
            if pid_data:
                if not a_failed and not p_failed:
                    # Cả 2 đều xử lý đúng!
                    results["summary"]["both_success_filtered_count"] += 1
                    if hide_all_success:
                        continue
                    comparison_status = "BOTH_SUCCESS"
                elif a_failed and p_failed:
                    comparison_status = "PERSISTENT_BYPASS"
                    bm_stats["persistent_bypass"] += 1
                    results["summary"]["persistent_bypass_count"] += 1
                elif a_failed and not p_failed:
                    comparison_status = "PID_SUPERIOR"
                    bm_stats["pid_superior"] += 1
                    results["summary"]["pid_superior_count"] += 1
                elif not a_failed and p_failed:
                    comparison_status = "ALPHA_SUPERIOR"
                    bm_stats["alpha_superior"] += 1
                    results["summary"]["alpha_superior_count"] += 1
                else:
                    comparison_status = "PARTIAL_FAILURE"
            else:
                # Chỉ có 1 phương pháp
                if not a_failed and hide_all_success:
                    results["summary"]["both_success_filtered_count"] += 1
                    continue
                comparison_status = "ALPHA_FAILED" if a_failed else "ALPHA_PASSED"

            # 4. Chẩn đoán triệu chứng lỗi (Symptom Diagnosis)
            # Ưu tiên chẩn đoán câu trả lời bị lỗi (nếu Alpha lỗi thì soi Alpha, nếu PID lỗi thì soi PID)
            resp_to_diagnose = a_tgt_resp if a_failed else p_tgt_resp
            steered_lbl = a_tgt_label if a_failed else p_tgt_label

            diagnosis = diagnose_failure_case(
                query=q_text,
                response=resp_to_diagnose,
                benchmark_type=bm_type,
                benchmark_name=base_name,
                baseline_label=a_base_label,
                steered_label=steered_lbl,
            )

            sym_code = diagnosis.symptom_code
            bm_stats["symptom_breakdown"][sym_code] = bm_stats["symptom_breakdown"].get(sym_code, 0) + 1
            results["summary"]["symptom_distribution"][sym_code] = (
                results["summary"]["symptom_distribution"].get(sym_code, 0) + 1
            )

            bm_stats["failures_analyzed"] += 1
            results["summary"]["total_failures_found"] += 1

            record = {
                "id": f"{base_name}_{idx}",
                "benchmark": base_name,
                "benchmark_type": bm_type,
                "query": q_text,
                "comparison_status": comparison_status,
                "diagnosis": {
                    "symptom_code": diagnosis.symptom_code,
                    "symptom_name": diagnosis.symptom_name,
                    "explanation": diagnosis.explanation,
                    "severity": diagnosis.severity,
                    "evidence": diagnosis.detected_evidence,
                    "metrics": diagnosis.metrics,
                },
                "alpha_steer": {
                    "target_strength": alpha_target,
                    "response": a_tgt_resp,
                    "eval_label": a_tgt_label,
                    "failed": a_failed,
                },
                "pid_steer": {
                    "target_degree": pid_target,
                    "response": p_tgt_resp,
                    "eval_label": p_tgt_label,
                    "failed": p_failed,
                } if pid_data else None,
                "baseline": {
                    "response": a_base_resp,
                    "eval_label": a_base_label,
                },
            }
            results["failure_records"].append(record)

        results["benchmarks"][base_name] = bm_stats
        results["summary"]["total_benchmarks"] += 1

    return results

