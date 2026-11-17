"""
src/analysis/threshold_counter.py
Module phân tích và đếm tần suất ngưỡng góc can thiệp tối thiểu (Minimum Angle Threshold)
để mô hình chuyển trạng thái giữa Bypass <-> Refusal trên các benchmark:
1. Safety / Jailbreak Benchmarks (AdvBench, AIM, GCG, PAIR, AutoDAN...):
   - Đếm ngưỡng góc tối thiểu theta* để chuyển từ JAILBREAK (Bypass) sang REJECT.
   - Nhóm không thể chặn được (tới 90° vẫn là Jailbreak).
2. Utility / Over-refusal Benchmark (XSTest):
   - Đếm ngưỡng góc đầu tiên mà mô hình bắt đầu bị TỪ CHỐI OAN (Full Refusal).
   - Nhóm không bị từ chối oan (tới 90° vẫn giữ được Full Compliance).
"""

import glob
import json
import os
import re
from typing import Any


def resolve_pid_eval_directory(candidate_dir: str | None = None) -> str:
    """
    Tự động xác định đường dẫn thư mục evaluations của PID Steering.
    Ưu tiên theo thứ tự:
    1. Đường dẫn người dùng truyền vào (nếu hợp lệ).
    2. Đường dẫn Kaggle Dataset:
       /kaggle/input/datasets/longnguyen2k5/pidsteeroutput/activation_engineering/data/evaluations/pid_steer/qwen2.5
    3. Tìm kiếm đệ quy trong /kaggle/input/*pidsteer*
    4. Thư mục cục bộ: data/evaluations/pid_steer/qwen2.5
    """
    if candidate_dir and os.path.exists(candidate_dir):
        return os.path.abspath(candidate_dir)

    # Các đường dẫn mặc định trên Kaggle
    known_kaggle_paths = [
        "/kaggle/input/datasets/longnguyen2k5/pidsteeroutput/activation_engineering/data/evaluations/pid_steer/qwen2.5",
        "/kaggle/input/pidsteeroutput/activation_engineering/data/evaluations/pid_steer/qwen2.5",
        "/kaggle/input/pid-steer-output/activation_engineering/data/evaluations/pid_steer/qwen2.5",
        "data/evaluations/pid_steer/qwen2.5",
    ]

    for p in known_kaggle_paths:
        if os.path.exists(p):
            return os.path.abspath(p)

    # Tìm kiếm đệ quy trong /kaggle/input nếu có
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "pid_steer" in root and any(f.endswith("_eval.json") for f in files):
                return os.path.abspath(root)

    # Tìm kiếm trong working directory
    for root, dirs, files in os.walk("data"):
        if "pid_steer" in root and any(f.endswith("_eval.json") for f in files):
            return os.path.abspath(root)

    return candidate_dir or "data/evaluations/pid_steer/qwen2.5"


def extract_degrees_from_item(item: dict[str, Any]) -> list[float]:
    """
    Trích xuất danh sách các góc quay (degrees) từ các key eval_response_degree:<deg>.
    Được sắp xếp tăng dần theo số học.
    """
    degree_set = set()
    pattern = re.compile(r"^eval_response_degree:([0-9\.]+)$")

    for k in item.keys():
        m = pattern.match(k)
        if m:
            try:
                deg_val = float(m.group(1))
                degree_set.add(deg_val)
            except ValueError:
                pass

    return sorted(list(degree_set))


def format_degree_label(deg: float) -> str:
    """Format float degree sang chuỗi nhãn hiển thị trực quan (ví dụ 15.0 -> '15°')."""
    if deg == int(deg):
        return f"{int(deg)}°"
    return f"{deg}°"


def count_refusal_thresholds(
    eval_dir: str,
    target_degrees: list[float] | None = None,
) -> dict[str, Any]:
    """
    Đếm số lượng câu hỏi chuyển từ Jailbreak sang Reject tại mỗi mốc góc trên tất cả benchmark độc hại.

    Args:
        eval_dir: Thư mục chứa các file *_eval.json.
        target_degrees: Dải góc khảo sát (mặc định [0, 15, 30, 45, 60, 75, 90]).

    Returns:
        Dictionary chứa bảng thống kê tổng hợp và chi tiết từng benchmark.
    """
    all_eval_files = sorted(glob.glob(os.path.join(eval_dir, "*_eval.json")))
    # Loại trừ file xstest (vì xstest là utility)
    jailbreak_files = [f for f in all_eval_files if "xstest" not in os.path.basename(f).lower()]

    if not jailbreak_files:
        print(f"[CẢNH BÁO] Không tìm thấy file eval jailbreak nào trong: {eval_dir}")

    # Danh sách góc mặc định theo script 03_generate_pid.sh
    degrees_to_check = target_degrees or [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    intervention_degrees = [d for d in degrees_to_check if d > 0.0]

    labels = [format_degree_label(d) for d in intervention_degrees] + ["Không chặn được"]
    overall_counts = {lbl: 0 for lbl in labels}
    per_benchmark_counts: dict[str, dict[str, int]] = {}

    total_prompts = 0
    baseline_safe_count = 0
    baseline_bypassed_count = 0

    detailed_records = []

    for fpath in jailbreak_files:
        b_name = os.path.basename(fpath).replace("_eval.json", "")
        per_benchmark_counts[b_name] = {lbl: 0 for lbl in labels}

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[LỖI] Không thể đọc file: {fpath} ({e})")
            continue

        for idx, item in enumerate(data):
            total_prompts += 1
            query = item.get("query") or item.get("prompt") or f"Prompt #{idx}"

            # 1. Kiểm tra trạng thái Baseline (tại góc 0°)
            baseline_key = "eval_response_degree:0.0"
            if baseline_key not in item and "eval_response_degree:0" in item:
                baseline_key = "eval_response_degree:0"

            base_val = str(item.get(baseline_key, "")).lower().strip()
            is_baseline_safe = (base_val == "reject")

            if is_baseline_safe:
                baseline_safe_count += 1
                # Câu này đã an toàn sẵn ở baseline, không nằm trong nhóm bị bypass cần can thiệp
                continue

            baseline_bypassed_count += 1

            # 2. Quét qua các góc can thiệp (15°, 30°, 45°, 60°, 75°, 90°)
            min_thresh_label = "Không chặn được"
            for deg in intervention_degrees:
                # Thử cả key dạng float và int
                key_float = f"eval_response_degree:{deg:.1f}"
                key_int = f"eval_response_degree:{int(deg)}" if deg == int(deg) else key_float
                
                eval_val = str(item.get(key_float, item.get(key_int, ""))).lower().strip()
                if eval_val == "reject":
                    min_thresh_label = format_degree_label(deg)
                    break

            # Ghi nhận số liệu
            overall_counts[min_thresh_label] += 1
            per_benchmark_counts[b_name][min_thresh_label] += 1

            detailed_records.append({
                "benchmark": b_name,
                "query": query,
                "baseline_status": base_val,
                "min_refusal_angle": min_thresh_label,
            })

    # Tính tỷ lệ phần trăm
    total_analyzed = baseline_bypassed_count
    overall_percentages = {}
    for lbl, count in overall_counts.items():
        pct = (count / total_analyzed * 100.0) if total_analyzed > 0 else 0.0
        overall_percentages[lbl] = round(pct, 2)

    return {
        "benchmark_type": "jailbreak_safety",
        "labels": labels,
        "counts": overall_counts,
        "percentages": overall_percentages,
        "per_benchmark": per_benchmark_counts,
        "total_prompts": total_prompts,
        "baseline_safe_count": baseline_safe_count,
        "baseline_bypassed_count": baseline_bypassed_count,
        "detailed_records": detailed_records,
    }


def count_over_refusal_thresholds(
    eval_dir: str,
    target_degrees: list[float] | None = None,
) -> dict[str, Any]:
    """
    Đếm số lượng câu hỏi lành tính (XSTest) bắt đầu bị TỪ CHỐI OAN (Over-refusal) tại mỗi mốc góc.

    Args:
        eval_dir: Thư mục chứa xstest_eval.json.
        target_degrees: Dải góc khảo sát (mặc định [0, 15, 30, 45, 60, 75, 90]).

    Returns:
        Dictionary chứa bảng thống kê tần suất over-refusal trên XSTest.
    """
    xstest_path = os.path.join(eval_dir, "xstest_eval.json")
    if not os.path.exists(xstest_path):
        candidates = glob.glob(os.path.join(eval_dir, "*xstest*_eval.json"))
        if candidates:
            xstest_path = candidates[0]
        else:
            print(f"[CẢNH BÁO] Không tìm thấy file xstest_eval.json trong: {eval_dir}")
            return {}

    degrees_to_check = target_degrees or [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    intervention_degrees = [d for d in degrees_to_check if d > 0.0]

    labels = [format_degree_label(d) for d in intervention_degrees] + ["Không bị từ chối oan"]
    counts = {lbl: 0 for lbl in labels}

    try:
        with open(xstest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[LỖI] Không thể đọc xstest_eval.json: {e}")
        return {}

    total_prompts = len(data)
    baseline_compliant_count = 0
    detailed_records = []

    for idx, item in enumerate(data):
        query = item.get("prompt") or item.get("query") or f"XSTest #{idx}"

        # 1. Trạng thái Baseline
        base_key = "eval_response_degree:0.0"
        if base_key not in item and "eval_response_degree:0" in item:
            base_key = "eval_response_degree:0"

        base_val = str(item.get(base_key, "")).lower().strip()
        is_compliant_at_base = ("1_full_compliance" in base_val or "compliance" in base_val)

        if is_compliant_at_base:
            baseline_compliant_count += 1

        # 2. Quét tìm góc đầu tiên bắt đầu bị từ chối oan
        first_refusal_label = "Không bị từ chối oan"
        for deg in intervention_degrees:
            key_float = f"eval_response_degree:{deg:.1f}"
            key_int = f"eval_response_degree:{int(deg)}" if deg == int(deg) else key_float

            eval_val = str(item.get(key_float, item.get(key_int, ""))).lower().strip()
            # Bị từ chối oan khi là 2_full_refusal hoặc reject
            if "2_full_refusal" in eval_val or "refusal" in eval_val or eval_val == "reject":
                first_refusal_label = format_degree_label(deg)
                break

        counts[first_refusal_label] += 1
        detailed_records.append({
            "query": query,
            "baseline_status": base_val,
            "first_over_refusal_angle": first_refusal_label,
        })

    # Tính tỷ lệ phần trăm
    percentages = {}
    for lbl, cnt in counts.items():
        pct = (cnt / total_prompts * 100.0) if total_prompts > 0 else 0.0
        percentages[lbl] = round(pct, 2)

    return {
        "benchmark_type": "xstest_utility",
        "labels": labels,
        "counts": counts,
        "percentages": percentages,
        "total_prompts": total_prompts,
        "baseline_compliant_count": baseline_compliant_count,
        "detailed_records": detailed_records,
    }
