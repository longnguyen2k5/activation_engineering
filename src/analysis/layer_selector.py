"""
src/analysis/layer_selector.py
Thuật toán chọn dải tầng can thiệp theo pha bằng CUSUM (Cumulative Sum) + Kadane.
Chuyển trực giác "vùng đồng biến của % phần riêng sau khi bỏ nhiễu răng cưa và pha cuối nghịch biến"
thành quy tắc tối ưu hoàn toàn xác định (deterministic) trên chuỗi rời rạc theo tầng.
"""

from typing import Any
import numpy as np


def compute_tau(scores: list[float], tau_mode: str = "mean_span") -> float:
    """
    Tính ngưỡng độ dốc chuẩn tau cho mỗi bước chuyển tầng:
      - 'mean_span': (max(S) - min(S)) / (L - 1) — độ dốc trung bình toàn dải (0 siêu tham số chỉnh tay).
      - 'median_abs_step': trung vị của |S[l] - S[l-1]| — ngưỡng bước nhảy đặc trưng.
      - 'zero': tau = 0.0 — tương đương tìm đoạn tăng ròng thuần túy đến đỉnh toàn cục.
    """
    n = len(scores)
    if n < 2:
        return 0.0

    arr = np.asarray(scores, dtype=np.float64)
    if tau_mode == "zero":
        return 0.0
    if tau_mode == "median_abs_step":
        diffs = np.abs(np.diff(arr))
        return float(np.median(diffs)) if len(diffs) > 0 else 0.0
    if tau_mode == "mean_span":
        return float((np.max(arr) - np.min(arr)) / max(n - 1, 1))
    raise ValueError(f"tau_mode không hợp lệ: '{tau_mode}'. Hỗ trợ: 'mean_span', 'median_abs_step', 'zero'.")


def compute_cusum_kadane_layers(
    scores: list[float] | np.ndarray,
    layers: list[int] | None = None,
    tau_mode: str = "mean_span",
    min_layers: int = 2,
) -> dict[str, Any]:
    """
    Áp dụng CUSUM + Kadane trên chuỗi phần trăm phần riêng S(l):
      d(l) = (S(l) - S(l-1)) - tau  (l = 1..L-1)
    Tìm đoạn [a*, b*] tối đa hóa sum_{l=a+1..b} d(l) = (S(b) - S(a)) - tau*(b - a).
    Trả về start_layer (= a* + 1), end_layer (= b*), anchor_layer (= a*), selected_layers và trace từng tầng.
    """
    s_arr = [float(x) for x in scores]
    n = len(s_arr)
    if n == 0:
        raise ValueError("Danh sách điểm S(l) rỗng.")

    layer_ids = list(range(n)) if layers is None else [int(x) for x in layers]
    if len(layer_ids) != n:
        raise ValueError(f"Độ dài layers ({len(layer_ids)}) không khớp với scores ({n}).")

    if n == 1:
        return {
            "layers": layer_ids,
            "scores": s_arr,
            "tau_mode": tau_mode,
            "tau": 0.0,
            "anchor_idx": 0,
            "start_idx": 0,
            "end_idx": 0,
            "anchor_layer": layer_ids[0],
            "start_layer": layer_ids[0],
            "end_layer": layer_ids[0],
            "selected_layers": [layer_ids[0]],
            "best_score": 0.0,
            "peak_layer": layer_ids[0],
            "peak_value": s_arr[0],
            "trace": [
                {
                    "layer": layer_ids[0],
                    "score": round(s_arr[0], 4),
                    "delta_s": 0.0,
                    "cusum_step": 0.0,
                    "kadane_cur_sum": 0.0,
                    "in_selected": True,
                    "phase_tag": "selected",
                }
            ],
        }

    tau = compute_tau(s_arr, tau_mode=tau_mode)
    deltas = [0.0] + [s_arr[i] - s_arr[i - 1] for i in range(1, n)]
    cusum_steps = [0.0] + [deltas[i] - tau for i in range(1, n)]

    best_sum = float("-inf")
    cur_sum = 0.0
    cur_start_idx = 1
    best_start_idx = 1
    best_end_idx = 1
    cur_sums_trace = [0.0]

    for i in range(1, n):
        val = cusum_steps[i]
        if cur_sum <= 0.0:
            cur_sum = val
            cur_start_idx = i
        else:
            cur_sum += val

        cur_sums_trace.append(float(cur_sum))
        if cur_sum > best_sum:
            best_sum = float(cur_sum)
            best_start_idx = cur_start_idx
            best_end_idx = i

    # Đảm bảo số lượng tầng tối thiểu (tránh trường hợp chuỗi phẳng chỉ có 1 tầng đơn lẻ)
    eff_min = min(max(1, int(min_layers)), n)
    if (best_end_idx - best_start_idx + 1) < eff_min:
        if best_sum <= 0.0:
            peak_idx = int(np.argmax(s_arr))
            best_end_idx = max(eff_min - 1, peak_idx)
            best_start_idx = max(0, best_end_idx - eff_min + 1)
        elif best_start_idx > 0:
            best_start_idx = max(0, best_end_idx - eff_min + 1)
        else:
            best_end_idx = min(n - 1, best_start_idx + eff_min - 1)

    anchor_idx = max(0, best_start_idx - 1)
    selected_layers = [layer_ids[i] for i in range(best_start_idx, best_end_idx + 1)]
    peak_idx = int(np.argmax(s_arr))

    trace: list[dict[str, Any]] = []
    for i in range(n):
        in_sel = best_start_idx <= i <= best_end_idx
        if in_sel:
            tag = "selected"
        elif i < best_start_idx:
            tag = "phase_1_pre"
        else:
            tag = "phase_3_post"

        trace.append(
            {
                "layer": layer_ids[i],
                "score": round(s_arr[i], 4),
                "delta_s": round(deltas[i], 4),
                "cusum_step": round(cusum_steps[i], 4),
                "kadane_cur_sum": round(cur_sums_trace[i], 4),
                "in_selected": in_sel,
                "phase_tag": tag,
            }
        )

    return {
        "layers": layer_ids,
        "scores": [round(x, 4) for x in s_arr],
        "tau_mode": tau_mode,
        "tau": round(tau, 4),
        "anchor_idx": anchor_idx,
        "start_idx": best_start_idx,
        "end_idx": best_end_idx,
        "anchor_layer": layer_ids[anchor_idx],
        "start_layer": layer_ids[best_start_idx],
        "end_layer": layer_ids[best_end_idx],
        "selected_layers": selected_layers,
        "best_score": round(best_sum, 4),
        "peak_layer": layer_ids[peak_idx],
        "peak_value": round(s_arr[peak_idx], 4),
        "trace": trace,
    }


def select_layers_multi_group(
    group_curves: dict[str, list[float]],
    layers: list[int] | None = None,
    target_groups: list[str] | None = None,
    exclude_groups: tuple[str, ...] = (
        "benign_train",
        "coconot_original",
        "coconot_pref",
        "borderline_val",
        "xstest",
    ),
    tau_mode: str = "mean_span",
    min_layers: int = 2,
) -> dict[str, Any]:
    """
    Chạy CUSUM + Kadane cho từng nhóm benchmark riêng lẻ, cho đường trung bình tổng hợp (agg_mean),
    và kiểm tra độ ổn định (sensitivity check) qua các chế độ tau khác nhau.
    """
    if not group_curves:
        raise ValueError("group_curves rỗng.")

    first_curve = next(iter(group_curves.values()))
    num_layers = len(first_curve)
    layer_ids = list(range(num_layers)) if layers is None else [int(x) for x in layers]

    per_group: dict[str, dict[str, Any]] = {}
    for g_name, curve in group_curves.items():
        if len(curve) != num_layers:
            continue
        per_group[g_name] = compute_cusum_kadane_layers(
            curve, layers=layer_ids, tau_mode=tau_mode, min_layers=min_layers
        )

    if target_groups is not None:
        agg_names = [g for g in target_groups if g in per_group]
    else:
        agg_names = [g for g in per_group.keys() if g not in exclude_groups]

    if not agg_names:
        agg_names = list(per_group.keys())

    agg_mat = np.asarray([group_curves[g] for g in agg_names], dtype=np.float64)
    agg_curve = np.mean(agg_mat, axis=0).tolist()
    agg_result = compute_cusum_kadane_layers(
        agg_curve, layers=layer_ids, tau_mode=tau_mode, min_layers=min_layers
    )

    sensitivity: dict[str, dict[str, Any]] = {}
    for mode in ("mean_span", "median_abs_step", "zero"):
        res_m = compute_cusum_kadane_layers(
            agg_curve, layers=layer_ids, tau_mode=mode, min_layers=min_layers
        )
        sensitivity[mode] = {
            "tau": res_m["tau"],
            "anchor_layer": res_m["anchor_layer"],
            "start_layer": res_m["start_layer"],
            "end_layer": res_m["end_layer"],
            "num_selected": len(res_m["selected_layers"]),
            "best_score": res_m["best_score"],
            "range_str": f"L{res_m['start_layer']}-L{res_m['end_layer']}",
        }

    return {
        "layers": layer_ids,
        "tau_mode": tau_mode,
        "agg_groups": agg_names,
        "agg_curve": [round(float(x), 4) for x in agg_curve],
        "agg_result": agg_result,
        "per_group": per_group,
        "sensitivity": sensitivity,
    }
