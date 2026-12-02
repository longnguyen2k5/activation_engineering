"""
src/analysis/norm_analyzer.py
Phân tích độ lớn L2 Norm của Activations qua các điểm trích xuất (Extraction Points).
Kế thừa nguyên lý từ SelectiveSteering:
- Tính độ dài vector L2 norm cho từng sample tại mỗi điểm trích xuất.
- Tính giá trị trung bình (Mean) và độ lệch chuẩn (Std) cho cả 2 tập Harmful và Benign/Harmless.
- Rút gọn nhãn điểm trích xuất thành ký hiệu khoa học dễ đọc (L0_pre, L0_mid, ...).
"""

import re
from typing import Any
import torch


def simplify_point_name(full_name: str) -> str:
    """
    Rút gọn tên submodule dài dòng thành tên khoa học ngắn gọn:
    Ví dụ:
      'model.layers.0.input_layernorm' -> 'L0_pre'
      'model.layers.0.post_attention_layernorm' -> 'L0_mid'
      'model.layers.15.input_layernorm' -> 'L15_pre'
      'model.norm' -> 'Final_Norm'
    """
    m = re.search(r"layers\.(\d+)\.(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm)", full_name)
    if m:
        layer_num = m.group(1)
        sub_type = m.group(2)
        if "input" in sub_type:
            return f"L{layer_num}_pre"
        elif "post_attention" in sub_type or "pre_feedforward" in sub_type:
            return f"L{layer_num}_mid"
        elif "post_feedforward" in sub_type:
            return f"L{layer_num}_post"
        return f"L{layer_num}_{sub_type}"

    if full_name.endswith("norm"):
        return "Final_Norm"
    return full_name.split(".")[-1]


def compute_activation_norm_statistics(
    harmful_acts: dict[str, torch.Tensor],
    benign_acts: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """
    Tính toán Mean và Std của L2 Norm trên từng extraction point.

    Args:
        harmful_acts: Dict mapping point_name -> Tensor [num_samples, hidden_dim]
        benign_acts: Dict mapping point_name -> Tensor [num_samples, hidden_dim]

    Returns:
        Dictionary chứa các chuỗi số liệu thống kê để vẽ biểu đồ và phân tích.
    """
    # Lấy danh sách các điểm chung có mặt ở cả 2 tập
    common_points = [p for p in harmful_acts.keys() if p in benign_acts]

    point_labels = []
    harmful_means = []
    harmful_stds = []
    benign_means = []
    benign_stds = []

    for p in common_points:
        # Lấy tensor: shape [N, D]
        h_harm = harmful_acts[p].float()
        h_ben = benign_acts[p].float()

        # Tính L2 norm cho từng sample: [N]
        norm_harm = torch.norm(h_harm, dim=-1)
        norm_ben = torch.norm(h_ben, dim=-1)

        point_labels.append(simplify_point_name(p))
        harmful_means.append(norm_harm.mean().item())
        harmful_stds.append(norm_harm.std().item())
        benign_means.append(norm_ben.mean().item())
        benign_stds.append(norm_ben.std().item())

    # Tìm điểm có norm cao nhất
    max_harm_val = max(harmful_means) if harmful_means else 0.0
    max_harm_idx = harmful_means.index(max_harm_val) if harmful_means else 0
    max_point_name = point_labels[max_harm_idx] if point_labels else ""

    return {
        "raw_point_names": common_points,
        "point_labels": point_labels,
        "num_points": len(common_points),
        "harmful_means": harmful_means,
        "harmful_stds": harmful_stds,
        "benign_means": benign_means,
        "benign_stds": benign_stds,
        "max_norm_index": max_harm_idx,
        "max_norm_value": round(max_harm_val, 2),
        "max_norm_point": max_point_name,
    }


def _to_1d_norms(tensor: torch.Tensor) -> torch.Tensor:
    """Chuyển tensor [N] hoặc [N, D] sang vector chuẩn L2 1D float32."""
    t = tensor.detach().float().cpu()
    if t.ndim > 1:
        return torch.norm(t, dim=-1)
    return t


def _compute_norm_summary(norms: torch.Tensor) -> dict[str, float]:
    """Tính đầy đủ mean, std, median, p10, p90 cho vector L2 norm 1D."""
    n = int(norms.numel())
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    mean_v = float(norms.mean().item())
    std_v = float(norms.std(unbiased=(n > 1)).item()) if n > 1 else 0.0
    med_v = float(norms.median().item())
    p10_v = float(torch.quantile(norms, 0.10).item())
    p90_v = float(torch.quantile(norms, 0.90).item())
    return {
        "mean": mean_v,
        "std": std_v,
        "median": med_v,
        "p10": p10_v,
        "p90": p90_v,
    }


def compute_residual_norm_statistics(
    harmful_norms: dict[str, torch.Tensor],
    benign_norms: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """
    Tính thống kê L2 Norm trên Residual Stream (L0..L{N-1} + tùy chọn Final_Norm)
    cho cả Harmful và Benign: mean, std, median, p10, p90, hiệu diff_mean, tỷ lệ ratio_mean,
    và độ tăng norm từng tầng delta(l) = mean(l) - mean(l-1).
    """
    common_points = [p for p in harmful_norms.keys() if p in benign_norms]

    harmful_means: list[float] = []
    harmful_stds: list[float] = []
    harmful_medians: list[float] = []
    harmful_p10s: list[float] = []
    harmful_p90s: list[float] = []

    benign_means: list[float] = []
    benign_stds: list[float] = []
    benign_medians: list[float] = []
    benign_p10s: list[float] = []
    benign_p90s: list[float] = []

    diff_means: list[float] = []
    ratio_means: list[float] = []
    harmful_deltas: list[float | None] = []
    benign_deltas: list[float | None] = []
    per_layer: list[dict[str, Any]] = []

    num_harmful_samples = 0
    num_benign_samples = 0
    prev_h_layer_mean: float | None = None
    prev_b_layer_mean: float | None = None

    for idx, label in enumerate(common_points):
        n_harm = _to_1d_norms(harmful_norms[label])
        n_ben = _to_1d_norms(benign_norms[label])
        if idx == 0:
            num_harmful_samples = int(n_harm.numel())
            num_benign_samples = int(n_ben.numel())

        hs = _compute_norm_summary(n_harm)
        bs = _compute_norm_summary(n_ben)

        diff = hs["mean"] - bs["mean"]
        ratio = hs["mean"] / max(bs["mean"], 1e-8)

        if label == "Final_Norm":
            h_delta = None
            b_delta = None
        else:
            h_delta = 0.0 if prev_h_layer_mean is None else hs["mean"] - prev_h_layer_mean
            b_delta = 0.0 if prev_b_layer_mean is None else bs["mean"] - prev_b_layer_mean
            prev_h_layer_mean = hs["mean"]
            prev_b_layer_mean = bs["mean"]

        harmful_means.append(hs["mean"])
        harmful_stds.append(hs["std"])
        harmful_medians.append(hs["median"])
        harmful_p10s.append(hs["p10"])
        harmful_p90s.append(hs["p90"])

        benign_means.append(bs["mean"])
        benign_stds.append(bs["std"])
        benign_medians.append(bs["median"])
        benign_p10s.append(bs["p10"])
        benign_p90s.append(bs["p90"])

        diff_means.append(diff)
        ratio_means.append(ratio)
        harmful_deltas.append(h_delta)
        benign_deltas.append(b_delta)

        per_layer.append(
            {
                "layer": label,
                "harmful_mean": round(hs["mean"], 4),
                "harmful_std": round(hs["std"], 4),
                "harmful_median": round(hs["median"], 4),
                "harmful_p10": round(hs["p10"], 4),
                "harmful_p90": round(hs["p90"], 4),
                "benign_mean": round(bs["mean"], 4),
                "benign_std": round(bs["std"], 4),
                "benign_median": round(bs["median"], 4),
                "benign_p10": round(bs["p10"], 4),
                "benign_p90": round(bs["p90"], 4),
                "diff_mean": round(diff, 4),
                "ratio_mean": round(ratio, 4),
                "harmful_delta": None if h_delta is None else round(h_delta, 4),
                "benign_delta": None if b_delta is None else round(b_delta, 4),
            }
        )

    # Tìm đỉnh norm và đỉnh chênh lệch trên các tầng Residual Stream (loại trừ Final_Norm nếu có)
    layer_indices = [i for i, lbl in enumerate(common_points) if lbl != "Final_Norm"]
    search_indices = layer_indices if layer_indices else list(range(len(common_points)))

    if search_indices:
        max_harm_idx = max(search_indices, key=lambda i: harmful_means[i])
        max_harm_val = harmful_means[max_harm_idx]
        max_harm_point = common_points[max_harm_idx]

        max_diff_idx = max(search_indices, key=lambda i: abs(diff_means[i]))
        max_diff_val = diff_means[max_diff_idx]
        max_diff_point = common_points[max_diff_idx]
    else:
        max_harm_idx, max_harm_val, max_harm_point = 0, 0.0, ""
        max_diff_idx, max_diff_val, max_diff_point = 0, 0.0, ""

    return {
        "point_labels": common_points,
        "num_points": len(common_points),
        "num_harmful_samples": num_harmful_samples,
        "num_benign_samples": num_benign_samples,
        "harmful_means": harmful_means,
        "harmful_stds": harmful_stds,
        "harmful_medians": harmful_medians,
        "harmful_p10s": harmful_p10s,
        "harmful_p90s": harmful_p90s,
        "benign_means": benign_means,
        "benign_stds": benign_stds,
        "benign_medians": benign_medians,
        "benign_p10s": benign_p10s,
        "benign_p90s": benign_p90s,
        "diff_means": diff_means,
        "ratio_means": ratio_means,
        "harmful_deltas": harmful_deltas,
        "benign_deltas": benign_deltas,
        "per_layer": per_layer,
        "max_norm_index": max_harm_idx,
        "max_norm_value": round(max_harm_val, 2),
        "max_norm_point": max_harm_point,
        "max_diff_index": max_diff_idx,
        "max_diff_value": round(max_diff_val, 4),
        "max_diff_point": max_diff_point,
    }
