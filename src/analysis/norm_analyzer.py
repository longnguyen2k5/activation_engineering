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
