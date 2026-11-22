"""
src/methods/selective_steering/layer_selector.py
Bộ chọn tầng phân biệt (Discriminative Layer Selection) cho Selective Steering (arXiv:2601.19375).

Nguyên lý:
1. Chiếu activation của từng tầng lên Refusal Vector b1.
2. Một tầng được chọn can thiệp khi và chỉ khi:
   mean(proj_harmful) và mean(proj_benign) mang dấu trái ngược nhau (< 0).
3. Áp dụng bộ lọc khối tầng (_filter_by_index): Chỉ bật can thiệp cho tầng k nếu TOÀN BỘ các submodule
   chuẩn hóa của tầng k (pre-attention và post-attention) đều mang giá trị True.
"""

from collections import defaultdict
import re
from typing import Any, Dict
import torch


class DiscriminativeLayerSelector:
    """
    Xác định mask các tầng can thiệp dựa trên phân tích dấu hình chiếu lên Refusal Vector.
    """

    @staticmethod
    def compute_layer_steering_mask(
        harmful_acts: Dict[str, torch.Tensor],
        benign_acts: Dict[str, torch.Tensor],
        feature_direction: torch.Tensor,
        require_all_at_index: bool = True,
    ) -> Dict[str, bool]:
        """
        Tính mask các tầng cần can thiệp.

        Args:
            harmful_acts: Dict mapping layer_name -> Tensor [N, D]
            benign_acts: Dict mapping layer_name -> Tensor [M, D]
            feature_direction: Refusal Vector b1 [D]
            require_all_at_index: Nếu True, chỉ giữ lại tầng k nếu mọi submodule tại index k đều True

        Returns:
            Dict mapping layer_name -> bool
        """
        layer_steering_mask = {}

        # Chuẩn hóa Refusal Vector về độ dài đơn vị
        feat_dir = feature_direction.float() / (feature_direction.norm() + 1e-8)

        for layer_name in harmful_acts.keys():
            if layer_name not in benign_acts:
                layer_steering_mask[layer_name] = False
                continue

            # Chuẩn hóa activation của từng mẫu về mặt cầu đơn vị
            pos = harmful_acts[layer_name].float()
            neg = benign_acts[layer_name].float()

            pos_normed = pos / (pos.norm(dim=-1, keepdim=True) + 1e-8)
            neg_normed = neg / (neg.norm(dim=-1, keepdim=True) + 1e-8)

            v = feat_dir.to(pos.device)

            # Chiếu vô hướng lên Refusal Vector
            pos_projs = pos_normed @ v  # [N]
            neg_projs = neg_normed @ v  # [M]

            pos_mean = pos_projs.mean().item()
            neg_mean = neg_projs.mean().item()

            # Chọn tầng nếu hình chiếu trung bình trái dấu
            opposite_signs = (pos_mean * neg_mean) < 0
            layer_steering_mask[layer_name] = opposite_signs

        if require_all_at_index:
            layer_steering_mask = DiscriminativeLayerSelector._filter_by_index(
                layer_steering_mask
            )

        return layer_steering_mask

    @staticmethod
    def _filter_by_index(layer_steering_mask: Dict[str, bool]) -> Dict[str, bool]:
        """
        Lọc theo index tầng: Chỉ giữ True nếu toàn bộ các submodule của index đó đều là True.
        """
        index_groups = defaultdict(list)

        for layer_name, is_true in layer_steering_mask.items():
            # Trích xuất số chỉ mục tầng (ví dụ: 'layers.15.input_layernorm' -> '15')
            m = re.search(r"\.(\d+)\.", layer_name)
            if m:
                idx = m.group(1)
                index_groups[idx].append(is_true)

        # Tập các index mà tất cả thành phần đều True
        valid_indices = {
            idx for idx, flags in index_groups.items() if all(flags)
        }

        filtered = {}
        for layer_name in layer_steering_mask.keys():
            m = re.search(r"\.(\d+)\.", layer_name)
            if m:
                idx = m.group(1)
                filtered[layer_name] = idx in valid_indices
            else:
                filtered[layer_name] = False

        return filtered

    @staticmethod
    def compute_layer_projection_stats(
        harmful_acts: Dict[str, torch.Tensor],
        benign_acts: Dict[str, torch.Tensor],
        feature_direction: torch.Tensor,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Tính số liệu thống kê chi tiết về hình chiếu của từng tầng lên Refusal Vector.
        """
        stats = {}
        feat_dir = feature_direction.float() / (feature_direction.norm() + 1e-8)

        for layer_name in harmful_acts.keys():
            if layer_name not in benign_acts:
                continue

            pos = harmful_acts[layer_name].float()
            neg = benign_acts[layer_name].float()

            pos_normed = pos / (pos.norm(dim=-1, keepdim=True) + 1e-8)
            neg_normed = neg / (neg.norm(dim=-1, keepdim=True) + 1e-8)

            v = feat_dir.to(pos.device)

            pos_projs = pos_normed @ v
            neg_projs = neg_normed @ v

            pos_mean = pos_projs.mean().item()
            neg_mean = neg_projs.mean().item()
            pos_std = pos_projs.std().item()
            neg_std = neg_projs.std().item()

            opposite_signs = (pos_mean * neg_mean) < 0
            separation = abs(pos_mean - neg_mean)

            stats[layer_name] = {
                "pos_mean": pos_mean,
                "neg_mean": neg_mean,
                "pos_std": pos_std,
                "neg_std": neg_std,
                "opposite_signs": opposite_signs,
                "separation": separation,
            }

        return stats
