"""
src/methods/selective_steering/plane_constructor.py
Xây dựng mặt phẳng quay trực chuẩn 2D (Steering Plane Construction) cho Selective Steering (arXiv:2601.19375).

Nguyên lý:
1. Tính toán các candidate directions d_l tại tất cả các điểm layernorm bằng Difference-in-Means (Refusal Vector tại từng tầng).
2. Chọn vector Refusal tối ưu toàn cục b1 từ tầng có độ tương đồng cosine trung bình cao nhất với các tầng còn lại.
3. Dùng PCA(n_components=1) trên ma trận các candidate directions để tìm trục biến thiên d_pc0.
4. Trực giao hóa Gram-Schmidt d_pc0 đối với b1 để tạo vector cơ sở trực chuẩn thứ hai b2.
5. Căng hệ {b1, b2} thành ma trận chiếu P = b1 b1^T + b2 b2^T.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F


class SteeringPlaneConstructor:
    """
    Xây dựng mặt phẳng quay 2D trực chuẩn {b1, b2} và ma trận chiếu P.
    """

    def __init__(self, feature_direction: Optional[torch.Tensor] = None):
        self.feature_direction = feature_direction
        self.b1: Optional[torch.Tensor] = None
        self.b2: Optional[torch.Tensor] = None
        self.best_layer: Optional[str] = None
        self.projection_matrix: Optional[torch.Tensor] = None
        self.original_dtype: Optional[torch.dtype] = None

    @staticmethod
    def compute_candidate_directions(
        harmful_acts: Dict[str, torch.Tensor],
        benign_acts: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Tính Refusal Vector (Difference-in-means unit vector) tại mỗi điểm trích xuất.

        Args:
            harmful_acts: Dict mapping point_name -> Tensor [num_samples, hidden_dim]
            benign_acts: Dict mapping point_name -> Tensor [num_samples, hidden_dim]

        Returns:
            Dict mapping point_name -> Tensor [hidden_dim] (unit vector d_l)
        """
        candidates = {}
        common_layers = [p for p in harmful_acts.keys() if p in benign_acts]

        for layer_name in common_layers:
            # Tính vector trung bình của mỗi tập
            mean_harm = harmful_acts[layer_name].float().mean(dim=0)
            mean_ben = benign_acts[layer_name].float().mean(dim=0)

            # Refusal vector = mean(harmful) - mean(benign)
            diff = mean_harm - mean_ben
            norm = diff.norm() + 1e-8
            direction = diff / norm

            candidates[layer_name] = direction

        return candidates

    @staticmethod
    def select_best_direction(
        candidates: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, str]:
        """
        Chọn Refusal Vector đại diện toàn cục b1 từ tầng có độ tương đồng cosine trung bình cao nhất.

        Args:
            candidates: Dict mapping point_name -> Tensor [hidden_dim]

        Returns:
            (best_direction, best_layer_name)
        """
        layer_names = list(candidates.keys())
        n_layers = len(layer_names)

        if n_layers == 0:
            raise ValueError("Không có candidate directions nào được cung cấp.")

        if n_layers == 1:
            name = layer_names[0]
            return candidates[name], name

        # Tính ma trận cosine similarity cặp đôi
        similarities = torch.zeros(n_layers, n_layers)
        for i, l_i in enumerate(layer_names):
            for j, l_j in enumerate(layer_names):
                v_i = candidates[l_i].float()
                v_j = candidates[l_j].float()
                sim = F.cosine_similarity(v_i.unsqueeze(0), v_j.unsqueeze(0))
                similarities[i, j] = sim.item()

        # Tầng có similarity trung bình lớn nhất
        avg_sims = similarities.mean(dim=1)
        best_idx = avg_sims.argmax().item()
        best_layer = layer_names[best_idx]

        return candidates[best_layer], best_layer

    def construct_plane(
        self,
        candidates: Dict[str, torch.Tensor],
        feature_direction: Optional[torch.Tensor] = None,
        best_layer: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dựng hệ cơ sở trực chuẩn {b1, b2} và ma trận chiếu P từ danh sách candidate directions.

        Args:
            candidates: Dict mapping point_name -> direction tensor [hidden_dim]
            feature_direction: Tùy chọn truyền trước b1. Nếu None, tự chọn qua select_best_direction
            best_layer: Tùy chọn tên tầng tối ưu

        Returns:
            Tuple (b1, b2, P)
        """
        if feature_direction is None:
            self.b1, self.best_layer = self.select_best_direction(candidates)
        else:
            self.b1 = feature_direction
            self.best_layer = best_layer

        self.original_dtype = self.b1.dtype
        device = self.b1.device

        # Chuẩn hóa b1 thành vector đơn vị
        self.b1 = self.b1 / (self.b1.norm() + 1e-8)

        # Xếp các candidate directions thành ma trận L x D
        candidate_matrix = torch.stack(list(candidates.values()))
        candidate_matrix_np = candidate_matrix.float().cpu().numpy()

        # Áp dụng PCA với n_components=1 để tìm trục biến thiên lớn nhất
        pca = PCA(n_components=1)
        pca.fit(candidate_matrix_np)

        d_pc0 = torch.from_numpy(pca.components_[0]).to(
            device=device,
            dtype=self.original_dtype,
        )

        # Trực giao hóa Gram-Schmidt: b2 = d_pc0 - (d_pc0 . b1) * b1
        b1_f = self.b1.float()
        d_pc0_f = d_pc0.float()

        proj_on_b1 = torch.dot(d_pc0_f, b1_f) * b1_f
        b2_f = d_pc0_f - proj_on_b1
        b2_f = b2_f / (b2_f.norm() + 1e-8)

        self.b2 = b2_f.to(device=device, dtype=self.original_dtype)

        # Ma trận chiếu P = b1 b1^T + b2 b2^T
        self.projection_matrix = (
            torch.outer(self.b1, self.b1) + torch.outer(self.b2, self.b2)
        )

        return self.b1, self.b2, self.projection_matrix

    def get_basis(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lấy cặp vector cơ sở trực chuẩn (b1, b2)."""
        if self.b1 is None or self.b2 is None:
            raise RuntimeError("Mặt phẳng chưa được dựng. Hãy gọi construct_plane() trước.")
        return self.b1, self.b2

    def get_projection_matrix(self) -> torch.Tensor:
        """Lấy ma trận chiếu P (hidden_dim x hidden_dim)."""
        if self.projection_matrix is None:
            raise RuntimeError("Mặt phẳng chưa được dựng. Hãy gọi construct_plane() trước.")
        return self.projection_matrix
