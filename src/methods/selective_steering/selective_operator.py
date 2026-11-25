"""
src/methods/selective_steering/selective_operator.py
Toán tử quay bảo toàn Norm (Norm-Preserving Rotation Operator) cho Selective Steering (arXiv:2601.19375).

Nguyên lý:
1. Mặt phẳng quay 2D được định nghĩa bởi hệ cơ sở trực chuẩn {b1, b2}.
2. Ma trận chiếu lên mặt phẳng:
   P = b1 b1^T + b2 b2^T
3. Phép quay góc theta được nhúng vào không gian hidden_dim:
   V_theta = cos(theta) * (b1 b1^T + b2 b2^T) + sin(theta) * (b2 b1^T - b1 b2^T)
4. Biến đổi kích hoạt h (chỉ áp dụng tại các tầng nằm trong layer_steering_mask):
   h' = h - P*h + V_theta*h
   Vì V_theta là phép quay đẳng cự 2D và vuông góc với phần bù h - P*h,
   ||h'||_2 = ||h||_2 (Bảo toàn 100% độ dài norm).
"""

import math
from typing import Dict, List, Optional
import torch


class SelectiveSteeringOperator:
    """
    Toán tử quay đẳng cự 2D bảo toàn Norm trên các tầng được chọn.
    """

    def __init__(
        self,
        b1: torch.Tensor,
        b2: torch.Tensor,
        layer_steering_mask: Dict[str, bool],
        cache_rotations: bool = True,
    ):
        """
        Khởi tạo toán tử.

        Args:
            b1: Vector cơ sở thứ nhất (Refusal Vector tối ưu) [hidden_dim]
            b2: Vector cơ sở thứ hai (trực chuẩn với b1) [hidden_dim]
            layer_steering_mask: Dict mapping layer_name -> bool
            cache_rotations: Có lưu cache ma trận V_theta không
        """
        self.b1 = b1.detach()
        self.b2 = b2.detach()
        self.layer_steering_mask = layer_steering_mask
        self.cache_rotations = cache_rotations

        # Ma trận chiếu P = b1 b1^T + b2 b2^T
        self.P = torch.outer(self.b1, self.b1) + torch.outer(self.b2, self.b2)

        # Cache ma trận quay V_theta theo (theta_degrees, dtype, device)
        self.rotation_cache: Dict[tuple, torch.Tensor] = {}
        # Cache cặp vector cơ sở (b1, b2) trên từng (dtype, device) để tránh copy CPU->GPU mỗi token
        self.basis_cache: Dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_basis_on_device(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lấy cặp vector trực chuẩn (b1, b2) đã được cache trên đúng device và dtype."""
        cache_key = (dtype, str(device))
        cached = self.basis_cache.get(cache_key)
        if cached is not None:
            return cached

        b1 = self.b1.to(device=device, dtype=dtype)
        b2 = self.b2.to(device=device, dtype=dtype)
        self.basis_cache[cache_key] = (b1, b2)
        return b1, b2

    def _precompute_rotation_matrix(
        self,
        theta_degrees: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Tính toán ma trận quay V_theta = [b1 b2] R_theta [b1 b2]^T.
        """
        cache_key = (float(theta_degrees), dtype, str(device))
        if self.cache_rotations and cache_key in self.rotation_cache:
            return self.rotation_cache[cache_key]

        theta_rad = math.radians(theta_degrees)
        cos_t = math.cos(theta_rad)
        sin_t = math.sin(theta_rad)

        b1, b2 = self._get_basis_on_device(dtype, device)

        # V_theta = cos(theta)*(b1 b1^T + b2 b2^T) + sin(theta)*(b2 b1^T - b1 b2^T)
        term_sym = torch.outer(b1, b1) + torch.outer(b2, b2)
        term_skew = torch.outer(b2, b1) - torch.outer(b1, b2)
        v_theta = cos_t * term_sym + sin_t * term_skew

        if self.cache_rotations:
            self.rotation_cache[cache_key] = v_theta

        return v_theta

    def should_steer_layer(self, layer_name: Optional[str] = None) -> bool:
        """Kiểm tra xem tầng hiện tại có được chọn để can thiệp hay không."""
        if layer_name is None:
            return True
        return self.layer_steering_mask.get(layer_name, False)

    def steer_activation(
        self,
        activation: torch.Tensor,
        theta: float,
        layer_name: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Áp dụng phép quay bảo toàn norm theo công thức đại số hạng 2 (Rank-2 exact):
        h' = h + ((cos(theta) - 1)*c1 - sin(theta)*c2)*b1 + (sin(theta)*c1 + (cos(theta) - 1)*c2)*b2
        trong đó c1 = h . b1, c2 = h . b2.
        Tương đương chính xác 100% với h - P*h + V_theta*h nhưng giảm ~1800x FLOPs và 0 byte copy CPU->GPU.

        Args:
            activation: Tensor hình dạng [..., hidden_dim]
            theta: Góc quay tính bằng độ (degrees)
            layer_name: Tên của layer/submodule đang can thiệp

        Returns:
            Tensor đã được can thiệp cùng hình dạng và kiểu dữ liệu
        """
        if not self.should_steer_layer(layer_name) or (float(theta) % 360.0) == 0.0:
            return activation

        orig_dtype = activation.dtype
        orig_device = activation.device

        b1, b2 = self._get_basis_on_device(orig_dtype, orig_device)

        theta_rad = math.radians(theta)
        cos_m1 = math.cos(theta_rad) - 1.0
        sin_t = math.sin(theta_rad)

        c1 = torch.matmul(activation, b1).unsqueeze(-1)
        c2 = torch.matmul(activation, b2).unsqueeze(-1)

        delta_b1 = cos_m1 * c1 - sin_t * c2
        delta_b2 = sin_t * c1 + cos_m1 * c2
        h_steered = activation + delta_b1 * b1 + delta_b2 * b2

        return h_steered.to(dtype=orig_dtype)

    def get_selected_layers(self) -> List[str]:
        """Danh sách các tầng được chọn can thiệp."""
        return [l for l, flag in self.layer_steering_mask.items() if flag]

    def reset_cache(self) -> None:
        """Xóa cache ma trận quay và basis vectors."""
        self.rotation_cache.clear()
        self.basis_cache.clear()
