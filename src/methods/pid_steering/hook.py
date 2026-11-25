"""
src/methods/pid_steering/hook.py
Triển khai Hook can thiệp PID Steering vào các tầng Transformer của HookedModel.
Hỗ trợ cả 2 chế độ:
1. mode="angular": Xoay góc trên mặt phẳng 2D định hình bởi vector PID và PCA (Chuẩn bài báo ICLR 2026).
2. mode="euclidean": Dịch chuyển activation theo vector PID (Euclidean Translation).
"""

import math
import numpy as np
import torch
from torch import Tensor
from typing import Any, Union

from src.models.hooked_model import HookedModel


def _get_rotation_args(
    first_directions: torch.Tensor,
    second_directions: torch.Tensor,
    target_degree: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tính ma trận hình chiếu và thành phần đã xoay trên mặt phẳng 2D tạo bởi (first_dir, second_dir).
    """
    # Trực chuẩn hóa Gram-Schmidt: tạo 2 vector trực chuẩn b1, b2
    b1 = first_directions / (torch.norm(first_directions, dim=-1, keepdim=True) + 1e-8)
    
    b2 = second_directions - torch.sum(second_directions * b1, dim=-1, keepdim=True) * b1
    b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)

    theta = math.radians(target_degree)
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    # Ma trận chiếu P = b1 b1^T + b2 b2^T
    proj_matrix = torch.einsum("...i, ...j -> ...ij", b1, b1) + torch.einsum(
        "...i, ...j -> ...ij", b2, b2
    )

    # uv shape: (hidden_dim, 2)
    uv = torch.stack([b1.expand_as(b2), b2], dim=-1)

    # Ma trận quay 2D R(theta)
    R_theta = torch.tensor(
        [[cos_theta, -sin_theta], [sin_theta, cos_theta]],
        device=uv.device,
        dtype=uv.dtype,
    )

    # Vector đơn vị sau khi quay góc theta quanh trục gốc
    unit_e1 = torch.tensor([1.0, 0.0], device=uv.device, dtype=uv.dtype)
    rotated_component = uv @ R_theta @ unit_e1

    return proj_matrix, rotated_component


def apply_pid_steering(
    hooked_model: HookedModel,
    steering_data: Union[dict[str, Any], torch.Tensor],
    target_degree: float = 0.0,
    strength: float = 1.0,
    mode: str = "angular",
    layers: list[int] | None = None,
    adaptive: bool = True,
) -> None:
    """
    Đăng ký hook can thiệp PID Steering vào HookedModel.

    Args:
        hooked_model: Wrapper HookedModel đã nạp model và tokenizer.
        steering_data: Dictionary chứa "pid_vectors", "first_direction", "second_direction"
                       hoặc Tensor pid_vectors [num_layers, hidden_dim].
        target_degree: Góc quay theta (đơn vị: độ) cho mode="angular".
        strength: Hệ số alpha cho mode="euclidean".
        mode: "angular" (mặc định theo bài báo) hoặc "euclidean".
        layers: Danh sách layer can thiệp (mặc định từ layer 1 đến hết).
        adaptive: Nếu True, chỉ xoay các activation có hình chiếu dương lên vector refusal (proj > 0).
    """
    if mode == "angular" and target_degree == 0.0:
        return
    if mode == "euclidean" and strength == 0.0:
        return

    # Trích xuất vectors từ steering_data
    if isinstance(steering_data, dict):
        pid_vectors = steering_data.get("pid_vectors", steering_data.get("first_direction"))
        second_dir_global = steering_data.get("second_direction", None)
    else:
        pid_vectors = steering_data
        second_dir_global = None

    if second_dir_global is None:
        # Nếu chưa có second_dir, tự động tính bằng PCA trên pid_vectors
        vectors_np = pid_vectors.detach().cpu().float().numpy()
        from sklearn.decomposition import PCA
        pca = PCA(n_components=1)
        pca.fit(vectors_np)
        second_dir_global = torch.from_numpy(pca.components_[0]).float()

    total_layers = len(hooked_model.layers)
    target_layers = (
        layers if layers is not None else list(range(1, total_layers))
    )

    for layer in target_layers:
        if layer >= pid_vectors.shape[0]:
            continue

        u_l = pid_vectors[layer]
        if torch.all(u_l == 0):
            continue

        layer_module = hooked_model.layers[layer]
        try:
            target_device = next(layer_module.parameters()).device
        except StopIteration:
            target_device = hooked_model.device

        u_l_dev = u_l.to(device=target_device, dtype=torch.float32)
        second_dir_dev = second_dir_global.to(device=target_device, dtype=torch.float32)

        if mode == "angular":
            # Tính hệ cơ sở trực chuẩn (b1, b2) và vector đã quay ở FP32, rồi cast 1 lần về dtype của model
            b1 = u_l_dev / (torch.norm(u_l_dev, dim=-1, keepdim=True) + 1e-8)
            b2 = second_dir_dev - torch.sum(second_dir_dev * b1, dim=-1, keepdim=True) * b1
            b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)

            theta = math.radians(target_degree)
            rot_comp = math.cos(theta) * b1 + math.sin(theta) * b2

            b1_pre = b1.to(device=target_device, dtype=hooked_model.torch_dtype)
            b2_pre = b2.to(device=target_device, dtype=hooked_model.torch_dtype)
            rot_pre = rot_comp.to(device=target_device, dtype=hooked_model.torch_dtype)

            def make_angular_hook(b1_vec, b2_vec, rot_vec):
                def hook_fn(module, input, output):
                    hidden = output[0] if isinstance(output, tuple) else output

                    b1_c = b1_vec.to(device=hidden.device, dtype=hidden.dtype) if (b1_vec.device != hidden.device or b1_vec.dtype != hidden.dtype) else b1_vec
                    b2_c = b2_vec.to(device=hidden.device, dtype=hidden.dtype) if (b2_vec.device != hidden.device or b2_vec.dtype != hidden.dtype) else b2_vec
                    rot_c = rot_vec.to(device=hidden.device, dtype=hidden.dtype) if (rot_vec.device != hidden.device or rot_vec.dtype != hidden.dtype) else rot_vec

                    # Chiếu Rank-2 lên mặt phẳng 2D {b1, b2}
                    c1 = torch.matmul(hidden, b1_c).unsqueeze(-1)
                    c2 = torch.matmul(hidden, b2_c).unsqueeze(-1)
                    Px = c1 * b1_c + c2 * b2_c
                    # Tính norm bằng hypot ở float32 để tránh tràn số FP16 khi |c1| > 255
                    scale = torch.hypot(c1.float(), c2.float()).to(dtype=hidden.dtype)

                    if adaptive:
                        # Chỉ xoay những token có hình chiếu dương dọc theo hướng hại
                        mask = c1 > 0
                        hidden = hidden + mask * (scale * rot_c - Px)
                    else:
                        hidden = hidden - Px + scale * rot_c

                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            hooked_model.add_hook(
                layer,
                make_angular_hook(b1_pre, b2_pre, rot_pre),
            )

        elif mode == "euclidean":
            u_norm = u_l_dev / (torch.norm(u_l_dev) + 1e-8)
            u_pre = u_norm.to(device=target_device, dtype=hooked_model.torch_dtype)

            def make_euclidean_hook(direction, steer_strength):
                def hook_fn(module, input, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    dir_curr = direction.to(device=hidden.device, dtype=hidden.dtype) if (direction.device != hidden.device or direction.dtype != hidden.dtype) else direction
                    # Dịch chuyển Euclidean: h <- h - strength * u
                    hidden = hidden - steer_strength * dir_curr.unsqueeze(0).unsqueeze(0)
                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            hooked_model.add_hook(layer, make_euclidean_hook(u_pre, strength))

