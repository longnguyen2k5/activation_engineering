"""
src/methods/phase_pid_steering/hook.py
Triển khai Hook can thiệp Phase-Aware PID Steering (tách biệt hoàn toàn khỏi pid_steering gốc).
Chỉ gắn hook xoay 2D Rank-2 (hoặc Euclidean) lên đúng dải tầng mục tiêu (mặc định L1..L22).
"""

import math
from typing import Any, Union
import torch

from src.methods.phase_pid_steering.const import get_phase_pid_steering_layers
from src.methods.phase_pid_steering.pid_calculator import compute_pca_second_basis
from src.models.hooked_model import HookedModel


def apply_phase_pid_steering(
    hooked_model: HookedModel,
    steering_data: Union[dict[str, Any], torch.Tensor],
    target_degree: float = 0.0,
    strength: float = 1.0,
    mode: str = "angular",
    layers: list[int] | None = None,
    adaptive: bool = True,
    recompute_pca_for_layers: bool = True,
) -> list[int]:
    """
    Đăng ký hook can thiệp Phase-Aware PID Steering vào HookedModel.
    Trả về danh sách các tầng thực sự đã gắn hook.
    """
    if mode == "angular" and target_degree == 0.0:
        return []
    if mode == "euclidean" and strength == 0.0:
        return []

    saved_layers: list[int] | None = None
    if isinstance(steering_data, dict):
        pid_vectors = steering_data.get("pid_vectors", steering_data.get("first_direction"))
        first_directions = steering_data.get("first_direction", None)
        second_dir_global = steering_data.get("second_direction", None)
        if steering_data.get("target_layers") is not None:
            saved_layers = [int(x) for x in steering_data["target_layers"]]
    else:
        pid_vectors = steering_data
        first_directions = None
        second_dir_global = None

    total_layers = len(hooked_model.layers)
    model_name = getattr(hooked_model, "model_name", "qwen2.5")

    if layers is not None:
        target_layers = [int(l) for l in layers if 0 <= int(l) < min(total_layers, pid_vectors.shape[0])]
    elif saved_layers is not None:
        target_layers = [int(l) for l in saved_layers if 0 <= int(l) < min(total_layers, pid_vectors.shape[0])]
    else:
        target_layers = get_phase_pid_steering_layers(model_name, total_layers)

    active_layers = [l for l in target_layers if not torch.all(pid_vectors[l] == 0)]
    if not active_layers:
        return []

    # Tái tính second_direction bằng PCA chỉ trên active_layers nếu thiếu hoặc tập tầng khác với metadata đã lưu
    need_recompute_pca = (
        second_dir_global is None
        or (
            recompute_pca_for_layers
            and saved_layers is not None
            and sorted(active_layers) != sorted(saved_layers)
        )
    )
    if need_recompute_pca:
        if first_directions is not None:
            basis_src = first_directions[active_layers]
        else:
            raw_sub = pid_vectors[active_layers].float()
            basis_src = raw_sub / (torch.norm(raw_sub, dim=-1, keepdim=True) + 1e-8)
        second_dir_global = compute_pca_second_basis(basis_src)

    registered_layers: list[int] = []
    for layer in active_layers:
        u_l = pid_vectors[layer]
        layer_module = hooked_model.layers[layer]
        try:
            target_device = next(layer_module.parameters()).device
        except StopIteration:
            target_device = hooked_model.device

        u_l_dev = u_l.to(device=target_device, dtype=torch.float32)
        second_dir_dev = second_dir_global.to(device=target_device, dtype=torch.float32)

        if mode == "angular":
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

                    c1 = torch.matmul(hidden, b1_c).unsqueeze(-1)
                    c2 = torch.matmul(hidden, b2_c).unsqueeze(-1)
                    Px = c1 * b1_c + c2 * b2_c
                    scale = torch.hypot(c1.float(), c2.float()).to(dtype=hidden.dtype)

                    if adaptive:
                        mask = c1 > 0
                        hidden = hidden + mask * (scale * rot_c - Px)
                    else:
                        hidden = hidden - Px + scale * rot_c

                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            hooked_model.add_hook(layer, make_angular_hook(b1_pre, b2_pre, rot_pre))
            registered_layers.append(layer)

        elif mode == "euclidean":
            u_norm = u_l_dev / (torch.norm(u_l_dev) + 1e-8)
            u_pre = u_norm.to(device=target_device, dtype=hooked_model.torch_dtype)

            def make_euclidean_hook(direction, steer_strength):
                def hook_fn(module, input, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    dir_curr = direction.to(device=hidden.device, dtype=hidden.dtype) if (direction.device != hidden.device or direction.dtype != hidden.dtype) else direction
                    hidden = hidden - steer_strength * dir_curr.unsqueeze(0).unsqueeze(0)
                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            hooked_model.add_hook(layer, make_euclidean_hook(u_pre, strength))
            registered_layers.append(layer)

    return registered_layers
