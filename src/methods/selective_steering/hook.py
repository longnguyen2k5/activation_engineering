"""
src/methods/selective_steering/hook.py
Trình quản lý hook (Hook Manager) cho Selective Steering.
Đăng ký forward hooks vào các submodule normalization được chọn trong suốt quá trình sinh (Generation).
"""

from typing import Any, Callable, Dict, List, Optional
import torch
from torch import nn

from .selective_operator import SelectiveSteeringOperator


class SelectiveSteeringHookManager:
    """
    Quản lý việc gắn/tháo forward hook cho Selective Steering trên mô hình Transformer.
    """

    def __init__(
        self,
        model: nn.Module,
        steering_operator: SelectiveSteeringOperator,
    ):
        self.model = model
        self.operator = steering_operator
        self.hooks: List[Any] = []
        self.current_theta: float = 0.0
        self.enabled: bool = True

    def _create_hook(self, layer_name: str) -> Callable:
        """Tạo hàm hook áp dụng can thiệp cho một submodule cụ thể."""
        def hook_fn(module, input, output):
            if not self.enabled:
                return output

            is_tuple = isinstance(output, tuple)
            hidden_states = output[0] if is_tuple else output
            rest = output[1:] if is_tuple else None

            # Áp dụng toán tử quay bảo toàn norm
            steered = self.operator.steer_activation(
                hidden_states,
                theta=self.current_theta,
                layer_name=layer_name,
            )

            if is_tuple:
                return (steered,) + rest
            return steered

        return hook_fn

    def register_hooks(self, theta: float = 0.0) -> None:
        """
        Đăng ký forward hooks vào các submodule normalization nằm trong layer mask.
        """
        self.remove_hooks()
        self.current_theta = float(theta)

        selected_layers = set(self.operator.get_selected_layers())
        module_dict = dict(self.model.named_modules())

        for name in selected_layers:
            if name in module_dict:
                mod = module_dict[name]
                handle = mod.register_forward_hook(self._create_hook(name))
                self.hooks.append(handle)
            else:
                print(f"[CẢNH BÁO] Không tìm thấy submodule '{name}' trong mô hình.")

    def set_theta(self, theta: float) -> None:
        """Cập nhật góc quay mà không cần gỡ/gắn lại hook."""
        self.current_theta = float(theta)

    def remove_hooks(self) -> None:
        """Gỡ bỏ toàn bộ forward hooks đã đăng ký."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
