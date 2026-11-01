import torch
from src.models.hooked_model import HookedModel


def apply_adaptive_steering(
    hooked_model: HookedModel,
    steering_matrix: torch.Tensor,  # num_layers, hidden_dim, hidden_dim
    strength: float = 1.0,
    layers: list[int] | None = None,
):
    """
    Gắn hook can thiệp thích ứng AlphaSteer vào các layer mục tiêu.
    Hỗ trợ hoàn hảo môi trường Multi-GPU (ví dụ 2x T4 với device_map='auto').
    """
    target_layers = (
        layers if layers is not None else list(range(len(hooked_model.layers)))
    )

    for layer in target_layers:
        layer_module = hooked_model.layers[layer]
        # Tìm device thực tế của layer này trong cấu hình Multi-GPU
        try:
            target_device = next(layer_module.parameters()).device
        except StopIteration:
            target_device = hooked_model.device

        W_l = steering_matrix[layer].to(
            device=target_device, dtype=hooked_model.torch_dtype
        )  # hidden_dim, hidden_dim

        def make_hook(W):
            def hook_fn(module, input, output):
                hidden = (
                    output[0] if isinstance(output, tuple) else output
                )  # batch_size, seq_len, hidden_dim

                if (
                    hidden.shape[1] > 1
                    and hooked_model.tokenizer.padding_side == "left"
                ):
                    last_token_hidden = hidden[:, -1, :]  # batch_size, hidden_dim
                    additional_vector = last_token_hidden @ W  # batch_size, hidden_dim
                    hidden = hidden + strength * additional_vector.unsqueeze(1)

                return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

            return hook_fn

        hooked_model.add_hook(layer, make_hook(W_l))
