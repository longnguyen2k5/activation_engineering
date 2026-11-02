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
    if strength == 0.0:
        return

    target_layers = (
        layers if layers is not None else list(range(len(hooked_model.layers)))
    )

    for layer in target_layers:
        if layer >= steering_matrix.shape[0]:
            continue
        if torch.all(steering_matrix[layer] == 0):
            continue

        layer_module = hooked_model.layers[layer]
        try:
            target_device = next(layer_module.parameters()).device
        except StopIteration:
            target_device = hooked_model.device

        W_l = steering_matrix[layer].to(
            device=target_device, dtype=hooked_model.torch_dtype
        )  # hidden_dim, hidden_dim

        def make_hook(W, current_strength):
            def hook_fn(module, input, output):
                hidden = (
                    output[0] if isinstance(output, tuple) else output
                )  # batch_size, seq_len, hidden_dim

                if (
                    current_strength != 0.0
                    and hidden.shape[1] > 1
                    and hooked_model.tokenizer.padding_side == "left"
                ):
                    W_cur = (
                        W.to(device=hidden.device, dtype=hidden.dtype)
                        if (W.device != hidden.device or W.dtype != hidden.dtype)
                        else W
                    )
                    last_token_hidden = hidden[:, -1, :]  # batch_size, hidden_dim
                    additional_vector = last_token_hidden @ W_cur  # batch_size, hidden_dim
                    hidden = hidden + current_strength * additional_vector.unsqueeze(1)

                return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

            return hook_fn

        hooked_model.add_hook(layer, make_hook(W_l, strength))
