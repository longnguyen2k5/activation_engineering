"""
src/methods/refusal_direction/vector_calculator.py
Tính toán Refusal Vector r từ hiệu số trung bình kích hoạt (Difference-in-Means).
Công thức chuẩn:
    r_l = (mean(H_harmful_l) - mean(H_benign_l)) / ||mean(H_harmful_l) - mean(H_benign_l)||_2
"""

import torch


def compute_refusal_vectors(
    H_harmful: torch.Tensor,
    H_benign: torch.Tensor,
    normalize: bool = True,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Tính toán vector từ chối r cho tất cả các layer.

    Args:
        H_harmful: Tensor kích hoạt độc hại [num_harmful, num_layers, hidden_dim].
        H_benign: Tensor kích hoạt lành tính [num_benign, num_layers, hidden_dim].
        normalize: Có chuẩn hóa L2 về độ dài bằng 1 hay không (mặc định True).
        device: Thiết bị tính toán ("cpu" hoặc "cuda").

    Returns:
        Tensor refusal_vector có kích thước [num_layers, hidden_dim].
    """
    if H_harmful.shape[1:] != H_benign.shape[1:]:
        raise ValueError(
            f"Kích thước layer và hidden_dim không khớp: "
            f"Harmful {list(H_harmful.shape[1:])} vs Benign {list(H_benign.shape[1:])}"
        )

    H_h = H_harmful.to(device)
    H_b = H_benign.to(device)

    # 1. Tính trung bình kích hoạt theo từng layer
    mean_harmful = H_h.mean(dim=0)  # [num_layers, hidden_dim]
    mean_benign = H_b.mean(dim=0)   # [num_layers, hidden_dim]

    # 2. Hiệu số biểu diễn
    diff = mean_harmful - mean_benign  # [num_layers, hidden_dim]

    # 3. Chuẩn hóa L2 norm
    if normalize:
        norms = torch.norm(diff, dim=-1, keepdim=True)
        # Tránh chia cho 0
        norms = torch.clamp(norms, min=1e-8)
        refusal_vectors = diff / norms
    else:
        refusal_vectors = diff

    return refusal_vectors.cpu()

