import torch
from src.methods.alpha_steering.const import *
from src.methods.alpha_steering.null_space import (
    compute_null_space_projection,
    solve_ridge_regression,
)


class SteeringMatrixCalculator:
    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.config = get_alpha_steer_config(model_name)
        self.device = device

    def calculate(
        self,
        H_harmful: torch.Tensor,
        H_benign: torch.Tensor,
        refusal_vector: torch.Tensor,
        lambda_reg: float = 1e-3,
    ) -> torch.Tensor:
        num_layers, D = refusal_vector.shape
        steering_matrix = torch.zeros(
            num_layers, D, D, dtype=torch.float32, device=self.device
        )

        for layer, ratio in self.config:
            print(
                f"[Steering Calculator] Đang xử lý Tầng {layer:02d} (nullspace_ratio = {ratio:.2f}, lambda = {lambda_reg})..."
            )

            h_b = H_benign[:, layer, :].to(
                self.device
            )  # shape: (num_samples, hidden_dim)
            h_h = H_harmful[:, layer, :].to(
                self.device
            )  # shape: (num_samples, hidden_dim)
            refusal_vec_l = refusal_vector[layer].to(
                self.device
            )  # shape: (hidden_dim,)

            P_l = compute_null_space_projection(
                h_b, null_space_ratio=ratio
            )  # shape: (hidden_dim, hidden_dim)
            delta_l = solve_ridge_regression(
                H_harmful_layer=h_h,
                P_layer=P_l,
                refusal_vector=refusal_vec_l,
                lambda_reg=lambda_reg,
            )  # shape: (hidden_dim, hidden_dim)

            W_l = P_l @ delta_l  # shape: (hidden_dim, hidden_dim)
            steering_matrix[layer] = W_l

            del h_b, h_h, refusal_vec_l, P_l, delta_l, W_l  # Free up memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # Clear GPU cache to prevent memory issues

        return steering_matrix
