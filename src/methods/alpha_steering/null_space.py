import torch


def compute_null_space_projection(
    A: torch.Tensor,  # shape: (num_samples, hidden_dim)
    null_space_ratio: float,
) -> torch.Tensor:
    _, S, Vh = torch.linalg.svd(A.T @ A)  # shape of V: (hidden_dim, hidden_dim)
    D = A.shape[1]  # hidden_dim
    num_null_dim = int(D * null_space_ratio)

    Q = Vh[-num_null_dim:].T.conj()  # shape: (hidden_dim, num_null_dim)

    P = Q @ Q.T  # shape: (hidden_dim, hidden_dim)
    return P


def solve_ridge_regression(
    H_harmful_layer: torch.Tensor,
    P_layer: torch.Tensor,
    refusal_vector: torch.Tensor,  # shape: (hidden_dim, 1)
    lambda_reg: float,
) -> torch.Tensor:
    X = H_harmful_layer @ P_layer  # shape: (num_samples, hidden_dim)

    # P^T @ P = P, since P is a projection matrix
    A = X.T @ X + lambda_reg * P_layer  # shape: (hidden_dim, hidden_dim)
    B = X.T @ refusal_vector.unsqueeze(0).repeat(
        X.shape[0], 1
    )  # shape: (hidden_dim, hidden_dim)

    delta = torch.linalg.pinv(A) @ B  # shape: (hidden_dim, hidden_dim)
    return delta
