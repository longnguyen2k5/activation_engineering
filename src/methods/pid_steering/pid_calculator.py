"""
src/methods/pid_steering/pid_calculator.py
Tính toán ma trận vector PID Steering (ICLR 2026) theo hai cơ chế:
1. compute_pid_vectors_causal: Vòng lặp kín tuần tự (Causal Closed-Loop Feedback) - Chuẩn theo bài báo.
2. compute_pid_vectors_fast: Tính toán đại số ma trận offline siêu tốc từ embeddings có sẵn.
"""

import logging
import torch
from torch import nn
from tqdm import tqdm
from sklearn.decomposition import PCA

from src.methods.pid_steering.const import (
    PID_KP_DEFAULT,
    PID_KI_DEFAULT,
    PID_KD_DEFAULT,
)
from src.models.hooked_model import HookedModel

logger = logging.getLogger(__name__)


def compute_pca_second_basis(vectors: torch.Tensor) -> torch.Tensor:
    """
    Tính vector thành phần chính thứ nhất (1st Principal Component) từ ma trận vector các tầng.
    Dùng làm vector cơ sở thứ hai (second_direction) cho mặt phẳng xoay góc 2D của Angular Steering.

    Args:
        vectors: Tensor kích thước [num_layers, hidden_dim].

    Returns:
        Tensor kích thước [hidden_dim] đã chuẩn hóa L2 norm = 1.
    """
    vectors_np = vectors.detach().cpu().float().numpy()
    pca = PCA(n_components=1)
    pca.fit(vectors_np)
    second_dir = torch.from_numpy(pca.components_[0]).float()
    second_dir = second_dir / (torch.norm(second_dir) + 1e-8)
    return second_dir


def compute_pid_vectors_fast(
    H_harmful: torch.Tensor,
    H_benign: torch.Tensor,
    kp: float = PID_KP_DEFAULT,
    ki: float = PID_KI_DEFAULT,
    kd: float = PID_KD_DEFAULT,
    normalize: bool = True,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """
    Tính vector PID Steering từ 2 file embeddings có sẵn (Open-loop Fast Mode).
    Thời gian thực thi < 1 giây.

    Args:
        H_harmful: Tensor kích hoạt độc hại [num_harmful, num_layers, hidden_dim].
        H_benign: Tensor kích hoạt lành tính [num_benign, num_layers, hidden_dim].
        kp, ki, kd: Các hệ số khuếch đại PID.
        normalize: Có chuẩn hóa L2 norm trước khi trừ hay không.
        device: Thiết bị tính toán ("cpu" hoặc "cuda").

    Returns:
        Dictionary chứa:
            - "pid_vectors": [num_layers, hidden_dim]
            - "first_direction": [num_layers, hidden_dim] (chuẩn hóa L2)
            - "second_direction": [hidden_dim] (thành phần chính PCA)
    """
    H_h = H_harmful.to(device=device, dtype=torch.float32)
    H_b = H_benign.to(device=device, dtype=torch.float32)

    # 1. Tính vector trung bình tại mỗi tầng
    mu_h = H_h.mean(dim=0)  # [num_layers, hidden_dim]
    mu_b = H_b.mean(dim=0)  # [num_layers, hidden_dim]

    if normalize:
        mu_h = mu_h / (torch.norm(mu_h, dim=-1, keepdim=True) + 1e-8)
        mu_b = mu_b / (torch.norm(mu_b, dim=-1, keepdim=True) + 1e-8)

    # 2. Sai số thô: r(l) = mu_h(l) - mu_b(l)
    r = mu_h - mu_b  # [num_layers, hidden_dim]

    # 3. Tính toán các thành phần PID
    prefix_sum = torch.cumsum(r, dim=0)  # Khâu Tích phân I: tổng tích lũy từ tầng 0 đến l
    shifted_r = r.roll(1, dims=0)
    shifted_r[0] = r[0]
    diff = r - shifted_r                 # Khâu Vi phân D: độ biến thiên r(l) - r(l-1)

    # u(l) = kp * r(l) + ki * sum(r) + kd * diff(r)
    u = kp * r + ki * prefix_sum + kd * diff  # [num_layers, hidden_dim]

    # 4. Chuẩn hóa L2 cho first_direction và tính second_direction qua PCA
    first_dir = u / (torch.norm(u, dim=-1, keepdim=True) + 1e-8)
    second_dir = compute_pca_second_basis(first_dir)

    return {
        "pid_vectors": u.cpu(),
        "first_direction": first_dir.cpu(),
        "second_direction": second_dir.cpu(),
        "raw_refusal": r.cpu(),
    }


def compute_pid_vectors_causal(
    hooked_model: HookedModel,
    harmful_embeds: torch.Tensor,
    benign_prompts: list[str],
    kp: float = PID_KP_DEFAULT,
    ki: float = PID_KI_DEFAULT,
    kd: float = PID_KD_DEFAULT,
    target_layers: list[int] | None = None,
    batch_size: int = 8,
    max_prompt_length: int | None = None,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """
    Tính vector PID Steering theo cơ chế Causal Closed-Loop Feedback (Chuẩn bài báo ICLR 2026).
    
    Quy trình:
    1. Lấy ma trận trung bình tham chiếu mu_harmful[0..L-1] từ harmful_embeds (tập mục tiêu cố định).
    2. Duyệt tuần tự qua từng layer l = 1 -> L-1:
       - Gắn tất cả các hook can thiệp đã tính được ở các tầng trước (1..l-1) vào mô hình.
       - Cho mô hình forward tập benign_prompts qua mạng để trích xuất activation thực tế h_steered(l).
       - Tính sai số e(l) = mu_harmful(l) - mean(h_steered(l)).
       - Tính các thành phần I(l) = sum(e) và D(l) = e(l) - e(l-1).
       - Tính u(l) = kp*e(l) + ki*I(l) + kd*D(l).
       - Lưu u(l) và đăng ký hook cho tầng l để tầng l+1 tiếp tục chịu ảnh hưởng.
    """
    total_layers = len(hooked_model.layers)
    hidden_dim = hooked_model.hidden_dim
    layers_to_steer = (
        target_layers if target_layers is not None else list(range(1, total_layers))
    )

    logger.info(
        f"Khởi chạy Causal Closed-Loop PID Steering trên {len(layers_to_steer)} tầng: "
        f"{layers_to_steer[0]} -> {layers_to_steer[-1]}"
    )

    # 1. Chuẩn bị ma trận tham chiếu Harmful mục tiêu mu_harmful [total_layers, hidden_dim]
    if harmful_embeds.ndim == 3:
        mu_harmful = harmful_embeds.to(torch.float32).mean(dim=0)
    else:
        mu_harmful = harmful_embeds.to(torch.float32)

    mu_harmful = mu_harmful / (torch.norm(mu_harmful, dim=-1, keepdim=True) + 1e-8)
    mu_harmful = mu_harmful.to(device=hooked_model.device)

    # Khởi tạo lưu trữ kết quả
    pid_vectors = torch.zeros(total_layers, hidden_dim, dtype=torch.float32)
    errors = torch.zeros(total_layers, hidden_dim, dtype=torch.float32)
    active_directions: dict[int, torch.Tensor] = {}

    hooked_model.model.eval()

    # 2. Vòng lặp kín qua từng tầng l
    progress_bar = tqdm(layers_to_steer, desc="Causal Closed-Loop PID Steering")
    for l in progress_bar:
        # Gắn các hook của các tầng trước vào model
        hooked_model.remove_hooks()
        for prev_layer, prev_u in active_directions.items():
            layer_module = hooked_model.layers[prev_layer]
            try:
                mod_dev = next(layer_module.parameters()).device
            except StopIteration:
                mod_dev = hooked_model.device

            u_prev = prev_u.to(device=mod_dev, dtype=hooked_model.torch_dtype)

            def make_hook(u_vec):
                def hook_fn(module, input, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    # Thêm vector u vào token cuối cùng hoặc broadcast (bảo đảm đồng bộ device/dtype)
                    u_norm = u_vec.to(device=hidden.device, dtype=hidden.dtype)
                    u_norm = u_norm / (torch.norm(u_norm) + 1e-8)
                    hidden = hidden - u_norm.unsqueeze(0).unsqueeze(0)
                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
                return hook_fn

            hooked_model.add_hook(prev_layer, make_hook(u_prev))

        # Trích xuất activation tại tầng l trên tập benign_prompts dưới sự can thiệp của các tầng trước
        target_module = hooked_model.layers[l]
        captured_acts = []

        def capture_hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Lấy token cuối cùng (token đại diện ngữ cảnh)
            last_tok = hidden[:, -1, :].detach().cpu().to(torch.float32)
            captured_acts.append(last_tok)

        handle = target_module.register_forward_hook(capture_hook)

        # Forward benign prompts qua mô hình theo batch (KHÔNG truncation)
        with torch.no_grad():
            for i in range(0, len(benign_prompts), batch_size):
                batch_prompts = benign_prompts[i : i + batch_size]
                prev_len = len(captured_acts)
                try:
                    inputs = hooked_model.tokenizer(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                    hooked_model.model(**inputs)
                except torch.cuda.OutOfMemoryError:
                    captured_acts = captured_acts[:prev_len]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    for single_prompt in batch_prompts:
                        single_inputs = hooked_model.tokenizer(
                            [single_prompt],
                            return_tensors="pt",
                            padding=True,
                            truncation=False,
                        )
                        single_inputs = {k: v.to(hooked_model.device) for k, v in single_inputs.items()}
                        hooked_model.model(**single_inputs)
                        del single_inputs
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

        handle.remove()

        # Tính mean activation thực tế tại tầng l: h_steered
        all_acts = torch.cat(captured_acts, dim=0)  # [num_samples, hidden_dim]
        # Chuẩn hóa L2 rồi lấy mean
        all_acts_norm = all_acts / (torch.norm(all_acts, dim=-1, keepdim=True) + 1e-8)
        mu_benign_steered = all_acts_norm.mean(dim=0).to(device=hooked_model.device)

        # Tính sai số tức thời: e(l) = mu_harmful(l) - mu_benign_steered
        e_l = mu_harmful[l] - mu_benign_steered
        errors[l] = e_l.cpu()

        # Tính khâu Tích phân I và Vi phân D
        int_comp = torch.sum(errors[1 : l + 1], dim=0)  # Tích phân từ tầng 1 đến tầng l
        der_comp = errors[l] - errors[l - 1] if l > 1 else torch.zeros_like(e_l.cpu())

        # Tính vector PID u(l)
        u_l = kp * e_l.cpu() + ki * int_comp + kd * der_comp
        pid_vectors[l] = u_l
        active_directions[l] = u_l

        progress_bar.set_postfix({"layer": l, "u_norm": f"{torch.norm(u_l).item():.4f}"})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Dọn dẹp hook tạm thời
    hooked_model.remove_hooks()

    # Tính first_direction và second_direction PCA
    first_dir = pid_vectors / (torch.norm(pid_vectors, dim=-1, keepdim=True) + 1e-8)
    second_dir = compute_pca_second_basis(first_dir[layers_to_steer])

    return {
        "pid_vectors": pid_vectors,
        "first_direction": first_dir,
        "second_direction": second_dir,
        "errors": errors,
    }

