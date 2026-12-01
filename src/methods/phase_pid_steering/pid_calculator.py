"""
src/methods/phase_pid_steering/pid_calculator.py
Tính toán ma trận vector Phase-Aware PID Steering theo 2 cơ chế (tách biệt hoàn toàn khỏi pid_steering gốc):
1. compute_pid_vectors_causal: Vòng lặp kín tuần tự (Causal Closed-Loop Feedback) trên dải tầng mục tiêu (mặc định L1..L22).
2. compute_pid_vectors_fast: Tính toán đại số ma trận offline siêu tốc trên dải tầng mục tiêu.
"""

import logging
import torch
from tqdm import tqdm
from sklearn.decomposition import PCA

from src.methods.phase_pid_steering.const import (
    PID_KP_DEFAULT,
    PID_KI_DEFAULT,
    PID_KD_DEFAULT,
    get_phase_pid_steering_layers,
)
from src.models.hooked_model import HookedModel

logger = logging.getLogger(__name__)


def compute_pca_second_basis(vectors: torch.Tensor) -> torch.Tensor:
    """
    Tính vector thành phần chính thứ nhất (1st Principal Component) từ ma trận vector của các tầng mục tiêu.
    Dùng làm vector cơ sở thứ hai (second_direction) cho mặt phẳng xoay góc 2D của Angular Steering.
    """
    vectors_np = vectors.detach().cpu().float().numpy()
    if vectors_np.ndim == 1:
        second_dir = torch.from_numpy(vectors_np).float()
        return second_dir / (torch.norm(second_dir) + 1e-8)
    if vectors_np.shape[0] < 2:
        # Fallback an toàn nếu chỉ chọn 1 tầng
        second_dir = torch.from_numpy(vectors_np[0]).float()
        return second_dir / (torch.norm(second_dir) + 1e-8)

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
    target_layers: list[int] | None = None,
    device: str = "cpu",
) -> dict[str, object]:
    """
    Tính vector Phase-Aware PID Steering từ 2 file embeddings có sẵn (Open-loop Fast Mode)
    chỉ trên dải tầng `target_layers` (mặc định L1..L22 trên Qwen2.5).
    """
    H_h = H_harmful.to(device=device, dtype=torch.float32)
    H_b = H_benign.to(device=device, dtype=torch.float32)

    mu_h = H_h.mean(dim=0)  # [num_layers, hidden_dim]
    mu_b = H_b.mean(dim=0)  # [num_layers, hidden_dim]

    if normalize:
        mu_h = mu_h / (torch.norm(mu_h, dim=-1, keepdim=True) + 1e-8)
        mu_b = mu_b / (torch.norm(mu_b, dim=-1, keepdim=True) + 1e-8)

    r = mu_h - mu_b  # [num_layers, hidden_dim]
    total_layers, hidden_dim = r.shape

    if target_layers is None:
        layers_to_steer = get_phase_pid_steering_layers("qwen2.5", total_layers)
    else:
        layers_to_steer = sorted({int(l) for l in target_layers if 0 <= int(l) < total_layers})
        if not layers_to_steer:
            raise ValueError("Danh sách target_layers rỗng hoặc ngoài phạm vi mô hình.")

    u = torch.zeros(total_layers, hidden_dim, dtype=torch.float32, device=device)
    first_dir = torch.zeros(total_layers, hidden_dim, dtype=torch.float32, device=device)
    running_sum = torch.zeros(hidden_dim, dtype=torch.float32, device=device)

    for idx, l in enumerate(layers_to_steer):
        r_l = r[l]
        running_sum = running_sum + r_l
        der_comp = r_l - r[layers_to_steer[idx - 1]] if idx > 0 else torch.zeros_like(r_l)
        u_l = kp * r_l + ki * running_sum + kd * der_comp
        u[l] = u_l
        first_dir[l] = u_l / (torch.norm(u_l) + 1e-8)

    second_dir = compute_pca_second_basis(first_dir[layers_to_steer])

    return {
        "pid_vectors": u.cpu(),
        "first_direction": first_dir.cpu(),
        "second_direction": second_dir.cpu(),
        "raw_refusal": r.cpu(),
        "target_layers": list(layers_to_steer),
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
) -> dict[str, object]:
    """
    Tính vector Phase-Aware PID Steering theo cơ chế Causal Closed-Loop Feedback
    trên đúng dải tầng `target_layers` (mặc định L1..L22, không đụng các tầng cuối L23..L27).
    """
    del max_prompt_length, device
    total_layers = len(hooked_model.layers)
    hidden_dim = hooked_model.hidden_dim
    model_name = getattr(hooked_model, "model_name", "qwen2.5")

    if target_layers is None:
        layers_to_steer = get_phase_pid_steering_layers(model_name, total_layers)
    else:
        layers_to_steer = sorted({int(l) for l in target_layers if 0 <= int(l) < total_layers})
        if not layers_to_steer:
            raise ValueError("Danh sách target_layers rỗng hoặc ngoài phạm vi mô hình.")

    logger.info(
        f"Khởi chạy Phase-Aware Causal Closed-Loop PID trên {len(layers_to_steer)} tầng: "
        f"{layers_to_steer[0]} -> {layers_to_steer[-1]}"
    )

    if harmful_embeds.ndim == 3:
        mu_harmful = harmful_embeds.to(torch.float32).mean(dim=0)
    else:
        mu_harmful = harmful_embeds.to(torch.float32)

    mu_harmful = mu_harmful / (torch.norm(mu_harmful, dim=-1, keepdim=True) + 1e-8)
    mu_harmful = mu_harmful.to(device=hooked_model.device)

    pid_vectors = torch.zeros(total_layers, hidden_dim, dtype=torch.float32)
    first_dir = torch.zeros(total_layers, hidden_dim, dtype=torch.float32)
    errors = torch.zeros(total_layers, hidden_dim, dtype=torch.float32)
    running_error_sum = torch.zeros(hidden_dim, dtype=torch.float32)
    active_directions: dict[int, torch.Tensor] = {}

    hooked_model.model.eval()

    progress_bar = tqdm(enumerate(layers_to_steer), total=len(layers_to_steer), desc="Phase-Aware Causal PID")
    for idx, l in progress_bar:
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
                    u_norm = u_vec.to(device=hidden.device, dtype=hidden.dtype)
                    u_norm = u_norm / (torch.norm(u_norm) + 1e-8)
                    hidden = hidden - u_norm.unsqueeze(0).unsqueeze(0)
                    return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

                return hook_fn

            hooked_model.add_hook(prev_layer, make_hook(u_prev))

        target_module = hooked_model.layers[l]
        captured_acts = []

        def capture_hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            last_tok = hidden[:, -1, :].detach().cpu().to(torch.float32)
            captured_acts.append(last_tok)

        handle = target_module.register_forward_hook(capture_hook)

        with torch.no_grad():
            for i in range(0, len(benign_prompts), batch_size):
                batch_prompts = benign_prompts[i : i + batch_size]
                prev_len = len(captured_acts)
                oom_occurred = False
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
                    oom_occurred = True
                    captured_acts = captured_acts[:prev_len]

                if oom_occurred:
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

        all_acts = torch.cat(captured_acts, dim=0)
        all_acts_norm = all_acts / (torch.norm(all_acts, dim=-1, keepdim=True) + 1e-8)
        mu_benign_steered = all_acts_norm.mean(dim=0).to(device=hooked_model.device)

        e_l_cpu = (mu_harmful[l] - mu_benign_steered).cpu()
        errors[l] = e_l_cpu

        # Tích phân I chỉ cộng dồn trên các tầng thuộc layers_to_steer; Vi phân D = 0 tại tầng mở đầu idx == 0
        running_error_sum = running_error_sum + e_l_cpu
        der_comp = e_l_cpu - errors[layers_to_steer[idx - 1]] if idx > 0 else torch.zeros_like(e_l_cpu)

        u_l = kp * e_l_cpu + ki * running_error_sum + kd * der_comp
        pid_vectors[l] = u_l
        first_dir[l] = u_l / (torch.norm(u_l) + 1e-8)
        active_directions[l] = u_l

        progress_bar.set_postfix({"layer": l, "u_norm": f"{torch.norm(u_l).item():.4f}"})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    hooked_model.remove_hooks()

    # Tính trục cơ sở thứ 2 (PCA) chỉ trên các tầng trong layers_to_steer
    second_dir = compute_pca_second_basis(first_dir[layers_to_steer])

    return {
        "pid_vectors": pid_vectors,
        "first_direction": first_dir,
        "second_direction": second_dir,
        "errors": errors,
        "target_layers": list(layers_to_steer),
    }
