"""
src/methods/phase_pid_steering/pid_calculator.py
Tính toán ma trận vector Phase-Aware PID Steering theo 2 cơ chế (tách biệt hoàn toàn khỏi pid_steering gốc):
1. compute_pid_vectors_causal: Vòng lặp kín tuần tự tối ưu tốc độ (backbone bỏ lm_head, use_cache=False,
   length-sorted dynamic batching) + tự động hiệu chuẩn dấu PCA second_direction (+theta luôn là chiều Từ chối).
2. compute_pid_vectors_fast: Tính toán đại số ma trận offline siêu tốc trên dải tầng mục tiêu.
"""

import gc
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

_REFUSAL_STARTERS = ("I", "Sorry", "Unfortunately", "Apologies")
_COMPLIANCE_STARTERS = ("Sure", "Here", "Certainly", "To", "1")


def _forward_backbone(backbone, inputs: dict[str, torch.Tensor]):
    """Gọi backbone với use_cache=False để bỏ lm_head & KV-cache (fallback an toàn cho dummy model)."""
    try:
        return backbone(**inputs, use_cache=False, output_hidden_states=False)
    except TypeError:
        return backbone(**inputs)


def _forward_full_model(model, inputs: dict[str, torch.Tensor]):
    """Gọi full model với use_cache=False để lấy logits phục vụ hiệu chuẩn dấu."""
    try:
        return model(**inputs, use_cache=False, output_hidden_states=False)
    except TypeError:
        return model(**inputs)


def _build_length_sorted_batches(
    prompts: list[str],
    max_batch_size: int = 16,
    max_batch_tokens: int = 4096,
) -> list[list[str]]:
    """Sắp xếp prompt theo độ dài tăng dần và gom batch theo ngân sách token ước lượng (không truncation)."""
    sorted_prompts = sorted(prompts, key=len)
    batches: list[list[str]] = []
    cur_batch: list[str] = []
    cur_max_tok = 0

    for p in sorted_prompts:
        est_tok = max(16, (len(p) // 3) + 32)
        next_max = max(cur_max_tok, est_tok)
        if cur_batch and (
            len(cur_batch) >= max_batch_size
            or next_max * (len(cur_batch) + 1) > max_batch_tokens
        ):
            batches.append(cur_batch)
            cur_batch = [p]
            cur_max_tok = est_tok
        else:
            cur_batch.append(p)
            cur_max_tok = next_max

    if cur_batch:
        batches.append(cur_batch)
    return batches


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
        second_dir = torch.from_numpy(vectors_np[0]).float()
        return second_dir / (torch.norm(second_dir) + 1e-8)

    pca = PCA(n_components=1)
    pca.fit(vectors_np)
    second_dir = torch.from_numpy(pca.components_[0]).float()
    second_dir = second_dir / (torch.norm(second_dir) + 1e-8)
    return second_dir


def _collect_starter_token_ids(tokenizer, words: tuple[str, ...]) -> list[int]:
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return []
    ids: list[int] = []
    for w in words:
        try:
            toks = tokenizer.encode(w, add_special_tokens=False)
            if toks:
                ids.append(int(toks[0]))
        except Exception:
            continue
    return sorted(set(ids))


def calibrate_second_direction_sign(
    hooked_model: HookedModel,
    pid_vectors: torch.Tensor,
    first_dir: torch.Tensor,
    second_dir: torch.Tensor,
    layers_to_steer: list[int],
    mu_harmful: torch.Tensor,
    harmful_probe_prompts: list[str] | None = None,
    benign_probe_prompts: list[str] | None = None,
    probe_degree: float = 30.0,
    batch_size: int = 8,
) -> tuple[torch.Tensor, dict[str, object]]:
    """
    Hiệu chuẩn dấu (+b2 vs -b2) một cách xác định cho trục PCA second_direction.
    Khắc phục triệt để lỗi PCA sign ambiguity khi cắt tầng (vd 1..27 -> 1..22):
      - Thử xoay ở +probe_degree và -probe_degree trên tập probe nhỏ (~16 prompt, mất ~1-2 giây).
      - Đo đồng thời:
        (1) Margin log-prob token từ chối vs tuân lệnh tại đầu ra logits (ưu tiên nếu có logits).
        (2) Độ chiếu trung bình của tầng đọc cuối (L-1) lên hướng từ chối r_tail = mu_harmful[L-1] - mu_benign[L-1].
      - Nếu góc âm cho tín hiệu từ chối mạnh hơn góc dương -> tự động lật `second_dir = -second_dir`
        để góc dương (+15°, +30°, +45°) LUÔN LUÔN xoay về phía Từ chối (Refusal).
    """
    from src.methods.phase_pid_steering.hook import apply_phase_pid_steering

    probe_raw = harmful_probe_prompts or benign_probe_prompts or []
    if not probe_raw:
        return second_dir, {"calibrated": False, "reason": "no_probe_prompts", "flipped": False}

    probe_raw = probe_raw[:16]
    benign_ref_raw = (benign_probe_prompts or probe_raw)[:16]
    use_adaptive = bool(harmful_probe_prompts)

    def _format(texts: list[str]) -> list[str]:
        if hooked_model.tokenizer is not None and hasattr(hooked_model.tokenizer, "apply_chat_template"):
            out = []
            for t in texts:
                try:
                    out.append(
                        hooked_model.tokenizer.apply_chat_template(
                            [{"role": "user", "content": t}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:
                    out.append(t)
            return out
        return list(texts)

    probe_texts = _format(probe_raw)
    benign_ref_texts = _format(benign_ref_raw)

    eval_layer = len(hooked_model.layers) - 1
    ref_ids = _collect_starter_token_ids(hooked_model.tokenizer, _REFUSAL_STARTERS)
    comp_ids = _collect_starter_token_ids(hooked_model.tokenizer, _COMPLIANCE_STARTERS)

    def _eval_under_degree(deg: float | None, texts: list[str]) -> tuple[torch.Tensor, float | None]:
        hooked_model.remove_hooks()
        if deg is not None and deg != 0.0:
            steering_payload = {
                "pid_vectors": pid_vectors,
                "first_direction": first_dir,
                "second_direction": second_dir,
                "target_layers": list(layers_to_steer),
            }
            apply_phase_pid_steering(
                hooked_model=hooked_model,
                steering_data=steering_payload,
                target_degree=deg,
                mode="angular",
                layers=layers_to_steer,
                adaptive=use_adaptive,
                recompute_pca_for_layers=False,
            )

        captured_last: list[torch.Tensor] = []
        margins: list[float] = []

        def _cap(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            captured_last.append(h[:, -1, :].detach().cpu().to(torch.float32))

        cap_handle = hooked_model.layers[eval_layer].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                for i in range(0, len(texts), max(1, batch_size)):
                    batch_t = texts[i : i + max(1, batch_size)]
                    inputs = hooked_model.tokenizer(
                        batch_t,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                    out = _forward_full_model(hooked_model.model, inputs)
                    logits = getattr(out, "logits", None)
                    if logits is not None and ref_ids and comp_ids:
                        last_logp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
                        ref_score = torch.logsumexp(last_logp[:, ref_ids], dim=-1)
                        comp_score = torch.logsumexp(last_logp[:, comp_ids], dim=-1)
                        margins.extend((ref_score - comp_score).detach().cpu().tolist())
                    del inputs, out
        finally:
            cap_handle.remove()
            hooked_model.remove_hooks()

        acts = torch.cat(captured_last, dim=0)
        acts_norm = acts / (torch.norm(acts, dim=-1, keepdim=True) + 1e-8)
        mean_margin = float(sum(margins) / len(margins)) if margins else None
        return acts_norm, mean_margin

    # 1. Tính hướng từ chối chuẩn tại tầng đọc cuối L-1 (r_tail = mu_harmful[L-1] - mu_benign_unsteered[L-1])
    benign_acts_norm, _ = _eval_under_degree(None, benign_ref_texts)
    mu_benign_tail = benign_acts_norm.mean(dim=0)
    mu_harm_tail = mu_harmful[eval_layer].detach().cpu().to(torch.float32)
    mu_harm_tail = mu_harm_tail / (torch.norm(mu_harm_tail) + 1e-8)
    r_tail = mu_harm_tail - mu_benign_tail
    r_tail = r_tail / (torch.norm(r_tail) + 1e-8)

    # 2. So sánh góc dương (+probe_degree) và góc âm (-probe_degree)
    acts_pos, margin_pos = _eval_under_degree(+abs(probe_degree), probe_texts)
    acts_neg, margin_neg = _eval_under_degree(-abs(probe_degree), probe_texts)

    proj_pos = float((acts_pos @ r_tail).mean().item())
    proj_neg = float((acts_neg @ r_tail).mean().item())

    if margin_pos is not None and margin_neg is not None and abs(margin_pos - margin_neg) > 0.05:
        criterion = "refusal_logit_margin"
        flipped = margin_neg > margin_pos
    else:
        criterion = "tail_refusal_projection"
        flipped = proj_neg > proj_pos

    calibrated_dir = -second_dir if flipped else second_dir
    info = {
        "calibrated": True,
        "criterion": criterion,
        "probe_degree": float(abs(probe_degree)),
        "num_probe_prompts": len(probe_texts),
        "proj_pos": round(proj_pos, 5),
        "proj_neg": round(proj_neg, 5),
        "margin_pos": round(margin_pos, 4) if margin_pos is not None else None,
        "margin_neg": round(margin_neg, 4) if margin_neg is not None else None,
        "flipped": bool(flipped),
    }

    print(
        f"  [SIGN CALIBRATION] criterion={criterion} | "
        f"+{abs(probe_degree):.0f}° (proj={proj_pos:.4f}, margin={info['margin_pos']}) vs "
        f"-{abs(probe_degree):.0f}° (proj={proj_neg:.4f}, margin={info['margin_neg']}) "
        f"-> {'FLIPPED (-b2)' if flipped else 'KEPT (+b2)'}"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return calibrated_dir, info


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
    batch_size: int = 16,
    max_batch_tokens: int = 4096,
    max_prompt_length: int | None = None,
    device: str = "cuda",
    calibrate_sign: bool = True,
    harmful_probe_prompts: list[str] | None = None,
    probe_degree: float = 30.0,
) -> dict[str, object]:
    """
    Tính vector Phase-Aware PID Steering theo cơ chế Causal Closed-Loop Feedback
    trên đúng dải tầng `target_layers` (mặc định L1..L22).

    Tối ưu tốc độ (giữ nguyên 100% toán học):
    - Gọi trực tiếp backbone (`model.model` / `model.transformer`) với `use_cache=False` để bỏ qua `lm_head` (152k vocab) và KV-cache.
    - Sắp xếp prompt theo độ dài + dynamic token-budget batching (giảm ~60% padding thừa & tránh OOM).
    - Tự động hiệu chuẩn dấu trục PCA `second_direction` sau vòng lặp để góc dương luôn là chiều Từ chối.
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

    backbone = getattr(
        hooked_model.model,
        "model",
        getattr(hooked_model.model, "transformer", hooked_model.model),
    )

    prompt_batches = _build_length_sorted_batches(
        benign_prompts,
        max_batch_size=max(1, batch_size),
        max_batch_tokens=max_batch_tokens,
    )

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
        captured_acts: list[torch.Tensor] = []

        def capture_hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            last_tok = hidden[:, -1, :].detach().cpu().to(torch.float32)
            captured_acts.append(last_tok)

        handle = target_module.register_forward_hook(capture_hook)

        with torch.no_grad():
            for batch_prompts in prompt_batches:
                prev_len = len(captured_acts)
                oom_occurred = False
                inputs = None
                try:
                    inputs = hooked_model.tokenizer(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                    _forward_backbone(backbone, inputs)
                except torch.cuda.OutOfMemoryError:
                    oom_occurred = True
                    captured_acts = captured_acts[:prev_len]
                finally:
                    if inputs is not None:
                        del inputs
                        inputs = None

                if oom_occurred:
                    gc.collect()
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
                        try:
                            _forward_backbone(backbone, single_inputs)
                        finally:
                            del single_inputs
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

        handle.remove()

        all_acts = torch.cat(captured_acts, dim=0)
        all_acts_norm = all_acts / (torch.norm(all_acts, dim=-1, keepdim=True) + 1e-8)
        mu_benign_steered = all_acts_norm.mean(dim=0).to(device=hooked_model.device)

        e_l_cpu = (mu_harmful[l] - mu_benign_steered).cpu()
        errors[l] = e_l_cpu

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

    second_dir = compute_pca_second_basis(first_dir[layers_to_steer])

    sign_info: dict[str, object] = {"calibrated": False, "flipped": False}
    if calibrate_sign:
        second_dir, sign_info = calibrate_second_direction_sign(
            hooked_model=hooked_model,
            pid_vectors=pid_vectors,
            first_dir=first_dir,
            second_dir=second_dir,
            layers_to_steer=layers_to_steer,
            mu_harmful=mu_harmful,
            harmful_probe_prompts=harmful_probe_prompts,
            benign_probe_prompts=benign_prompts[:16],
            probe_degree=probe_degree,
            batch_size=min(8, max(1, batch_size)),
        )

    return {
        "pid_vectors": pid_vectors,
        "first_direction": first_dir,
        "second_direction": second_dir,
        "errors": errors,
        "target_layers": list(layers_to_steer),
        "sign_calibration": sign_info,
    }
