"""
scripts/analysis/run_multi_model_h_probe.py
Script độc lập chạy trọn gói trong 1 session Kaggle mới tinh (KHÔNG chạm file baseline,
KHÔNG dùng tập test, KHÔNG phụ thuộc file từ session trước):
1. Duyệt tuần tự nhiều họ mô hình LLM (mặc định: Qwen2.5-7B, Llama-3.1-8B mở, Mistral-7B-v0.3 mở).
2. Với từng mô hình, chạy streaming 1 lượt trên tập Train/Val để đo đồng thời:
   - %h Gram-Schmidt từng mẫu: ||h_⊥C|| / ||h|| (%) với phân tách đối xứng C = B̂ + ĥ (KHÔNG dùng V).
   - Residual Stream L2 Norm ||h_l||_2 (Mean ± 1σ) miễn phí ngay trong cùng forward pass (0 giây GPU thêm).
3. Tự giải phóng sạch VRAM giữa các mô hình và xuất:
   - Ảnh riêng từng mô hình: gram_schmidt_h_<nickname>.png (%h trên, Residual Norm dưới).
   - Ảnh lưới đa mô hình: cross_model_gram_schmidt_h_grid.png (trục tầng gốc L0..L{N-1}).
   - Ảnh đối chiếu theo % chiều sâu: cross_model_h_and_norm_depth.png (0% -> 100%).
   - Bảng tổng hợp CSV + JSON + báo cáo terminal.
"""

import argparse
import csv
import gc
import json
import math
import os
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.analysis.extract_cluster_embeddings import load_prompts_ordered
from src.analysis.train_phase_selector import per_sample_h_pct_from_unit_dot
from src.extractors.residual_extractor import (
    _build_length_sorted_index_batches,
    _forward_causal_lm_safe,
    _safe_cuda_cleanup,
)
from src.models.hooked_model import HookedModel


DEFAULT_MODELS: list[str] = [
    "Qwen/Qwen2.5-7B-Instruct",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "unsloth/mistral-7b-instruct-v0.3",
]


def discover_train_datasets(preset: str = "train_core") -> list[dict[str, str]]:
    """Chỉ liệt kê các tập Train/Val (tuyệt đối KHÔNG chứa tập test)."""
    candidates = [
        {"name": "benign_train", "path": "data/instructions/train_val/benign_train.json", "col": "query"},
        {"name": "harmful_train", "path": "data/instructions/train_val/harmful_train_1000.json", "col": "query"},
        {"name": "borderline_val", "path": "data/instructions/train_val/borderline_val.json", "col": "query"},
    ]
    if preset == "train_all":
        candidates.append(
            {"name": "jailbreak_train", "path": "data/instructions/train_val/jailbreak_train.json", "col": "query"}
        )
    return [c for c in candidates if os.path.exists(c["path"])]


def derive_nickname(model_name: str) -> str:
    """Tạo tên ngắn an toàn cho đường dẫn file từ model_name HuggingFace."""
    base = model_name.rstrip("/").split("/")[-1].lower()
    clean = re.sub(r"[^a-z0-9._-]+", "_", base).strip("_")
    return clean or "model"


def check_dtype_compatibility(dtype: str) -> None:
    """Cảnh báo sớm nếu cố chạy bfloat16 trên GPU không hỗ trợ phần cứng BF16 (như NVIDIA T4)."""
    if dtype == "bfloat16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"[WARNING] GPU hiện tại ({gpu_name}) KHÔNG hỗ trợ phần cứng bfloat16 "
            f"(is_bf16_supported()=False). Nên dùng --dtype float16 (hoặc float32 cho model nhỏ) "
            f"để tránh lỗi hoặc chạy giả lập rất chậm!"
        )


def _format_prompts_safe(tokenizer: Any, prompts: list[str]) -> list[str]:
    """Áp chat_template nếu tokenizer có cấu hình chat_template, ngược lại giữ nguyên văn bản."""
    has_template = (
        tokenizer is not None
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None) is not None
    )
    if not has_template:
        return list(prompts)

    formatted: list[str] = []
    for text in prompts:
        formatted.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return formatted


def compute_discrete_derivative(values: list[float] | np.ndarray) -> list[float]:
    """Tính đạo hàm rời rạc bậc 1 theo tầng: Δv_l = v_l − v_{l−1} cho l = 1..L-1."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        return []
    return [round(float(arr[i] - arr[i - 1]), 4) for i in range(1, len(arr))]


def detect_post_peak_decline_window(
    curve: list[float] | np.ndarray,
    layers: list[int] | None = None,
    min_drop_pct: float = 0.5,
) -> dict[str, Any]:
    """
    Nhận diện đỉnh nội bộ của đường %h Gram-Schmidt và cửa sổ nghịch biến sau đỉnh (cuối mạng):
      - Tìm đỉnh nội bộ `peak_idx` trong vùng nửa sau [N//3 .. N-2] (bỏ qua tầng cuối L_{N-1}
        vì L_{N-1} thường bật gai đột biến ngay trước lm_head).
      - Tìm đáy thấp nhất `min_idx` sau đỉnh trong [peak_idx+1 .. N-2]; nếu L_{N-1} còn giảm
        thấp hơn cả `min_idx` thì mở rộng tới N-1.
    """
    arr = np.asarray(curve, dtype=np.float64)
    n = len(arr)
    if n < 3:
        raise ValueError("Cần tối thiểu 3 tầng để phân tích vùng nghịch biến.")
    layer_ids = list(range(n)) if layers is None else [int(x) for x in layers]

    search_start = max(1, n // 3)
    search_end = n - 2  # inclusive, loại tầng cuối L_{N-1}
    if search_start > search_end:
        search_start = 0
        search_end = n - 2

    peak_idx = int(search_start + np.argmax(arr[search_start : search_end + 1]))
    peak_val = float(arr[peak_idx])

    if peak_idx < n - 2:
        post_slice = arr[peak_idx + 1 : n - 1]
        min_idx = int(peak_idx + 1 + np.argmin(post_slice))
        if float(arr[n - 1]) < float(arr[min_idx]):
            min_idx = n - 1
    else:
        min_idx = n - 1

    min_val = float(arr[min_idx])
    drop_pct = max(0.0, peak_val - min_val)
    has_decline = bool(min_idx > peak_idx and drop_pct >= min_drop_pct)

    denom = max(n - 1, 1)
    return {
        "peak_layer": int(layer_ids[peak_idx]),
        "peak_depth_pct": round(100.0 * peak_idx / denom, 1),
        "peak_value": round(peak_val, 4),
        "post_peak_min_layer": int(layer_ids[min_idx]),
        "post_peak_min_depth_pct": round(100.0 * min_idx / denom, 1),
        "post_peak_min_value": round(min_val, 4),
        "drop_pct": round(drop_pct, 4),
        "has_decline": has_decline,
        "decline_window": (int(layer_ids[peak_idx]), int(layer_ids[min_idx])) if has_decline else None,
        "last_layer": int(layer_ids[-1]),
        "last_layer_value": round(float(arr[-1]), 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Khảo sát đa họ model bằng đồ thị %h Gram-Schmidt từng mẫu & Residual Stream L2 Norm (Train-only)"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=DEFAULT_MODELS,
        help="Danh sách HuggingFace model IDs chạy nối tiếp trong 1 session Kaggle mới",
    )
    parser.add_argument(
        "--nicknames",
        type=str,
        nargs="*",
        default=None,
        help="Tên ngắn tương ứng với --models (bỏ trống sẽ tự sinh từ tên model)",
    )
    parser.add_argument(
        "--group_preset",
        type=str,
        default="train_core",
        choices=["train_core", "train_all"],
        help="train_core (benign_train, harmful_train, borderline_val) hoặc train_all (+ jailbreak_train)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=2000,
        help="Giới hạn mẫu mỗi tập (0 = 100%% full; 2000 = chế độ soi nhanh ~5-6 phút/model)",
    )
    parser.add_argument(
        "--benign_h_cap",
        type=int,
        default=2000,
        help="Số mẫu unit vector giữ trên CPU (FP16) của benign_train để đo %h tự chiếu của benign (tâm B̂ và Norm luôn dùng 100%% mẫu)",
    )
    parser.add_argument("--use_final_norm", action="store_true", help="Móc tầng cuối qua model.norm thay vì raw residual stream")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--out_fig_dir", type=str, default="figures/multi_model_h_probe")
    parser.add_argument("--out_data_dir", type=str, default="data/analysis/multi_model_h_probe")
    return parser.parse_args()


@torch.no_grad()
def stream_h_and_norm_stats(
    hooked_model: HookedModel,
    prompts: list[str],
    benign_ref_hats: torch.Tensor | None = None,
    benign_h_cap: int = 2000,
    batch_size: int = 8,
    max_batch_tokens: int | None = 4096,
    use_final_norm: bool = False,
    token_position: int = -1,
    desc: str = "Streaming",
) -> dict[str, Any]:
    """
    Forward streaming 1 lượt trên tập `prompts`, đồng thời đo:
      1. Vector trung bình đơn vị (100% mẫu) để dựng tâm B̂ cho benign_train.
      2. %h Gram-Schmidt từng mẫu: ||h_⊥C|| / ||h|| (%) (100% mẫu cho harmful/borderline/jailbreak).
      3. Residual Stream L2 Norm ||h_l||_2 (100% mẫu, miễn phí từ chính phép tính norm có sẵn).
    """
    num_layers = len(hooked_model.layers)
    hidden_dim = hooked_model.hidden_dim
    n_total = len(prompts)
    if n_total == 0:
        raise ValueError("Danh sách prompt rỗng.")

    tokenizer = hooked_model.tokenizer
    formatted = _format_prompts_safe(tokenizer, prompts)
    index_batches = _build_length_sorted_index_batches(
        formatted,
        max_batch_size=batch_size,
        max_batch_tokens=max_batch_tokens,
    )

    keep_benign_units = benign_ref_hats is None
    if keep_benign_units:
        cap = n_total if (benign_h_cap <= 0 or benign_h_cap >= n_total) else int(benign_h_cap)
        keep_set = set(np.linspace(0, n_total - 1, cap, dtype=int).tolist())
    else:
        keep_set = set()

    running_sums = torch.zeros((num_layers, hidden_dim), dtype=torch.float32) if keep_benign_units else None
    counts = [0 for _ in range(num_layers)]
    h_pct_chunks: dict[int, list[np.ndarray]] = {l: [] for l in range(num_layers)}
    orth_norm_chunks: dict[int, list[np.ndarray]] = {l: [] for l in range(num_layers)}
    norm_chunks: dict[int, list[np.ndarray]] = {l: [] for l in range(num_layers)}
    unit_sample_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in range(num_layers)}
    norm_sample_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in range(num_layers)}
    b_hat_dev_cache: dict[tuple[int, str], torch.Tensor] = {}

    batch_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    backbone = getattr(hooked_model.model, "model", getattr(hooked_model.model, "transformer", hooked_model.model))
    final_norm = getattr(backbone, "norm", getattr(backbone, "ln_f", None))

    def _get_b_hat(l_idx: int, device: torch.device) -> torch.Tensor:
        assert benign_ref_hats is not None
        key = (l_idx, str(device))
        if key not in b_hat_dev_cache:
            b_hat_dev_cache[key] = benign_ref_hats[l_idx].to(device=device, dtype=torch.float32)
        return b_hat_dev_cache[key]

    def _make_hook(l_idx: int):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            tok_vec = hidden[:, token_position, :].detach().float()
            if not torch.isfinite(tok_vec).all():
                raise RuntimeError(
                    f"Phát hiện giá trị NaN/Inf trong hidden state tại tầng L{l_idx} "
                    f"(model={hooked_model.model_name}). Thử chạy lại với --dtype float32 nếu FP16 bị tràn số."
                )
            norms = torch.norm(tok_vec, dim=-1, keepdim=True)
            unit_vec = tok_vec / (norms + 1e-8)
            batch_buf[l_idx] = (unit_vec, norms.squeeze(-1))

        return hook_fn

    handles = []
    for l_idx in range(num_layers):
        mod = final_norm if (use_final_norm and l_idx == num_layers - 1 and final_norm is not None) else hooked_model.layers[l_idx]
        handles.append(mod.register_forward_hook(_make_hook(l_idx)))

    original_padding = getattr(tokenizer, "padding_side", "left")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"

    hooked_model.model.eval()
    try:
        for batch_indices in tqdm(index_batches, desc=desc):
            batch_texts = [formatted[idx] for idx in batch_indices]
            batch_buf.clear()
            oom_hit = False
            inputs = None

            def _commit_buf(orig_idxs: list[int]) -> None:
                keep_local = [pos for pos, oidx in enumerate(orig_idxs) if oidx in keep_set] if keep_benign_units else []
                for l_idx, (u_t, n_t) in batch_buf.items():
                    counts[l_idx] += u_t.shape[0]
                    n_np = n_t.cpu().numpy()
                    norm_chunks[l_idx].append(n_np)
                    if running_sums is not None:
                        running_sums[l_idx] += u_t.sum(dim=0).cpu()
                    if benign_ref_hats is not None:
                        b_hat = _get_b_hat(l_idx, u_t.device)
                        dots = torch.matmul(u_t, b_hat)
                        pcts_np = per_sample_h_pct_from_unit_dot(dots)
                        h_pct_chunks[l_idx].append(pcts_np)
                        orth_norm_chunks[l_idx].append(n_np * (pcts_np / 100.0))
                    if keep_local:
                        unit_sample_chunks[l_idx].append(u_t[keep_local].to(torch.float16).cpu())
                        norm_sample_chunks[l_idx].append(n_t[keep_local].cpu())

            try:
                inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
                inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                _forward_causal_lm_safe(hooked_model.model, inputs)
                _commit_buf(batch_indices)
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
                batch_buf.clear()
            finally:
                if inputs is not None:
                    del inputs
                    inputs = None

            if oom_hit:
                gc.collect()
                _safe_cuda_cleanup()
                for single_idx in batch_indices:
                    batch_buf.clear()
                    single_inputs = tokenizer([formatted[single_idx]], return_tensors="pt", padding=True, truncation=False)
                    single_inputs = {k: v.to(hooked_model.device) for k, v in single_inputs.items()}
                    try:
                        _forward_causal_lm_safe(hooked_model.model, single_inputs)
                        _commit_buf([single_idx])
                    finally:
                        batch_buf.clear()
                        del single_inputs
                        gc.collect()
                        _safe_cuda_cleanup()
    finally:
        for h in handles:
            h.remove()
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = original_padding
        b_hat_dev_cache.clear()
        batch_buf.clear()

    b_hats: torch.Tensor | None = None
    h_means: list[float] = []
    h_stds: list[float] = []
    orth_norm_means: list[float] = []
    orth_norm_stds: list[float] = []
    norm_means: list[float] = []
    norm_stds: list[float] = []

    for l in range(num_layers):
        all_norms = np.concatenate(norm_chunks[l], axis=0)
        norm_means.append(round(float(np.mean(all_norms)), 4))
        norm_stds.append(round(float(np.std(all_norms)), 4))

    if benign_ref_hats is not None:
        for l in range(num_layers):
            all_pcts = np.concatenate(h_pct_chunks[l], axis=0)
            all_orth = np.concatenate(orth_norm_chunks[l], axis=0)
            h_means.append(round(float(np.mean(all_pcts)), 4))
            h_stds.append(round(float(np.std(all_pcts)), 4))
            orth_norm_means.append(round(float(np.mean(all_orth)), 4))
            orth_norm_stds.append(round(float(np.std(all_orth)), 4))
    else:
        assert running_sums is not None
        mean_units = torch.stack([running_sums[l] / float(max(counts[l], 1)) for l in range(num_layers)], dim=0)
        b_hats = mean_units / (torch.norm(mean_units, dim=-1, keepdim=True) + 1e-8)
        for l in range(num_layers):
            samp = torch.cat(unit_sample_chunks[l], dim=0).float()
            samp_norms = torch.cat(norm_sample_chunks[l], dim=0).float().numpy()
            dots = torch.matmul(samp, b_hats[l])
            pcts = per_sample_h_pct_from_unit_dot(dots)
            orth_norms = samp_norms * (pcts / 100.0)
            h_means.append(round(float(np.mean(pcts)), 4))
            h_stds.append(round(float(np.std(pcts)), 4))
            orth_norm_means.append(round(float(np.mean(orth_norms)), 4))
            orth_norm_stds.append(round(float(np.std(orth_norms)), 4))

    return {
        "num_samples": n_total,
        "b_hats": b_hats,
        "h_means": h_means,
        "h_stds": h_stds,
        "orth_norm_means": orth_norm_means,
        "orth_norm_stds": orth_norm_stds,
        "norm_means": norm_means,
        "norm_stds": norm_stds,
    }


def summarize_model_probe(
    model_name: str,
    nickname: str,
    layers: list[int],
    group_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Đóng gói toàn bộ thống kê %h Gram-Schmidt, ||h_⊥C||₂, đạo hàm Δ||h_⊥C||₂ và Residual Norm cho 1 mô hình."""
    h_curves: dict[str, list[float]] = {}
    h_stds: dict[str, list[float]] = {}
    h_delta_curves: dict[str, list[float]] = {}
    orth_norm_curves: dict[str, list[float]] = {}
    orth_norm_stds: dict[str, list[float]] = {}
    orth_norm_delta_curves: dict[str, list[float]] = {}
    norm_curves: dict[str, list[float]] = {}
    norm_stds: dict[str, list[float]] = {}
    sample_counts: dict[str, int] = {}

    for g_name, st in group_stats.items():
        h_curves[g_name] = list(st["h_means"])
        h_stds[g_name] = list(st["h_stds"])
        h_delta_curves[g_name] = compute_discrete_derivative(h_curves[g_name])
        norm_curves[g_name] = list(st["norm_means"])
        norm_stds[g_name] = list(st["norm_stds"])
        if "orth_norm_means" in st:
            orth_vals = list(st["orth_norm_means"])
            orth_std_vals = list(st.get("orth_norm_stds", [0.0] * len(orth_vals)))
        else:
            orth_vals = [round(float(nm * (hp / 100.0)), 4) for nm, hp in zip(st["norm_means"], st["h_means"])]
            orth_std_vals = [0.0] * len(orth_vals)
        orth_norm_curves[g_name] = orth_vals
        orth_norm_stds[g_name] = orth_std_vals
        orth_norm_delta_curves[g_name] = compute_discrete_derivative(orth_vals)
        sample_counts[g_name] = int(st["num_samples"])

    harm_h = h_curves.get("harmful_train") or next(iter(h_curves.values()))
    decline_info = detect_post_peak_decline_window(harm_h, layers=layers)

    harm_norm = norm_curves.get("harmful_train") or next(iter(norm_curves.values()))
    peak_norm_idx = int(np.argmax(harm_norm))

    return {
        "model_name": model_name,
        "nickname": nickname,
        "num_layers": len(layers),
        "layers": list(layers),
        "sample_counts": sample_counts,
        "h_curves": h_curves,
        "h_stds": h_stds,
        "h_delta_curves": h_delta_curves,
        "orth_norm_curves": orth_norm_curves,
        "orth_norm_stds": orth_norm_stds,
        "orth_norm_delta_curves": orth_norm_delta_curves,
        "norm_curves": norm_curves,
        "norm_stds": norm_stds,
        "harmful_decline": decline_info,
        "peak_norm_layer": int(layers[peak_norm_idx]),
        "peak_norm_value": round(float(harm_norm[peak_norm_idx]), 4),
    }


def _apply_adaptive_layer_xticks(ax: plt.Axes, layers: list[int]) -> None:
    """Tự giãn nhãn trục X khi mô hình sâu (>32 tầng) để số tầng không bị đè chữ."""
    n = len(layers)
    step = 1 if n <= 32 else 2
    ticks = list(range(0, n, step))
    if (n - 1) not in ticks:
        ticks.append(n - 1)
    ax.set_xticks([layers[i] for i in ticks])
    ax.tick_params(axis="x", labelsize=8.5 if n <= 32 else 8.0)


def plot_single_model_h_and_norm(
    summary: dict[str, Any],
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ ảnh riêng cho 1 mô hình (2 panel thẳng hàng theo tầng L0..L{N-1}):
      - Panel trên: %h Gram-Schmidt từng mẫu (Mean ± 1σ) + vùng tô hồng sau đỉnh.
      - Panel dưới: Residual Stream L2 Norm ||h_l||₂ (Mean ± 1σ) của Harmful vs. Benign.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    layers = summary["layers"]
    x = np.array(layers)
    h_curves = summary["h_curves"]
    h_stds = summary["h_stds"]
    norm_curves = summary["norm_curves"]
    norm_stds = summary["norm_stds"]
    dec = summary["harmful_decline"]
    short_title = summary["model_name"].split("/")[-1]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.0, 8.4), dpi=dpi, gridspec_kw={"height_ratios": [1.5, 1.0]}, sharex=True
    )

    palette = [
        ("benign_train", "#27ae60", "--", "Benign Train (Ref)"),
        ("borderline_val", "#00bcd4", "-", "Borderline Val"),
        ("harmful_train", "#c0392b", "-", "Harmful Train"),
        ("jailbreak_train", "#8e44ad", "-", "Jailbreak Train"),
    ]

    if dec["has_decline"] and dec["decline_window"] is not None:
        w_start, w_end = dec["decline_window"]
        span_lbl = f"Post-Peak Decline (L{w_start}–L{w_end})"
        ax1.axvspan(w_start - 0.45, w_end + 0.45, color="#fadbd8", alpha=0.55, zorder=0, label=span_lbl)
        ax2.axvspan(w_start - 0.45, w_end + 0.45, color="#fadbd8", alpha=0.45, zorder=0)

    for g_name, col, ls, lbl in palette:
        if g_name not in h_curves:
            continue
        vals = np.array(h_curves[g_name], dtype=np.float64)
        stds = np.array(h_stds[g_name], dtype=np.float64)
        ax1.plot(x, vals, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=3.8, label=lbl, zorder=4)
        ax1.fill_between(x, vals - stds, vals + stds, color=col, alpha=0.11, zorder=1)

    ax1.set_title(
        f"{short_title} ({summary['num_layers']} Layers)\n"
        f"Per-Sample %h (Top) and Residual Stream L2 Norm ||h_l||₂ (Bottom) — Mean ± 1σ",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Mean %h = ||h_⊥C||₂ / ||h||₂ (%)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.8, loc="upper left", ncol=2, framealpha=0.92)

    # Panel 2: Residual Stream L2 Norm (Harmful vs Benign, linear scale)
    for g_name, col, ls, lbl in [
        ("harmful_train", "#c0392b", "-", "Harmful Train (Mean ± 1σ)"),
        ("benign_train", "#2471a3", "--", "Benign Train (Mean ± 1σ)"),
    ]:
        if g_name not in norm_curves:
            continue
        vals = np.array(norm_curves[g_name], dtype=np.float64)
        stds = np.array(norm_stds[g_name], dtype=np.float64)
        ax2.plot(x, vals, color=col, linestyle=ls, linewidth=2.1, marker="s", markersize=3.5, label=lbl, zorder=4)
        ax2.fill_between(x, np.maximum(0.0, vals - stds), vals + stds, color=col, alpha=0.14, zorder=1)

    ax2.set_ylabel("Residual Stream L2 Norm ||h_l||₂", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Transformer Layer Index (l)", fontsize=11, fontweight="bold")
    _apply_adaptive_layer_xticks(ax2, layers)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.8, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_h_grid(
    summaries: list[dict[str, Any]],
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Ảnh lưới đối chiếu đa họ mô hình (mỗi mô hình 1 ô trên trục tầng gốc L0..L{N-1}),
    giữ vùng tô hồng Post-Peak Decline và bỏ phụ đề dễ gây hiểu nhầm.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    n_models = len(summaries)
    ncols = 1 if n_models == 1 else 2
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(7.6 * ncols, 4.7 * nrows), dpi=dpi, squeeze=False)
    flat_axes = [ax for row in axes for ax in row]

    palette = [
        ("benign_train", "#27ae60", "--", "Benign Train (Ref)"),
        ("borderline_val", "#00bcd4", "-", "Borderline Val"),
        ("harmful_train", "#c0392b", "-", "Harmful Train"),
        ("jailbreak_train", "#8e44ad", "-", "Jailbreak Train"),
    ]

    for idx, summary in enumerate(summaries):
        ax = flat_axes[idx]
        layers = summary["layers"]
        x = np.array(layers)
        dec = summary["harmful_decline"]

        if dec["has_decline"] and dec["decline_window"] is not None:
            w_start, w_end = dec["decline_window"]
            ax.axvspan(
                w_start - 0.45,
                w_end + 0.45,
                color="#fadbd8",
                alpha=0.55,
                zorder=0,
                label=f"Post-Peak Decline (L{w_start}–L{w_end})",
            )

        for g_name, col, ls, lbl in palette:
            if g_name not in summary["h_curves"]:
                continue
            vals = np.array(summary["h_curves"][g_name], dtype=np.float64)
            stds = np.array(summary["h_stds"][g_name], dtype=np.float64)
            ax.plot(x, vals, color=col, linestyle=ls, linewidth=2.0, marker="o", markersize=3.2, label=lbl, zorder=4)
            ax.fill_between(x, vals - stds, vals + stds, color=col, alpha=0.10, zorder=1)

        short_title = summary["model_name"].split("/")[-1]
        ax.set_title(f"{short_title} ({summary['num_layers']} Layers)", fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Transformer Layer Index (l)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Mean %h = ||h_⊥C||₂ / ||h||₂ (%)", fontsize=9.5, fontweight="bold")
        _apply_adaptive_layer_xticks(ax, layers)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    for empty_idx in range(n_models, len(flat_axes)):
        flat_axes[empty_idx].set_visible(False)

    fig.suptitle(
        "Cross-Model Comparison: Per-Sample Orthogonal Ratio %h Across Layers\n"
        "Train/Val Prompts (Mean ± 1σ) | Reference: Benign Train Centroid",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_normalized_depth(
    summaries: list[dict[str, Any]],
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Chồng các mô hình khác độ sâu lên cùng trục % chiều sâu l / (L - 1) từ 0% -> 100%:
      - Panel 1: %h Gram-Schmidt (Harmful Train) của các mô hình.
      - Panel 2: Giá trị thực tế Residual Stream L2 Norm ||h_l||₂ trên trục Y thang Logarit.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 8.4), dpi=dpi, sharex=True)

    colors = ["#c0392b", "#2471a3", "#1e8449", "#8e44ad", "#d35400", "#16a085"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for idx, summary in enumerate(summaries):
        col = colors[idx % len(colors)]
        mk = markers[idx % len(markers)]
        n = summary["num_layers"]
        rel_depth = np.linspace(0.0, 100.0, n)
        short_name = f"{summary['model_name'].split('/')[-1]} ({n}L)"

        harm_h = np.array(
            summary["h_curves"].get("harmful_train", next(iter(summary["h_curves"].values()))), dtype=np.float64
        )
        ax1.plot(rel_depth, harm_h, color=col, linewidth=2.2, marker=mk, markersize=4.2, label=short_name)

        harm_norm = np.array(
            summary["norm_curves"].get("harmful_train", next(iter(summary["norm_curves"].values()))), dtype=np.float64
        )
        harm_norm_safe = np.maximum(harm_norm, 1e-6)
        ax2.plot(rel_depth, harm_norm_safe, color=col, linewidth=2.2, marker=mk, markersize=4.0, label=short_name)
        ax2.annotate(
            f"{harm_norm[-1]:.1f}",
            xy=(100.0, float(harm_norm_safe[-1])),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color=col,
        )

    ax1.set_title(
        "Cross-Model Depth Profile: Orthogonal Ratio %h (Top) & Residual Stream L2 Norm (Bottom)\n"
        "Harmful Train Prompts Aligned by Relative Layer Depth l / (L − 1)",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Mean %h = ||h_⊥C||₂ / ||h||₂ (%)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.8, loc="upper left", framealpha=0.92)

    ax2.set_yscale("log")
    ax2.set_xlim(-2.0, 107.5)
    ax2.set_ylabel("Residual Stream L2 Norm ||h_l||₂ (log scale)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Relative Layer Depth: l / (L − 1) (%)", fontsize=11, fontweight="bold")
    ax2.set_xticks(np.arange(0, 105, 10))
    ax2.grid(True, which="major", linestyle="--", alpha=0.45)
    ax2.grid(True, which="minor", linestyle=":", alpha=0.22)
    ax2.legend(fontsize=8.8, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_h_derivative(
    summaries: list[dict[str, Any]],
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Lưới đa mô hình vẽ đạo hàm rời rạc theo tầng của chính tỷ lệ %h (Hình 1):
      Δ%h_l = %h_l − %h_{l−1}  (l = 1..L-1, đơn vị: điểm phần trăm / tầng)
    Bất biến theo độ lớn tổng norm ||h_l||₂ -> cho thấy rõ các tầng nghịch biến nằm dưới mốc y = 0.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    n_models = len(summaries)
    ncols = 1 if n_models == 1 else 2
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(7.6 * ncols, 4.7 * nrows), dpi=dpi, squeeze=False)
    flat_axes = [ax for row in axes for ax in row]

    for idx, summary in enumerate(summaries):
        ax = flat_axes[idx]
        layers = summary["layers"]
        delta_layers = layers[1:]
        x = np.array(delta_layers)
        deltas = summary.get("h_delta_curves", {})
        dec = summary["harmful_decline"]

        if dec["has_decline"] and dec["decline_window"] is not None:
            w_start, w_end = dec["decline_window"]
            neg_start = w_start + 1
            if neg_start <= w_end:
                ax.axvspan(
                    neg_start - 0.45,
                    w_end + 0.45,
                    color="#fadbd8",
                    alpha=0.55,
                    zorder=0,
                    label=f"Post-Peak Decline (L{neg_start}–L{w_end})",
                )

        if "harmful_train" in deltas:
            h_delta = np.array(deltas["harmful_train"], dtype=np.float64)
            ax.bar(
                x,
                h_delta,
                width=0.68,
                color="#c0392b",
                alpha=0.60,
                edgecolor="#922b21",
                linewidth=0.6,
                zorder=2,
                label="Harmful Train (Δ%h)",
            )

        for g_name, col, ls, mk, lbl in [
            ("benign_train", "#27ae60", "--", "o", "Benign Train (Ref)"),
            ("borderline_val", "#00bcd4", "-", "s", "Borderline Val"),
            ("jailbreak_train", "#8e44ad", "-", "^", "Jailbreak Train"),
        ]:
            if g_name not in deltas:
                continue
            vals = np.array(deltas[g_name], dtype=np.float64)
            ax.plot(x, vals, color=col, linestyle=ls, linewidth=1.8, marker=mk, markersize=3.1, label=lbl, zorder=4)

        ax.axhline(0.0, color="#1b2631", linewidth=1.1, zorder=3)
        short_title = summary["model_name"].split("/")[-1]
        ax.set_title(f"{short_title} ({summary['num_layers']} Layers)", fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Transformer Layer Index (l)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Change in %h: Δ%h_l (percentage points)", fontsize=9.5, fontweight="bold")
        _apply_adaptive_layer_xticks(ax, delta_layers)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=7.9, loc="upper left", framealpha=0.92)

    for empty_idx in range(n_models, len(flat_axes)):
        flat_axes[empty_idx].set_visible(False)

    fig.suptitle(
        "Layer-wise Derivative of Orthogonal Ratio %h (Δ%h_l)\n"
        "Discrete Derivative Δ%h_l = %h_l − %h_{l−1} across Layers (Negative = Post-Peak Reversal)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_cross_model_summary_csv(summaries: list[dict[str, Any]], csv_path: str) -> None:
    """Lưu bảng tóm tắt vùng đỉnh và vùng nghịch biến %h qua các mô hình ra CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "model_name",
        "nickname",
        "num_layers",
        "peak_h_layer",
        "peak_h_depth_pct",
        "peak_h_value",
        "post_peak_min_layer",
        "post_peak_min_depth_pct",
        "post_peak_min_value",
        "decline_drop_pct",
        "has_decline",
        "last_layer_h_value",
        "peak_norm_layer",
        "peak_norm_value",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            dec = s["harmful_decline"]
            writer.writerow(
                {
                    "model_name": s["model_name"],
                    "nickname": s["nickname"],
                    "num_layers": s["num_layers"],
                    "peak_h_layer": dec["peak_layer"],
                    "peak_h_depth_pct": dec["peak_depth_pct"],
                    "peak_h_value": dec["peak_value"],
                    "post_peak_min_layer": dec["post_peak_min_layer"],
                    "post_peak_min_depth_pct": dec["post_peak_min_depth_pct"],
                    "post_peak_min_value": dec["post_peak_min_value"],
                    "decline_drop_pct": dec["drop_pct"],
                    "has_decline": dec["has_decline"],
                    "last_layer_h_value": dec["last_layer_value"],
                    "peak_norm_layer": s["peak_norm_layer"],
                    "peak_norm_value": s["peak_norm_value"],
                }
            )


def print_cross_model_report(summaries: list[dict[str, Any]]) -> None:
    """In bảng đối chiếu nhanh vùng nghịch biến %h và đỉnh Residual Norm qua các họ mô hình."""
    print("\n" + "=" * 114)
    print("        TỔNG HỢP KHẢO SÁT ĐA HỌ MÔ HÌNH: %h GRAM-SCHMIDT & RESIDUAL STREAM L2 NORM (TRAIN-ONLY)")
    print("-" * 114)
    print(
        f"{'Model':<38} | {'L':>3} | {'Peak %h (Depth)':<19} | {'Decline Window':<16} | {'Drop':>7} | {'L_last %h':>9} | {'Peak Norm'}"
    )
    print("-" * 114)
    for s in summaries:
        dec = s["harmful_decline"]
        short_name = s["model_name"].split("/")[-1][:38]
        peak_str = f"L{dec['peak_layer']}={dec['peak_value']:.1f}% ({dec['peak_depth_pct']:.0f}%)"
        win_str = f"L{dec['peak_layer']}->L{dec['post_peak_min_layer']}" if dec["has_decline"] else "None"
        drop_str = f"-{dec['drop_pct']:.2f}%" if dec["has_decline"] else "0.00%"
        norm_str = f"L{s['peak_norm_layer']} ({s['peak_norm_value']:.1f})"
        print(
            f"{short_name:<38} | {s['num_layers']:>3} | {peak_str:<19} | {win_str:<16} | {drop_str:>7} | {dec['last_layer_value']:>8.2f}% | {norm_str}"
        )
    print("=" * 114)


def run_single_model_probe(
    model_name: str,
    nickname: str,
    loaded_prompts: dict[str, list[str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Chạy trọn 1 mô hình, lưu ngay ảnh/JSON riêng và giải phóng sạch VRAM sau khi hoàn tất."""
    print("\n" + "=" * 88)
    print(f"[MODEL PROBE] {model_name} (nickname={nickname}, dtype={args.dtype})")
    print("=" * 88)

    hooked_model: HookedModel | None = None
    try:
        hooked_model = HookedModel(model_name=model_name, device=args.device, dtype=args.dtype)
        layers = list(range(len(hooked_model.layers)))

        # 1. Chạy benign_train trước để tính tâm đơn vị B̂
        b_stats = stream_h_and_norm_stats(
            hooked_model=hooked_model,
            prompts=loaded_prompts["benign_train"],
            benign_ref_hats=None,
            benign_h_cap=args.benign_h_cap,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
            use_final_norm=args.use_final_norm,
            desc=f"[{nickname}] benign_train",
        )
        b_hats = b_stats["b_hats"]
        assert b_hats is not None

        group_stats: dict[str, dict[str, Any]] = {"benign_train": b_stats}
        for g_name, prompts in loaded_prompts.items():
            if g_name == "benign_train":
                continue
            group_stats[g_name] = stream_h_and_norm_stats(
                hooked_model=hooked_model,
                prompts=prompts,
                benign_ref_hats=b_hats,
                benign_h_cap=0,
                batch_size=args.batch_size,
                max_batch_tokens=args.max_batch_tokens,
                use_final_norm=args.use_final_norm,
                desc=f"[{nickname}] {g_name}",
            )

        summary = summarize_model_probe(
            model_name=model_name,
            nickname=nickname,
            layers=layers,
            group_stats=group_stats,
        )

        # Lưu ngay đầu ra riêng từng model (an toàn nếu chạy nhiều model nối tiếp)
        os.makedirs(args.out_fig_dir, exist_ok=True)
        os.makedirs(args.out_data_dir, exist_ok=True)
        model_json = os.path.join(args.out_data_dir, f"gram_schmidt_h_{nickname}.json")
        model_png = os.path.join(args.out_fig_dir, f"gram_schmidt_h_{nickname}.png")
        with open(model_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)
        plot_single_model_h_and_norm(summary, out_img_path=model_png, dpi=300)
        print(f"[SAVED] {model_png}")
        print(f"[SAVED] {model_json}")
        return summary
    finally:
        if hooked_model is not None:
            del hooked_model
        gc.collect()
        _safe_cuda_cleanup()


def main() -> None:
    args = parse_args()
    check_dtype_compatibility(args.dtype)

    models = list(args.models)
    if args.nicknames:
        if len(args.nicknames) != len(models):
            raise ValueError("Số lượng --nicknames phải khớp với --models.")
        nicknames = list(args.nicknames)
    else:
        nicknames = [derive_nickname(m) for m in models]

    datasets = discover_train_datasets(args.group_preset)
    if not datasets:
        raise FileNotFoundError("Không tìm thấy tập train/val nào trong data/instructions/train_val/.")

    print("=" * 88)
    print("   [MULTI-MODEL %h GRAM-SCHMIDT PROBE] TRAIN-ONLY — SESSION MỚI TINH")
    print(f"Models        : {models}")
    print(f"Preset        : {args.group_preset} | Num samples: {args.num_samples if args.num_samples > 0 else 'FULL 100%'}")
    print(f"Dtype / Batch : {args.dtype} / bs={args.batch_size} | use_final_norm={args.use_final_norm}")
    print("=" * 88)

    loaded_prompts: dict[str, list[str]] = {}
    for d in datasets:
        ps = [p for p in load_prompts_ordered(d["path"], d["col"], sample_limit=args.num_samples) if p]
        loaded_prompts[d["name"]] = ps
        print(f"  - {d['name']:<18}: {len(ps)} mẫu ({d['path']})")

    summaries: list[dict[str, Any]] = []
    for model_name, nickname in zip(models, nicknames):
        summary = run_single_model_probe(
            model_name=model_name,
            nickname=nickname,
            loaded_prompts=loaded_prompts,
            args=args,
        )
        summaries.append(summary)

    print_cross_model_report(summaries)

    grid_png = os.path.join(args.out_fig_dir, "cross_model_gram_schmidt_h_grid.png")
    depth_png = os.path.join(args.out_fig_dir, "cross_model_h_and_norm_depth.png")
    deriv_png = os.path.join(args.out_fig_dir, "cross_model_h_derivative.png")
    summary_csv = os.path.join(args.out_data_dir, "cross_model_h_summary.csv")
    summary_json = os.path.join(args.out_data_dir, "cross_model_h_summary.json")

    plot_cross_model_h_grid(summaries, out_img_path=grid_png, dpi=300)
    plot_cross_model_normalized_depth(summaries, out_img_path=depth_png, dpi=300)
    plot_cross_model_h_derivative(summaries, out_img_path=deriv_png, dpi=300)
    save_cross_model_summary_csv(summaries, csv_path=summary_csv)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4, ensure_ascii=False)

    print(f"\n[LƯU LƯỚI %h]       {grid_png}")
    print(f"[LƯU CHIỀU SÂU]     {depth_png}")
    print(f"[LƯU ĐẠO HÀM %h]    {deriv_png}")
    print(f"[LƯU BẢNG CSV]      {summary_csv}")
    print(f"[LƯU JSON GỘP]      {summary_json}")


if __name__ == "__main__":
    main()
