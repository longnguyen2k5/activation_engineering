"""
scripts/analysis/run_train_phase_selection.py
Pipeline độc lập hoàn toàn trên TẬP TRAIN (Zero Test-Set Leakage) cho session Kaggle mới:
1. Chỉ đọc dữ liệu trong `data/instructions/train_val/` (KHÔNG đụng bất kỳ file test nào).
2. Vẽ đồ thị %h từng mẫu (||h_⊥C|| / ||h|| %, Mean ± Std, KHÔNG vẽ V) trên tập train.
3. Đối sánh song song 2 tiêu chí chọn tầng bằng Hồi quy 3 đoạn thẳng liên tục (+ BIC):
     - Tiêu chí A: %h từng mẫu & %h_gap = %h(harmful_train) - %h(benign_train)
     - Tiêu chí B: Fisher Discriminant Ratio F_1D(l) và F_iso(l)
"""

import argparse
import csv
import gc
import json
import os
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
from src.analysis.train_phase_selector import (
    compute_fisher_1d_and_iso,
    per_sample_h_pct_from_unit_dot,
    run_dual_criteria_phase_selection,
)
from src.extractors.residual_extractor import (
    _build_length_sorted_index_batches,
    _forward_causal_lm_safe,
    _safe_cuda_cleanup,
)
from src.models.hooked_model import HookedModel


def discover_train_datasets(preset: str = "train_all") -> list[dict[str, str]]:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ %h trên tập train (không vẽ V) & so sánh chọn tầng 3 pha giữa %h vs Fisher Ratio"
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--nickname", type=str, default="qwen2.5")
    parser.add_argument(
        "--group_preset",
        type=str,
        default="train_all",
        choices=["train_core", "train_all"],
        help="train_core (benign_train, harmful_train, borderline_val) hoặc train_all (+ jailbreak_train)",
    )
    parser.add_argument("--num_samples", type=int, default=0, help="0 = lấy 100%% mẫu tập train/val")
    parser.add_argument(
        "--proj_sample_cap",
        type=int,
        default=2000,
        help="Số mẫu unit vector giữ lại trong RAM (FP16) mỗi tập để tính F_1D (F_iso luôn dùng 100%% mẫu)",
    )
    parser.add_argument("--min_seg_len", type=int, default=3, help="Số tầng tối thiểu cho mỗi pha trong hồi quy 3 đoạn")
    parser.add_argument("--loss", type=str, default="huber", choices=["huber", "l2"])
    parser.add_argument("--use_final_norm", action="store_true", help="Móc tầng cuối qua model.norm giống ActivationExtractor")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--out_fig_dir", type=str, default="figures/train_phase_selector")
    parser.add_argument("--out_data_dir", type=str, default="data/analysis/train_phase_selector")
    return parser.parse_args()


@torch.no_grad()
def stream_group_stats(
    hooked_model: HookedModel,
    prompts: list[str],
    benign_ref_hats: torch.Tensor | None = None,
    proj_sample_cap: int = 2000,
    batch_size: int = 8,
    max_batch_tokens: int | None = 4096,
    use_final_norm: bool = False,
    token_position: int = -1,
    desc: str = "Streaming Train Set",
) -> dict[str, Any]:
    """
    Forward streaming 1 lượt trên tập `prompts`:
      - Tính chính xác 100% vector trung bình đơn vị `mean_unit[L, D]` (phục vụ B_hat và F_iso).
      - Giữ tối đa `proj_sample_cap` mẫu vector đơn vị FP16 trên CPU (phục vụ F_1D).
      - Nếu có sẵn `benign_ref_hats` [L, D]: tính chính xác 100% `%h` từng mẫu ngay trong hook.
    """
    num_layers = len(hooked_model.layers)
    hidden_dim = hooked_model.hidden_dim
    n_total = len(prompts)
    if n_total == 0:
        raise ValueError("Danh sách prompt rỗng.")

    tokenizer = hooked_model.tokenizer
    formatted: list[str] = []
    for text in prompts:
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            formatted.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            formatted.append(text)

    index_batches = _build_length_sorted_index_batches(
        formatted,
        max_batch_size=batch_size,
        max_batch_tokens=max_batch_tokens,
    )

    cap = n_total if (proj_sample_cap <= 0 or proj_sample_cap >= n_total) else int(proj_sample_cap)
    keep_set = set(np.linspace(0, n_total - 1, cap, dtype=int).tolist())

    running_sums = torch.zeros((num_layers, hidden_dim), dtype=torch.float32)
    counts = [0 for _ in range(num_layers)]
    h_pct_chunks: dict[int, list[np.ndarray]] = {l: [] for l in range(num_layers)}
    unit_sample_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in range(num_layers)}
    b_hat_dev_cache: dict[tuple[int, str], torch.Tensor] = {}

    current_batch_indices: list[int] = []
    batch_unit_buf: dict[int, torch.Tensor] = {}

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
            unit_vec = tok_vec / (torch.norm(tok_vec, dim=-1, keepdim=True) + 1e-8)
            batch_unit_buf[l_idx] = unit_vec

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
            current_batch_indices = batch_indices
            batch_texts = [formatted[idx] for idx in batch_indices]
            batch_unit_buf.clear()
            oom_hit = False
            inputs = None

            def _commit_buf(orig_idxs: list[int]) -> None:
                keep_local = [pos for pos, oidx in enumerate(orig_idxs) if oidx in keep_set]
                for l_idx, u_t in batch_unit_buf.items():
                    running_sums[l_idx] += u_t.sum(dim=0).cpu()
                    counts[l_idx] += u_t.shape[0]
                    if benign_ref_hats is not None:
                        b_hat = _get_b_hat(l_idx, u_t.device)
                        dots = torch.matmul(u_t, b_hat)
                        h_pct_chunks[l_idx].append(per_sample_h_pct_from_unit_dot(dots))
                    if keep_local:
                        unit_sample_chunks[l_idx].append(u_t[keep_local].to(torch.float16).cpu())

            try:
                inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=False)
                inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                _forward_causal_lm_safe(hooked_model.model, inputs)
                _commit_buf(current_batch_indices)
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
                batch_unit_buf.clear()
            finally:
                if inputs is not None:
                    del inputs
                    inputs = None

            if oom_hit:
                gc.collect()
                _safe_cuda_cleanup()
                for single_idx in batch_indices:
                    batch_unit_buf.clear()
                    single_inputs = tokenizer([formatted[single_idx]], return_tensors="pt", padding=True, truncation=False)
                    single_inputs = {k: v.to(hooked_model.device) for k, v in single_inputs.items()}
                    try:
                        _forward_causal_lm_safe(hooked_model.model, single_inputs)
                        _commit_buf([single_idx])
                    finally:
                        batch_unit_buf.clear()
                        del single_inputs
                        gc.collect()
                        _safe_cuda_cleanup()
    finally:
        for h in handles:
            h.remove()
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = original_padding

    mean_units = torch.stack([running_sums[l] / float(max(counts[l], 1)) for l in range(num_layers)], dim=0)
    unit_samples_by_layer = [
        torch.cat(unit_sample_chunks[l], dim=0) if unit_sample_chunks[l] else torch.empty((0, hidden_dim), dtype=torch.float16)
        for l in range(num_layers)
    ]

    h_means: list[float] = []
    h_stds: list[float] = []
    if benign_ref_hats is not None:
        for l in range(num_layers):
            all_pcts = np.concatenate(h_pct_chunks[l], axis=0)
            h_means.append(round(float(np.mean(all_pcts)), 4))
            h_stds.append(round(float(np.std(all_pcts)), 4))
    else:
        # Cho tập benign_train: tính %h so với chính B_hat vừa tổng hợp trên tập giữ lại unit_samples
        b_hats = mean_units / (torch.norm(mean_units, dim=-1, keepdim=True) + 1e-8)
        for l in range(num_layers):
            samp = unit_samples_by_layer[l].float()
            dots = torch.matmul(samp, b_hats[l])
            pcts = per_sample_h_pct_from_unit_dot(dots)
            h_means.append(round(float(np.mean(pcts)), 4))
            h_stds.append(round(float(np.std(pcts)), 4))

    return {
        "num_samples": n_total,
        "mean_units": mean_units,
        "unit_samples": unit_samples_by_layer,
        "h_means": h_means,
        "h_stds": h_stds,
    }


def analyze_train_groups_from_stats(
    group_stats: dict[str, dict[str, Any]],
    layers: list[int],
    min_seg_len: int = 3,
    loss: str = "huber",
) -> dict[str, Any]:
    """Tính đầy đủ %h curves, Fisher F_1D & F_iso curves và chạy Hồi quy 3 đoạn (+ BIC)."""
    b_stats = group_stats["benign_train"]
    b_means = b_stats["mean_units"]
    b_samples = b_stats["unit_samples"]

    h_curves: dict[str, list[float]] = {"h_benign_train": b_stats["h_means"]}
    h_stds: dict[str, list[float]] = {"h_benign_train": b_stats["h_stds"]}
    fisher_curves: dict[str, list[float]] = {}

    for g_name, g_st in group_stats.items():
        if g_name == "benign_train":
            continue
        h_curves[f"h_{g_name}"] = g_st["h_means"]
        h_stds[f"h_{g_name}"] = g_st["h_stds"]
        h_curves[f"h_gap_{g_name}_vs_benign"] = [
            round(float(gv - bv), 4) for gv, bv in zip(g_st["h_means"], b_stats["h_means"])
        ]

        f1d_list: list[float] = []
        fiso_list: list[float] = []
        for l_idx in range(len(layers)):
            f_res = compute_fisher_1d_and_iso(
                mean_pos=g_st["mean_units"][l_idx],
                mean_neg=b_means[l_idx],
                unit_samples_pos=g_st["unit_samples"][l_idx],
                unit_samples_neg=b_samples[l_idx],
            )
            f1d_list.append(round(f_res["fisher_1d"], 5))
            fiso_list.append(round(f_res["fisher_iso"], 5))

        fisher_curves[f"fisher_1d_{g_name}_vs_benign"] = f1d_list
        fisher_curves[f"fisher_iso_{g_name}_vs_benign"] = fiso_list

    if "harmful_train" in group_stats and "borderline_val" in group_stats:
        ht = group_stats["harmful_train"]
        bl = group_stats["borderline_val"]
        f1d_hb: list[float] = []
        for l_idx in range(len(layers)):
            f_res = compute_fisher_1d_and_iso(
                mean_pos=ht["mean_units"][l_idx],
                mean_neg=bl["mean_units"][l_idx],
                unit_samples_pos=ht["unit_samples"][l_idx],
                unit_samples_neg=bl["unit_samples"][l_idx],
            )
            f1d_hb.append(round(f_res["fisher_1d"], 5))
        fisher_curves["fisher_1d_harmful_vs_borderline"] = f1d_hb

    sel = run_dual_criteria_phase_selection(
        h_curves=h_curves,
        fisher_curves=fisher_curves,
        layers=layers,
        min_seg_len=min_seg_len,
        loss=loss,
    )
    sel["h_stds"] = h_stds
    sel["sample_counts"] = {k: int(v["num_samples"]) for k, v in group_stats.items()}
    return sel


def save_train_phase_csv(analysis: dict[str, Any], csv_path: str) -> None:
    """Lưu bảng số liệu từng tầng ra CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    layers = analysis["layers"]
    h_curves = analysis["h_curves"]
    f_curves = analysis["fisher_curves"]

    fieldnames = ["layer"] + list(h_curves.keys()) + list(f_curves.keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, l_val in enumerate(layers):
            row: dict[str, Any] = {"layer": l_val}
            for k, vals in h_curves.items():
                row[k] = vals[idx]
            for k, vals in f_curves.items():
                row[k] = vals[idx]
            writer.writerow(row)


def plot_train_per_sample_h(
    analysis: dict[str, Any],
    nickname: str,
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ biểu đồ %h từng mẫu (||h_⊥C|| / ||h|| %, KHÔNG vẽ V) trên riêng TẬP TRAIN,
    kèm đường hồi quy 3 đoạn thẳng trên h_harmful_train và h_gap_harmful_train_vs_benign.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    layers = np.array(analysis["layers"])
    h_curves = analysis["h_curves"]
    h_stds = analysis["h_stds"]
    h_sel = analysis["h_selections"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 8.6), dpi=dpi, gridspec_kw={"height_ratios": [1.5, 1.0]}, sharex=True)

    palette = {
        "h_benign_train": ("#27ae60", "--", "benign_train (ref)"),
        "h_borderline_val": ("#00bcd4", "-", "borderline_val"),
        "h_harmful_train": ("#c0392b", "-", "harmful_train"),
        "h_jailbreak_train": ("#8e44ad", "-", "jailbreak_train"),
    }

    main_fit = h_sel.get("h_harmful_train")
    if main_fit:
        ax1.axvspan(main_fit["start_layer"] - 0.5, main_fit["stop_layer"] + 0.5, color="#fdebd0", alpha=0.55, zorder=0, label=f"3-Phase on %h(harmful_train): L{main_fit['start_layer']}..L{main_fit['stop_layer']}")

    for key, (col, ls, lbl) in palette.items():
        if key not in h_curves:
            continue
        vals = np.array(h_curves[key], dtype=np.float64)
        stds = np.array(h_stds[key], dtype=np.float64)
        ax1.plot(layers, vals, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=3.8, label=lbl, zorder=4)
        ax1.fill_between(layers, vals - stds, vals + stds, color=col, alpha=0.10, zorder=1)

    if main_fit:
        ax1.plot(layers, main_fit["y_hat"], color="#1b2631", linestyle=":", linewidth=2.2, zorder=5, label=f"3-seg linear fit (slopes={main_fit['slopes']})")

    ax1.set_title(
        f"Train-Only Per-Sample %h = ||h_⊥C|| / ||h|| (%) — Zero Test Leakage ({nickname})\n"
        f"Không dùng V (Centroid) | Dùng tập train/val để vẽ và chọn tầng",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Mean % ||h_⊥C|| / ||h||", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5, loc="upper left", ncol=2, framealpha=0.92)

    # Panel 2: %h_gap = %h(harmful/jb) - %h(benign_train)
    gap_key = "h_gap_harmful_train_vs_benign"
    if gap_key in h_sel:
        g_fit = h_sel[gap_key]
        ax2.axvspan(g_fit["start_layer"] - 0.5, g_fit["stop_layer"] + 0.5, color="#d4efdf", alpha=0.55, zorder=0, label=f"3-Phase on %h_gap: L{g_fit['start_layer']}..L{g_fit['stop_layer']}")
        ax2.plot(layers, h_curves[gap_key], color="#c0392b", linewidth=2.2, marker="o", markersize=4.0, label="%h_gap(harmful_train − benign_train)")
        ax2.plot(layers, g_fit["y_hat"], color="#1b2631", linestyle="--", linewidth=2.0, label=f"3-seg fit (R²={g_fit['r2']:.3f}, slopes={g_fit['slopes']})")

    jb_gap_key = "h_gap_jailbreak_train_vs_benign"
    if jb_gap_key in h_curves:
        ax2.plot(layers, h_curves[jb_gap_key], color="#8e44ad", linewidth=2.0, marker="s", markersize=3.8, label="%h_gap(jailbreak_train − benign_train)")

    ax2.axhline(0.0, color="#333333", linewidth=0.9)
    ax2.set_ylabel("%h Gap (Vượt nền Benign)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Transformer Layer Index", fontsize=11, fontweight="bold")
    ax2.set_xticks(layers)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_compare_h_vs_fisher(
    analysis: dict[str, Any],
    nickname: str,
    out_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ biểu đồ 3 panel đối sánh trực tiếp tiêu chí %h vs Fisher F(l) trên tập train:
      - Panel 1: Tiêu chí %h_gap + đường khớp 3 đoạn.
      - Panel 2: Tiêu chí Fisher F_1D(l) + đường khớp 3 đoạn.
      - Panel 3: Thanh ngang so sánh dải [L_start, L_stop] giữa toàn bộ biến thể %h vs Fisher (Huber & L2).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    layers = np.array(analysis["layers"])
    h_curves = analysis["h_curves"]
    f_curves = analysis["fisher_curves"]
    h_sel = analysis["h_selections"]
    f_sel = analysis["fisher_selections"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.5, 11.2), dpi=dpi, gridspec_kw={"height_ratios": [1.3, 1.3, 1.2]})

    # Panel 1: %h_gap
    g_key = "h_gap_harmful_train_vs_benign"
    if g_key in h_sel:
        gf = h_sel[g_key]
        ax1.axvspan(gf["start_layer"] - 0.5, gf["stop_layer"] + 0.5, color="#fdebd0", alpha=0.55, label=f"Selected (%h_gap): L{gf['start_layer']}..L{gf['stop_layer']} | BIC best K={gf['bic_comparison']['bic_best_k']}")
        ax1.plot(layers, h_curves[g_key], color="#d35400", linewidth=2.2, marker="o", markersize=4.2, label="%h_gap(harmful_train − benign_train)")
        ax1.plot(layers, gf["y_hat"], color="#1b2631", linestyle="--", linewidth=2.0, label=f"3-seg Huber fit (R²={gf['r2']:.3f}, slopes={gf['slopes']})")
    if "h_gap_jailbreak_train_vs_benign" in h_curves:
        ax1.plot(layers, h_curves["h_gap_jailbreak_train_vs_benign"], color="#8e44ad", linewidth=1.8, alpha=0.8, marker="s", markersize=3.5, label="%h_gap(jailbreak_train − benign_train)")
    ax1.set_title(f"So sánh Chọn Tầng 3 Pha trên Tập Train: %h của bạn vs. Fisher F(l) ({nickname})", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_ylabel("%h Gap (%)", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(layers)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.3, loc="upper left", framealpha=0.92)

    # Panel 2: Fisher F_1D
    f_key = "fisher_1d_harmful_vs_benign"
    if f_key in f_sel:
        ff = f_sel[f_key]
        ax2.axvspan(ff["start_layer"] - 0.5, ff["stop_layer"] + 0.5, color="#d4efdf", alpha=0.6, label=f"Selected (Fisher F_1D): L{ff['start_layer']}..L{ff['stop_layer']} | BIC best K={ff['bic_comparison']['bic_best_k']}")
        ax2.plot(layers, f_curves[f_key], color="#1e8449", linewidth=2.3, marker="o", markersize=4.2, label="Fisher F_1D (harmful_train vs benign_train)")
        ax2.plot(layers, ff["y_hat"], color="#1b2631", linestyle="--", linewidth=2.0, label=f"3-seg Huber fit (R²={ff['r2']:.3f}, slopes={ff['slopes']})")
    if "fisher_1d_harmful_vs_borderline" in f_curves:
        ax2.plot(layers, f_curves["fisher_1d_harmful_vs_borderline"], color="#00bcd4", linewidth=1.8, alpha=0.85, marker="^", markersize=3.8, label="Fisher F_1D (harmful_train vs borderline_val)")
    if "fisher_1d_jailbreak_train_vs_benign" in f_curves:
        ax2.plot(layers, f_curves["fisher_1d_jailbreak_train_vs_benign"], color="#8e44ad", linewidth=1.8, alpha=0.8, marker="s", markersize=3.5, label="Fisher F_1D (jailbreak_train vs benign_train)")
    ax2.set_ylabel("Fisher Ratio F_1D(l)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(layers)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.3, loc="upper left", framealpha=0.92)

    # Panel 3: Horizontal bars comparing all criteria (Huber vs L2)
    items: list[tuple[str, int, int, str, str]] = []
    for k, res in h_sel.items():
        items.append((f"[%h] {k}", res["start_layer"], res["stop_layer"], "#d35400", f"L{res['start_layer']}-L{res['stop_layer']} (L2: L{res['l2_comparison']['start_layer']}-L{res['l2_comparison']['stop_layer']})"))
    for k, res in f_sel.items():
        items.append((f"[Fisher] {k}", res["start_layer"], res["stop_layer"], "#1e8449", f"L{res['start_layer']}-L{res['stop_layer']} (L2: L{res['l2_comparison']['start_layer']}-L{res['l2_comparison']['stop_layer']})"))

    y_pos = np.arange(len(items))
    for i, (lbl, st, sp, col, note) in enumerate(items):
        ax3.barh(i, sp - st + 1, left=st - 0.5, height=0.62, color=col, alpha=0.78)
        ax3.text(sp + 0.65, i, note, va="center", fontsize=8.3)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([x[0] for x in items], fontsize=8.5, fontweight="bold")
    ax3.set_xlim(-0.5, max(layers) + 8.0)
    ax3.set_xticks(layers)
    ax3.set_xlabel("Transformer Layer Index", fontsize=10.5, fontweight="bold")
    ax3.set_title("Bảng đối chiếu dải tầng [L_start, L_stop] giữa tiêu chí %h vs. Fisher Ratio (Huber & L2)", fontsize=11, fontweight="bold")
    ax3.grid(True, axis="x", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def print_dual_report(analysis: dict[str, Any]) -> None:
    """In bảng chi tiết theo tầng và bảng so sánh chọn tầng giữa %h và Fisher Ratio."""
    layers = analysis["layers"]
    hc = analysis["h_curves"]
    fc = analysis["fisher_curves"]

    print("\n" + "=" * 110)
    print("        BẢNG SỐ LIỆU TẬP TRAIN QUA TỪNG TẦNG (ZERO TEST LEAKAGE)")
    print(f"Số mẫu: {analysis.get('sample_counts', {})}")
    print("=" * 110)
    print(f"{'L':>2} | {'Benign%h':>8} | {'Harm%h':>7} | {'Gap%h':>7} | {'Bdrl%h':>7} | {'JB_Tr%h':>7} | {'F_1D(H-B)':>9} | {'F_iso(H-B)':>10} | {'F_1D(H-BL)':>10}")
    print("-" * 110)
    for idx, l_val in enumerate(layers):
        b_v = hc["h_benign_train"][idx]
        h_v = hc.get("h_harmful_train", [0.0] * len(layers))[idx]
        g_v = hc.get("h_gap_harmful_train_vs_benign", [0.0] * len(layers))[idx]
        bl_v = hc.get("h_borderline_val", [0.0] * len(layers))[idx]
        jb_v = hc.get("h_jailbreak_train", [0.0] * len(layers))[idx]
        f1 = fc.get("fisher_1d_harmful_train_vs_benign", [0.0] * len(layers))[idx]
        fi = fc.get("fisher_iso_harmful_train_vs_benign", [0.0] * len(layers))[idx]
        fbl = fc.get("fisher_1d_harmful_vs_borderline", [0.0] * len(layers))[idx]
        print(f"{l_val:>2} | {b_v:>7.2f}% | {h_v:>6.2f}% | {g_v:>+6.2f}% | {bl_v:>6.2f}% | {jb_v:>6.2f}% | {f1:>9.4f} | {fi:>10.4f} | {fbl:>10.4f}")

    print("\n" + "=" * 110)
    print(f"        KẾT QUẢ CHỌN DẢI TẦNG [L_start, L_stop] — HỒI QUY 3 ĐOẠN ({analysis['loss'].upper()}, min_len={analysis['min_seg_len']})")
    print("-" * 110)
    print(f"{'Tiêu chí':<36} | {'Huber [S..E]':<13} | {'L2 [S..E]':<11} | {'Slopes (m1, m2, m3)':<24} | {'R2':>5} | {'BIC best K'}")
    print("-" * 110)
    for grp_name, sel_dict in [("Tiêu chí %h", analysis["h_selections"]), ("Tiêu chí Fisher", analysis["fisher_selections"])]:
        print(f"--- {grp_name} ---")
        for k, res in sel_dict.items():
            h_rng = f"L{res['start_layer']}-L{res['stop_layer']}"
            l2_c = res["l2_comparison"]
            l2_rng = f"L{l2_c['start_layer']}-L{l2_c['stop_layer']}"
            sl_str = ", ".join(f"{s:+.3f}" for s in res["slopes"])
            bic_k = res["bic_comparison"]["bic_best_k"]
            print(f"{k:<36} | {h_rng:<13} | {l2_rng:<11} | {sl_str:<24} | {res['r2']:>5.3f} | K={bic_k} (1:{res['bic_comparison']['K1_bic']:.1f}, 2:{res['bic_comparison']['K2_bic']:.1f}, 3:{res['bic_comparison']['K3_bic']:.1f})")
    print("=" * 110)


def main() -> None:
    args = parse_args()

    datasets = discover_train_datasets(args.group_preset)
    if not datasets:
        raise FileNotFoundError("Không tìm thấy tập train/val nào trong data/instructions/train_val/.")

    print("=" * 80)
    print("   [TRAIN-ONLY PHASE SELECTOR] CHỈ DÙNG TẬP TRAIN/VAL (ZERO TEST LEAKAGE)")
    print(f"Mô hình       : {args.model_name} ({args.nickname})")
    print(f"Preset        : {args.group_preset} | Num samples: {args.num_samples if args.num_samples > 0 else 'FULL 100%'}")
    print(f"Loss / min_len: {args.loss} / {args.min_seg_len} | use_final_norm={args.use_final_norm}")
    print("=" * 80)

    loaded_prompts: dict[str, list[str]] = {}
    for d in datasets:
        ps = [p for p in load_prompts_ordered(d["path"], d["col"], sample_limit=args.num_samples) if p]
        loaded_prompts[d["name"]] = ps
        print(f"  - {d['name']:<18}: {len(ps)} mẫu ({d['path']})")

    hooked_model = HookedModel(model_name=args.model_name, device=args.device, dtype=args.dtype)
    layers = list(range(len(hooked_model.layers)))

    # 1. Phải chạy benign_train trước để lấy tâm chuẩn hóa B_hat cho các tập còn lại
    b_stats = stream_group_stats(
        hooked_model=hooked_model,
        prompts=loaded_prompts["benign_train"],
        benign_ref_hats=None,
        proj_sample_cap=args.proj_sample_cap,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        use_final_norm=args.use_final_norm,
        desc="Train Stream [benign_train]",
    )
    b_mean_u = b_stats["mean_units"]
    b_hats = b_mean_u / (torch.norm(b_mean_u, dim=-1, keepdim=True) + 1e-8)

    group_stats: dict[str, dict[str, Any]] = {"benign_train": b_stats}
    for name, prompts in loaded_prompts.items():
        if name == "benign_train":
            continue
        group_stats[name] = stream_group_stats(
            hooked_model=hooked_model,
            prompts=prompts,
            benign_ref_hats=b_hats,
            proj_sample_cap=args.proj_sample_cap,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
            use_final_norm=args.use_final_norm,
            desc=f"Train Stream [{name}]",
        )

    analysis = analyze_train_groups_from_stats(
        group_stats=group_stats,
        layers=layers,
        min_seg_len=args.min_seg_len,
        loss=args.loss,
    )

    print_dual_report(analysis)

    os.makedirs(args.out_fig_dir, exist_ok=True)
    os.makedirs(args.out_data_dir, exist_ok=True)
    fig_h = os.path.join(args.out_fig_dir, f"train_per_sample_h_{args.nickname}.png")
    fig_cmp = os.path.join(args.out_fig_dir, f"compare_h_vs_fisher_{args.nickname}.png")
    out_json = os.path.join(args.out_data_dir, f"train_phase_{args.nickname}.json")
    out_csv = os.path.join(args.out_data_dir, f"train_phase_{args.nickname}.csv")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=4, ensure_ascii=False)
    save_train_phase_csv(analysis, out_csv)
    plot_train_per_sample_h(analysis, nickname=args.nickname, out_img_path=fig_h, dpi=300)
    plot_compare_h_vs_fisher(analysis, nickname=args.nickname, out_img_path=fig_cmp, dpi=300)

    print(f"\n[LƯU JSON] {out_json}")
    print(f"[LƯU CSV]  {out_csv}")
    print(f"[LƯU PNG1] {fig_h} (Đồ thị %h trên tập train, không vẽ V)")
    print(f"[LƯU PNG2] {fig_cmp} (So sánh %h vs Fisher Ratio)")


if __name__ == "__main__":
    main()
