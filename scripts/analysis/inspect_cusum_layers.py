"""
scripts/analysis/inspect_cusum_layers.py
Kiểm tra & trực quan hóa dải tầng được chọn bởi công thức CUSUM + thuật toán Kadane
trên đường cong % phần riêng Gram-Schmidt (C = B̂ + V̂).

Hỗ trợ 2 chế độ:
  1. Standalone trên session Kaggle mới tinh (chỉ cần git clone): forward streaming cộng dồn
     vector đơn vị trực tiếp trong hook (tốn < 10 MB RAM), KHÔNG cần file .pt hay .csv cũ.
  2. Offline trên CPU: đọc trực tiếp từ `gram_schmidt_summary.csv` (--gs_csv)
     hoặc `cluster_metrics_*.json` (--metrics_json).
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

from scripts.analysis.extract_cluster_embeddings import (
    discover_cluster_datasets,
    load_prompts_ordered,
)
from src.analysis.layer_selector import select_layers_multi_group
from src.extractors.residual_extractor import (
    _build_length_sorted_index_batches,
    _forward_causal_lm_safe,
    _safe_cuda_cleanup,
)
from src.models.hooked_model import HookedModel

FAST_PRESET_GROUPS = ("benign_train", "harmful_train", "advbench", "aim", "renellm", "xstest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dải tầng được chọn bởi CUSUM (Kadane) từ Gram-Schmidt % phần riêng"
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--nickname", type=str, default="qwen2.5")
    parser.add_argument(
        "--gs_csv",
        type=str,
        default=None,
        help="Tùy chọn CPU: đọc trực tiếp file gram_schmidt_summary.csv",
    )
    parser.add_argument(
        "--metrics_json",
        type=str,
        default=None,
        help="Tùy chọn CPU: đọc trực tiếp file cluster_metrics_<nickname>.json hoặc gram_schmidt_metrics_*.json",
    )
    parser.add_argument(
        "--group_preset",
        type=str,
        default="fast",
        choices=["fast", "all"],
        help="Chế độ standalone: 'fast' (6 tập đại diện ~1.5 phút) hoặc 'all' (toàn bộ benchmark ~2.5 phút)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=0,
        help="Giới hạn số mẫu mỗi tập ở chế độ standalone (0 = dùng toàn bộ 100%% dữ liệu)",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_batch_tokens", type=int, default=4096)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument(
        "--use_final_norm",
        action="store_true",
        help="Dùng đầu ra model.norm cho tầng cuối (giống ActivationExtractor cũ) thay vì raw layers[L-1]",
    )
    parser.add_argument(
        "--tau_mode",
        type=str,
        default="mean_span",
        choices=["mean_span", "median_abs_step", "zero"],
        help="Cách tính ngưỡng dốc tau của CUSUM (mặc định: mean_span = (max-min)/(L-1))",
    )
    parser.add_argument("--min_layers", type=int, default=2)
    parser.add_argument("--benign_ref_key", type=str, default="benign_train")
    parser.add_argument("--output_img", type=str, default=None)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--output_csv", type=str, default=None)
    return parser.parse_args()


def load_curves_from_gs_csv(csv_path: str) -> tuple[list[int], dict[str, list[float]]]:
    """Đọc các cột `*_centroid_pct_perp` từ `gram_schmidt_summary.csv`."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy file CSV: {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"File CSV rỗng: {csv_path}")

    layers = [int(r["layer"]) for r in rows]
    suffix = "_centroid_pct_perp"
    group_cols = [c for c in rows[0].keys() if c.endswith(suffix)]

    curves: dict[str, list[float]] = {}
    for col in group_cols:
        g_name = col[: -len(suffix)]
        vals: list[float] = []
        valid = True
        for r in rows:
            raw = (r.get(col) or "").strip()
            if raw == "":
                valid = False
                break
            vals.append(float(raw))
        if valid and len(vals) == len(layers):
            curves[g_name] = vals

    if not curves:
        raise ValueError(f"Không tìm thấy cột {suffix} đầy đủ nào trong {csv_path}")
    return layers, curves


def load_curves_from_metrics_json(json_path: str) -> tuple[list[int], dict[str, list[float]]]:
    """Đọc các đường cong `centroid_pct_contrastive_norm` từ JSON phân tích cụm."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Không tìm thấy file JSON: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("layers", [])
    if not records:
        raise ValueError(f"Không có danh sách 'layers' trong {json_path}")

    layers = [int(r["layer"]) for r in records]
    all_groups = set()
    for r in records:
        all_groups.update(r.get("gram_schmidt", {}).keys())

    curves: dict[str, list[float]] = {}
    for g_name in sorted(all_groups):
        vals: list[float] = []
        valid = True
        for r in records:
            gs_entry = r.get("gram_schmidt", {}).get(g_name, {})
            if "centroid_pct_contrastive_norm" not in gs_entry:
                valid = False
                break
            vals.append(float(gs_entry["centroid_pct_contrastive_norm"]))
        if valid and len(vals) == len(layers):
            curves[g_name] = vals

    if not curves:
        raise ValueError(f"Không trích được đường cong Gram-Schmidt nào từ {json_path}")
    return layers, curves


def _gs_contrastive_pct(mean_group_vec: np.ndarray, b_hat: np.ndarray) -> float:
    """Tính tỷ lệ % phần riêng Gram-Schmidt đối xứng C = B̂ + V̂ từ vector trung bình chuẩn hóa."""
    v_norm = float(np.linalg.norm(mean_group_vec))
    if v_norm <= 1e-8:
        return 0.0
    v_hat = mean_group_vec / v_norm
    c_vec = b_hat + v_hat
    c_norm_sq = float(np.dot(c_vec, c_vec))
    if c_norm_sq > 1e-12:
        v_par = (float(np.dot(mean_group_vec, c_vec)) / c_norm_sq) * c_vec
    else:
        v_par = np.zeros_like(mean_group_vec)
    v_perp = mean_group_vec - v_par
    return round(float(np.linalg.norm(v_perp) / v_norm * 100.0), 4)


@torch.no_grad()
def extract_group_mean_unit_vectors(
    hooked_model: HookedModel,
    prompts: list[str],
    batch_size: int = 8,
    max_batch_tokens: int | None = 4096,
    use_final_norm: bool = False,
    token_position: int = -1,
    desc: str = "Streaming GS vectors",
) -> torch.Tensor:
    """
    Forward streaming toàn bộ prompt và chỉ cộng dồn vector đơn vị (h / ||h||) trên từng tầng.
    Trả về Tensor [num_layers, hidden_dim] chứa vector trung bình của các vector đơn vị.
    """
    num_layers = len(hooked_model.layers)
    hidden_dim = hooked_model.hidden_dim
    if not prompts:
        return torch.zeros((num_layers, hidden_dim), dtype=torch.float32)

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

    running_sums = [torch.zeros(hidden_dim, dtype=torch.float32) for _ in range(num_layers)]
    layer_counts = [0 for _ in range(num_layers)]
    batch_buf: dict[int, torch.Tensor] = {}

    backbone = getattr(hooked_model.model, "model", getattr(hooked_model.model, "transformer", hooked_model.model))
    final_norm = getattr(backbone, "norm", getattr(backbone, "ln_f", None))

    def _make_hook(l_idx: int):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            tok_vec = hidden[:, token_position, :].detach().float()
            unit_vec = tok_vec / (torch.norm(tok_vec, dim=-1, keepdim=True) + 1e-8)
            batch_buf[l_idx] = unit_vec.sum(dim=0).cpu()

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
            try:
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                )
                inputs = {k: v.to(hooked_model.device) for k, v in inputs.items()}
                _forward_causal_lm_safe(hooked_model.model, inputs)
                for l_idx, vec_sum in batch_buf.items():
                    running_sums[l_idx] += vec_sum
                    layer_counts[l_idx] += len(batch_indices)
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
                    single_inputs = tokenizer(
                        [formatted[single_idx]],
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    single_inputs = {k: v.to(hooked_model.device) for k, v in single_inputs.items()}
                    try:
                        _forward_causal_lm_safe(hooked_model.model, single_inputs)
                        for l_idx, vec_sum in batch_buf.items():
                            running_sums[l_idx] += vec_sum
                            layer_counts[l_idx] += 1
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

    means = []
    for l_idx in range(num_layers):
        cnt = max(layer_counts[l_idx], 1)
        means.append(running_sums[l_idx] / float(cnt))
    return torch.stack(means, dim=0)


def compute_curves_standalone(args: argparse.Namespace) -> tuple[list[int], dict[str, list[float]]]:
    """Chạy trực tiếp trên session mới tinh từ model HuggingFace và các JSON trong data/instructions/."""
    datasets = discover_cluster_datasets(args.nickname)
    if args.group_preset == "fast":
        datasets = [d for d in datasets if d["name"] in FAST_PRESET_GROUPS]

    if not datasets:
        raise FileNotFoundError(f"Không tìm thấy bộ dữ liệu nào cho nickname '{args.nickname}'.")

    print("[STANDALONE] Danh sách tập sẽ đo (running-sum unit vectors, không lưu .pt):")
    loaded_prompts: dict[str, list[str]] = {}
    for d in datasets:
        prompts = [p for p in load_prompts_ordered(d["path"], d["col"], sample_limit=args.num_samples) if p]
        if prompts:
            loaded_prompts[d["name"]] = prompts
            print(f"  - {d['name']:<18}: {len(prompts)} mẫu ({d['path']})")

    if args.benign_ref_key not in loaded_prompts:
        raise ValueError(f"Thiếu tập tham chiếu benign '{args.benign_ref_key}'.")

    print(f"\n[MODEL] Đang nạp {args.model_name} ({args.device}, {args.dtype})...")
    hooked_model = HookedModel(model_name=args.model_name, device=args.device, dtype=args.dtype)
    num_layers = len(hooked_model.layers)

    group_means: dict[str, np.ndarray] = {}
    for g_name, prompts in loaded_prompts.items():
        mean_mat = extract_group_mean_unit_vectors(
            hooked_model=hooked_model,
            prompts=prompts,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
            use_final_norm=args.use_final_norm,
            desc=f"GS streaming [{g_name}]",
        )
        group_means[g_name] = mean_mat.numpy().astype(np.float64)

    ref_mat = group_means[args.benign_ref_key]
    curves: dict[str, list[float]] = {g: [] for g in group_means.keys()}
    for l_idx in range(num_layers):
        b_vec = ref_mat[l_idx]
        b_hat = b_vec / max(float(np.linalg.norm(b_vec)), 1e-8)
        for g_name, mat in group_means.items():
            curves[g_name].append(_gs_contrastive_pct(mat[l_idx], b_hat))

    return list(range(num_layers)), curves


def save_cusum_trace_csv(result: dict[str, Any], csv_path: str) -> None:
    """Xuất bảng trace từng tầng và dải tầng được chọn ra CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    agg = result["agg_result"]
    groups = [g for g in result["per_group"].keys()]

    fieldnames = ["layer", "agg_score_pct", "delta_s", "tau", "cusum_step", "kadane_cur_sum", "in_selected", "phase_tag"]
    for g in groups:
        fieldnames.append(f"{g}_pct")

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(agg["trace"]):
            out_row = {
                "layer": row["layer"],
                "agg_score_pct": row["score"],
                "delta_s": row["delta_s"],
                "tau": agg["tau"],
                "cusum_step": row["cusum_step"],
                "kadane_cur_sum": row["kadane_cur_sum"],
                "in_selected": row["in_selected"],
                "phase_tag": row["phase_tag"],
            }
            for g in groups:
                out_row[f"{g}_pct"] = result["per_group"][g]["scores"][idx]
            writer.writerow(out_row)


def plot_cusum_selection(
    result: dict[str, Any],
    nickname: str,
    output_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ biểu đồ 3 panel:
      - Panel 1: Đường cong S(l) từng nhóm + AGG_MEAN + đoạn thẳng độ dốc tau + vùng chọn xanh.
      - Panel 2: Cột lãi/lỗ từng tầng d(l) = ΔS(l) - tau (nhìn rõ răng cưa và chỗ bẻ gãy sang âm).
      - Panel 3: Đường tích lũy Kadane cur_sum(l) & so sánh dải tầng chọn giữa từng benchmark.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_img_path)), exist_ok=True)

    agg = result["agg_result"]
    layers = np.array(result["layers"])
    agg_scores = np.array(agg["scores"], dtype=np.float64)
    trace = agg["trace"]
    steps = np.array([r["cusum_step"] for r in trace], dtype=np.float64)
    cur_sums = np.array([r["kadane_cur_sum"] for r in trace], dtype=np.float64)

    s_l = agg["start_layer"]
    e_l = agg["end_layer"]
    a_l = agg["anchor_layer"]
    a_idx = agg["anchor_idx"]
    e_idx = agg["end_idx"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13.5, 11.0), dpi=dpi, gridspec_kw={"height_ratios": [1.5, 1.0, 1.3]})

    # --- Panel 1: Đường cong S(l) & Dải chọn CUSUM ---
    ax1.axvspan(s_l - 0.5, e_l + 0.5, color="#d4efdf", alpha=0.65, zorder=0, label=f"CUSUM Selected: L{s_l}..L{e_l} ({len(agg['selected_layers'])} layers)")

    for g_name in result["agg_groups"]:
        g_scores = result["per_group"][g_name]["scores"]
        ax1.plot(layers, g_scores, linewidth=1.1, alpha=0.45, label=g_name)

    ax1.plot(layers, agg_scores, color="#1b2631", linewidth=2.6, marker="o", markersize=4.5, zorder=5, label="AGG_MEAN (Trung bình tấn công)")

    # Vẽ đường thẳng tham chiếu độ dốc tau từ anchor -> end
    anchor_y = agg_scores[a_idx]
    tau_line_x = layers[a_idx : e_idx + 1]
    tau_line_y = anchor_y + agg["tau"] * (tau_line_x - layers[a_idx])
    ax1.plot(tau_line_x, tau_line_y, color="#d35400", linestyle="--", linewidth=1.8, zorder=6, label=f"Đường dốc chuẩn τ = {agg['tau']:.3f}%/layer")

    ax1.axvline(s_l, color="#1e8449", linestyle=":", linewidth=1.5)
    ax1.axvline(e_l, color="#1e8449", linestyle=":", linewidth=1.5)
    ax1.set_title(
        f"CUSUM + Kadane Layer Selection ({nickname} | tau_mode={agg['tau_mode']}, τ={agg['tau']:.3f}%)\n"
        f"Dải tầng chọn tự động: L{s_l} -> L{e_l} (Anchor L{a_l}, Peak L{agg['peak_layer']}={agg['peak_value']:.2f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("% Phần riêng S(l)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=7.8, loc="upper left", ncol=3, framealpha=0.92)
    ax1.set_xticks(layers)

    # --- Panel 2: Điểm lãi/lỗ từng tầng d(l) = ΔS(l) - tau ---
    ax2.axvspan(s_l - 0.5, e_l + 0.5, color="#d4efdf", alpha=0.45, zorder=0)
    bar_cols = ["#27ae60" if v > 0 else "#c0392b" for v in steps]
    ax2.bar(layers, steps, width=0.65, color=bar_cols, alpha=0.78, edgecolor="#333333", linewidth=0.4, zorder=3, label="d(l) = ΔS(l) − τ")
    ax2.axhline(0.0, color="#222222", linewidth=1.0)
    ax2_r = ax2.twinx()
    ax2_r.plot(layers, cur_sums, color="#2471a3", linewidth=2.0, marker="s", markersize=3.8, zorder=5, label="Kadane cur_sum(l)")
    ax2.set_ylabel("Lãi/Lỗ d(l) (%)", fontsize=10.5, fontweight="bold")
    ax2_r.set_ylabel("Tích lũy Kadane", fontsize=10.5, fontweight="bold", color="#2471a3")
    ax2.set_title("Biến thiên từng tầng d(l) = ΔS(l) − τ và Quỹ đạo tích lũy Kadane", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.set_xticks(layers)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left", framealpha=0.92)

    # --- Panel 3: So sánh dải tầng được chọn giữa từng benchmark riêng lẻ ---
    ordered_names = [g for g in result["per_group"].keys() if g not in ("benign_train",)] + ["AGG_MEAN"]
    y_pos = np.arange(len(ordered_names))
    for idx_y, name in enumerate(ordered_names):
        res_g = agg if name == "AGG_MEAN" else result["per_group"][name]
        gs_l = res_g["start_layer"]
        ge_l = res_g["end_layer"]
        is_agg = name == "AGG_MEAN"
        is_xs = name == "xstest"
        col = "#1e8449" if is_agg else ("#7f8c8d" if is_xs else "#2e86c1")
        ax3.barh(
            idx_y,
            ge_l - gs_l + 1,
            left=gs_l - 0.5,
            height=0.62,
            color=col,
            alpha=0.9 if is_agg else 0.72,
            edgecolor="#1b2631" if is_agg else "none",
            linewidth=1.2,
        )
        ax3.text(ge_l + 0.65, idx_y, f"L{gs_l}-L{ge_l} ({len(res_g['selected_layers'])}L, τ={res_g['tau']:.2f})", va="center", fontsize=8.2, fontweight="bold" if is_agg else "normal")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(ordered_names, fontsize=9, fontweight="bold")
    ax3.set_xlim(-0.5, max(layers) + 5.5)
    ax3.set_xticks(layers)
    ax3.set_xlabel("Transformer Layer Index", fontsize=10.5, fontweight="bold")
    ax3.set_title("So sánh dải tầng CUSUM chọn trên từng tập Benchmark riêng lẻ vs. AGG_MEAN", fontsize=11, fontweight="bold")
    ax3.grid(True, axis="x", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def print_inspection_report(result: dict[str, Any]) -> None:
    """In báo cáo trace chi tiết lên terminal để dễ review bằng mắt."""
    agg = result["agg_result"]
    print("\n" + "=" * 96)
    print("         BÁO CÁO CHI TIẾT CHỌN TẦNG BẰNG CUSUM + THUẬT TOÁN KADANE")
    print(f"Nhóm gộp (AGG_MEAN) : {', '.join(result['agg_groups'])}")
    print(f"Ngưỡng dốc tau      : {agg['tau']:.4f}%/layer (tau_mode={agg['tau_mode']})")
    print(f"ĐỈNH tách hướng S(l): Layer {agg['peak_layer']} ({agg['peak_value']:.2f}%)")
    print(f"DẢI TẦNG ĐƯỢC CHỌN  : Layer {agg['start_layer']} -> {agg['end_layer']} ({len(agg['selected_layers'])} tầng) | Anchor = L{agg['anchor_layer']} | Kadane Score = +{agg['best_score']:.2f}%")
    print("=" * 96)
    print(f"{'Layer':>5} | {'AGG S(l)%':>9} | {'ΔS(l)%':>8} | {'d(l)=ΔS-τ':>10} | {'cur_sum':>9} | {'Trạng thái'}")
    print("-" * 96)
    for row in agg["trace"]:
        tag_str = ">>> [SELECTED] <<<" if row["in_selected"] else ("(pha 1: phẳng đầu)" if row["phase_tag"] == "phase_1_pre" else "(pha 3: tụt/bão hòa)")
        print(
            f"{row['layer']:>5} | {row['score']:>8.2f}% | {row['delta_s']:>+7.2f}% | {row['cusum_step']:>+10.3f} | {row['kadane_cur_sum']:>+9.3f} | {tag_str}"
        )

    print("\n" + "-" * 96)
    print("SO SÁNH DẢI TẦNG CHỌN TRÊN TỪNG BENCHMARK RIÊNG LẺ:")
    print(f"{'Nhóm / Benchmark':<20} | {'Dải chọn':<12} | {'Số tầng':>7} | {'τ (%/L)':>9} | {'Đỉnh S(l)':<16} | {'Score'}")
    print("-" * 96)
    for name, res_g in result["per_group"].items():
        if name == "benign_train":
            continue
        rng = f"L{res_g['start_layer']}-L{res_g['end_layer']}"
        pk = f"L{res_g['peak_layer']} ({res_g['peak_value']:.1f}%)"
        print(f"{name:<20} | {rng:<12} | {len(res_g['selected_layers']):>7} | {res_g['tau']:>9.3f} | {pk:<16} | {res_g['best_score']:>+.2f}%")

    print("\n" + "-" * 96)
    print("KIỂM TRA ĐỘ ỔN ĐỊNH KHI ĐỔI CÁCH ĐẶT NGƯỠNG τ (SENSITIVITY CHECK TRÊN AGG_MEAN):")
    for mode, info in result["sensitivity"].items():
        print(f"  - {mode:<16}: {info['range_str']:<10} ({info['num_selected']} tầng) | τ={info['tau']:.4f}% | Anchor=L{info['anchor_layer']} | Score=+{info['best_score']:.2f}%")
    print("-" * 96)


def main() -> None:
    args = parse_args()

    out_img = args.output_img or f"figures/analysis/cusum_layer_selection_{args.nickname}.png"
    out_json = args.output_json or f"data/analysis/cusum_layers_{args.nickname}.json"
    out_csv = args.output_csv or f"data/analysis/cusum_layers_{args.nickname}.csv"

    if args.gs_csv:
        print(f"[OFFLINE CSV] Đọc đường cong Gram-Schmidt từ: {args.gs_csv}")
        layers, curves = load_curves_from_gs_csv(args.gs_csv)
    elif args.metrics_json:
        print(f"[OFFLINE JSON] Đọc đường cong Gram-Schmidt từ: {args.metrics_json}")
        layers, curves = load_curves_from_metrics_json(args.metrics_json)
    else:
        layers, curves = compute_curves_standalone(args)

    result = select_layers_multi_group(
        group_curves=curves,
        layers=layers,
        tau_mode=args.tau_mode,
        min_layers=args.min_layers,
    )

    print_inspection_report(result)

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    print(f"\n[LƯU JSON] {out_json}")

    save_cusum_trace_csv(result, out_csv)
    print(f"[LƯU CSV]  {out_csv}")

    plot_cusum_selection(result, nickname=args.nickname, output_img_path=out_img, dpi=300)
    print(f"[LƯU PNG]  {out_img}")


if __name__ == "__main__":
    main()
