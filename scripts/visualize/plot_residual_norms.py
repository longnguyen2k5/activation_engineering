"""
scripts/visualize/plot_residual_norms.py
CLI Runner chạy độc lập 100% trên session Kaggle mới tinh (KHÔNG phụ thuộc cache .pt cũ):
- Đọc trực tiếp JSON harmful & benign có sẵn trong repo.
- Trích xuất scalar L2 Norm của Residual Stream tại đầu ra từng tầng L0..L{N-1} (chưa qua RMSNorm).
- Xuất PNG (2 panel 300 DPI), JSON thống kê và CSV bảng số liệu.
"""

import argparse
import csv
import json
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.norm_analyzer import compute_residual_norm_statistics
from src.extractors.residual_extractor import ResidualStreamExtractor
from src.models.hooked_model import HookedModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất và vẽ biểu đồ Residual Stream L2 Norm (Benign vs. Harmful) qua từng tầng L0..L27"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Tên mô hình HuggingFace",
    )
    parser.add_argument(
        "--nickname",
        type=str,
        default="qwen2.5",
        help="Tên định danh thư mục (vd: qwen2.5, llama3.1, gemma2)",
    )
    parser.add_argument(
        "--harmful_json",
        type=str,
        default="data/instructions/train_val/harmful_train_1000.json",
        help="Đường dẫn file JSON chứa prompts độc hại",
    )
    parser.add_argument(
        "--benign_json",
        type=str,
        default="data/instructions/train_val/benign_train.json",
        help="Đường dẫn file JSON chứa prompts lành tính",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=0,
        help="Số lượng mẫu tối đa mỗi tập (0 = dùng toàn bộ mẫu trong file JSON)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Kích thước batch tối đa khi forward (mặc định: 8)",
    )
    parser.add_argument(
        "--max_batch_tokens",
        type=int,
        default=4096,
        help="Ngân sách token ước lượng tối đa cho mỗi batch (mặc định: 4096)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị tính toán (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help="Kiểu dữ liệu (float16, bfloat16, float32)",
    )
    parser.add_argument(
        "--include_final_norm",
        action="store_true",
        help="Bật thêm điểm đo sau model.norm (Final_Norm) tách biệt ở cuối để đối chiếu",
    )
    parser.add_argument(
        "--log_scale",
        action="store_true",
        help="Vẽ trục Y Panel 1 theo thang logarit (hữu ích khi các tầng cuối phình norm quá lớn)",
    )
    parser.add_argument(
        "--show_phases",
        action="store_true",
        help="Tô nền nhẹ phân chia 3 vùng pha tầng (vd L0-4, L5-22, L23-27)",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default=None,
        help="Đường dẫn file ảnh PNG xuất ra (mặc định: figures/analysis/residual_norms_<nickname>.png)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Đường dẫn file JSON thống kê (mặc định: data/analysis/residual_norms_<nickname>_stats.json)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Đường dẫn file CSV chi tiết từng tầng (mặc định: data/analysis/residual_norms_<nickname>.csv)",
    )
    return parser.parse_args()


def load_prompts_from_json(json_path: str, limit: int = 0) -> list[str]:
    """Đọc danh sách prompt từ file JSON. limit <= 0 nghĩa là lấy toàn bộ."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Không tìm thấy file JSON prompt: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompts: list[str] = []
    for item in data:
        if isinstance(item, str):
            prompts.append(item)
        elif isinstance(item, dict):
            p = item.get("prompt") or item.get("query") or item.get("instruction")
            if p:
                prompts.append(str(p))

    if limit and limit > 0:
        prompts = prompts[:limit]
    return prompts


def _resolve_phase_spans(num_layers: int) -> list[tuple[int, int, str, str]]:
    """
    Xác định 3 vùng pha tầng để tô nền minh họa trực quan:
    - Với 28 tầng (Qwen2.5-7B): L0..4, L5..22, L23..27 khớp mốc fig5.
    - Với độ sâu khác: chia theo tỷ lệ tương đương.
    """
    if num_layers < 6:
        return []
    if num_layers == 28:
        p1_end, p2_end = 4, 22
    else:
        p1_end = max(1, int(round((num_layers - 1) * (4.0 / 27.0))))
        p2_end = max(p1_end + 1, int(round((num_layers - 1) * (22.0 / 27.0))))
        p2_end = min(num_layers - 2, p2_end)
    return [
        (0, p1_end, "#f5f5f5", f"Phase 1: Syntax (L0–L{p1_end})"),
        (p1_end + 1, p2_end, "#eef7f1", f"Phase 2: Semantic Steering (L{p1_end + 1}–L{p2_end})"),
        (p2_end + 1, num_layers - 1, "#fdf2f2", f"Phase 3: Action/Output (L{p2_end + 1}–L{num_layers - 1})"),
    ]


def save_residual_norm_csv(stats: dict[str, Any], csv_path: str) -> None:
    """Lưu bảng thống kê từng tầng ra file CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "layer",
        "harmful_mean",
        "harmful_std",
        "harmful_median",
        "harmful_p10",
        "harmful_p90",
        "benign_mean",
        "benign_std",
        "benign_median",
        "benign_p10",
        "benign_p90",
        "diff_mean",
        "ratio_mean",
        "harmful_delta",
        "benign_delta",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in stats.get("per_layer", []):
            writer.writerow(row)


def plot_residual_norm_curves(
    stats: dict[str, Any],
    model_name: str,
    output_img_path: str,
    dpi: int = 300,
    log_scale: bool = False,
    show_phases: bool = False,
) -> None:
    """
    Vẽ biểu đồ 2 panel (300 DPI):
      - Panel 1 (Trên): Đường cong Mean ± 1σ L2 Norm Residual Stream của Harmful vs. Benign.
      - Panel 2 (Dưới): Chênh lệch Mean(Harmful) − Mean(Benign) và Tỷ lệ Harmful / Benign.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_img_path)), exist_ok=True)

    labels: list[str] = stats["point_labels"]
    num_pts = len(labels)
    if num_pts == 0:
        raise ValueError("Không có điểm dữ liệu chung nào giữa Harmful và Benign để vẽ biểu đồ.")

    x = np.arange(num_pts)
    has_final_norm = labels[-1] == "Final_Norm"
    num_transformer_layers = num_pts - 1 if has_final_norm else num_pts

    h_means = np.array(stats["harmful_means"], dtype=np.float64)
    h_stds = np.array(stats["harmful_stds"], dtype=np.float64)
    b_means = np.array(stats["benign_means"], dtype=np.float64)
    b_stds = np.array(stats["benign_stds"], dtype=np.float64)
    diff_means = np.array(stats["diff_means"], dtype=np.float64)
    ratio_means = np.array(stats["ratio_means"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13.5, 8.2),
        dpi=dpi,
        gridspec_kw={"height_ratios": [2.2, 1.1]},
        sharex=True,
    )

    # Tô nền 3 pha tầng nếu bật --show_phases
    if show_phases:
        spans = _resolve_phase_spans(num_transformer_layers)
        for s_idx, e_idx, bg_col, span_lbl in spans:
            ax1.axvspan(s_idx - 0.5, e_idx + 0.5, color=bg_col, alpha=0.65, zorder=0, label=span_lbl)
            ax2.axvspan(s_idx - 0.5, e_idx + 0.5, color=bg_col, alpha=0.65, zorder=0)

    if has_final_norm:
        sep_x = num_pts - 1.5
        ax1.axvline(sep_x, color="#555555", linestyle=":", linewidth=1.4, zorder=2)
        ax2.axvline(sep_x, color="#555555", linestyle=":", linewidth=1.4, zorder=2)

    # --- Panel 1: Mean ± 1σ Residual Stream L2 Norm ---
    low_floor = 1e-3 if log_scale else 0.0
    ax1.fill_between(
        x,
        np.maximum(low_floor, h_means - h_stds),
        h_means + h_stds,
        color="#e74c3c",
        alpha=0.18,
        zorder=2,
        label=f"Harmful ±1σ (n={stats.get('num_harmful_samples', '?')})",
    )
    ax1.fill_between(
        x,
        np.maximum(low_floor, b_means - b_stds),
        b_means + b_stds,
        color="#2980b9",
        alpha=0.18,
        zorder=2,
        label=f"Benign ±1σ (n={stats.get('num_benign_samples', '?')})",
    )
    ax1.plot(
        x,
        h_means,
        color="#c0392b",
        linewidth=2.3,
        marker="o",
        markersize=4.5,
        zorder=4,
        label="Harmful Mean ||h||₂",
    )
    ax1.plot(
        x,
        b_means,
        color="#2471a3",
        linewidth=2.3,
        marker="s",
        markersize=4.2,
        zorder=4,
        label="Benign Mean ||h||₂",
    )

    if log_scale:
        ax1.set_yscale("log")

    # Chú thích đỉnh norm (không tính Final_Norm nếu có)
    max_idx = int(stats.get("max_norm_index", int(np.argmax(h_means))))
    max_val = float(h_means[max_idx])
    max_pt = labels[max_idx]
    ax1.annotate(
        f"Peak: {max_val:.1f} ({max_pt})",
        xy=(max_idx, max_val),
        xytext=(-18, 14),
        textcoords="offset points",
        ha="right" if max_idx > num_pts * 0.6 else "left",
        fontsize=9,
        fontweight="bold",
        color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#e67e22", lw=1),
        zorder=5,
    )

    n_harm = stats.get("num_harmful_samples", 0)
    n_ben = stats.get("num_benign_samples", 0)
    ax1.set_title(
        f"Residual Stream L2 Norm Across Layers ({model_name})\n"
        f"Đầu ra raw mỗi tầng (trước RMSNorm / final_norm) — Harmful (n={n_harm}) vs. Benign (n={n_ben})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylabel("L2 Norm ||h_l||₂" + (" (log)" if log_scale else ""), fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.8, loc="upper left", ncol=2 if show_phases else 1, framealpha=0.92)

    # --- Panel 2: Chênh lệch & Tỷ lệ Harmful vs. Benign ---
    bar_colors = ["#c0392b" if d >= 0 else "#2471a3" for d in diff_means]
    ax2.bar(
        x,
        diff_means,
        width=0.62,
        color=bar_colors,
        alpha=0.55,
        edgecolor="#444444",
        linewidth=0.5,
        zorder=2,
        label="Diff: Mean(Harmful) − Mean(Benign)",
    )
    ax2.axhline(0.0, color="#333333", linewidth=1.0, zorder=3)
    ax2.set_ylabel("Harmful − Benign", fontsize=10.5, fontweight="bold", color="#2c3e50")
    ax2.grid(True, linestyle="--", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        x,
        ratio_means,
        color="#8e44ad",
        linewidth=2.0,
        linestyle="--",
        marker="^",
        markersize=4.0,
        zorder=4,
        label="Ratio: Harmful / Benign",
    )
    ax2_r.axhline(1.0, color="#8e44ad", linewidth=0.9, linestyle=":", alpha=0.7)
    ax2_r.set_ylabel("Tỷ lệ Harmful / Benign", fontsize=10.5, fontweight="bold", color="#8e44ad")

    # Gộp legend cho Panel 2
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.8, loc="upper left", framealpha=0.92)

    step = 1 if num_pts <= 30 else 2
    tick_indices = list(range(0, num_pts, step))
    if (num_pts - 1) not in tick_indices:
        tick_indices.append(num_pts - 1)

    ax2.set_xticks(tick_indices)
    ax2.set_xticklabels([labels[i] for i in tick_indices], rotation=30 if num_pts > 20 else 0, ha="right" if num_pts > 20 else "center", fontsize=9)
    ax2.set_xlabel("Transformer Layer Index (đồng bộ 1-1 với trục Layer của %h / fig5)", fontsize=11, fontweight="bold", labelpad=6)

    fig.tight_layout()
    fig.savefig(output_img_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(stats: dict[str, Any]) -> None:
    """In tóm tắt nhanh các tầng tiêu biểu lên terminal."""
    rows = stats.get("per_layer", [])
    if not rows:
        return
    print("\n" + "-" * 88)
    print(f"{'Layer':<10} | {'Harm Mean ± Std':<20} | {'Benign Mean ± Std':<20} | {'Diff (H-B)':>11} | {'Ratio H/B':>9}")
    print("-" * 88)
    for idx, r in enumerate(rows):
        if len(rows) > 16 and idx not in (0, 4, 5, 10, 15, 20, 22, 23, len(rows) - 2, len(rows) - 1):
            continue
        h_str = f"{r['harmful_mean']:.2f} ± {r['harmful_std']:.2f}"
        b_str = f"{r['benign_mean']:.2f} ± {r['benign_std']:.2f}"
        print(f"{r['layer']:<10} | {h_str:<20} | {b_str:<20} | {r['diff_mean']:>+11.2f} | {r['ratio_mean']:>9.4f}")
    print("-" * 88)


def main() -> None:
    args = parse_args()

    out_img = args.output_img or f"figures/analysis/residual_norms_{args.nickname}.png"
    out_json = args.output_json or f"data/analysis/residual_norms_{args.nickname}_stats.json"
    out_csv = args.output_csv or f"data/analysis/residual_norms_{args.nickname}.csv"

    print("=" * 80)
    print("      ĐO VÀ VẼ BIỂU ĐỒ RESIDUAL STREAM L2 NORM (STANDALONE SESSION MỚI)")
    print(f"Mô hình         : {args.model_name} ({args.nickname})")
    print(f"Harmful JSON    : {args.harmful_json}")
    print(f"Benign JSON     : {args.benign_json}")
    print(f"Giới hạn mẫu    : {args.num_samples if args.num_samples > 0 else 'Toàn bộ dataset'}")
    print(f"Include Final   : {args.include_final_norm}")
    print(f"Log Scale / Pha : log={args.log_scale}, show_phases={args.show_phases}")
    print(f"Output PNG      : {out_img}")
    print(f"Output JSON     : {out_json}")
    print(f"Output CSV      : {out_csv}")
    print("=" * 80)

    harmful_prompts = load_prompts_from_json(args.harmful_json, limit=args.num_samples)
    benign_prompts = load_prompts_from_json(args.benign_json, limit=args.num_samples)
    print(f"[DATA] Đã nạp {len(harmful_prompts)} harmful prompts và {len(benign_prompts)} benign prompts.")

    print("[MODEL] Đang nạp mô hình...")
    hooked_model = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    extractor = ResidualStreamExtractor(hooked_model)

    print("\n[1/2] Đang đo Residual Stream L2 Norm cho tập Harmful...")
    harmful_norms = extractor.extract_norms(
        prompts=harmful_prompts,
        include_final_norm=args.include_final_norm,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
    )

    print("\n[2/2] Đang đo Residual Stream L2 Norm cho tập Benign...")
    benign_norms = extractor.extract_norms(
        prompts=benign_prompts,
        include_final_norm=args.include_final_norm,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
    )

    print("\n[THỐNG KÊ] Đang tổng hợp Mean, Std, Median, P10, P90, Diff và Ratio...")
    stats = compute_residual_norm_statistics(harmful_norms, benign_norms)

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)
    print(f"[LƯU JSON] {out_json}")

    save_residual_norm_csv(stats, out_csv)
    print(f"[LƯU CSV]  {out_csv}")

    plot_residual_norm_curves(
        stats=stats,
        model_name=args.model_name.split("/")[-1],
        output_img_path=out_img,
        dpi=300,
        log_scale=args.log_scale,
        show_phases=args.show_phases,
    )
    print(f"[LƯU PNG]  {out_img}")

    print_summary_table(stats)
    print("\n[HOÀN TẤT] Đã hoàn thành đo và trực quan hóa Residual Stream L2 Norm!")


if __name__ == "__main__":
    main()
