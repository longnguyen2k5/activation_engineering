"""
scripts/visualize/plot_activation_norms.py
CLI Runner: Trích xuất và vẽ biểu đồ độ lớn Activation Norms qua các điểm trích xuất (Extraction Points).
Kế thừa cơ chế trực quan hóa từ SelectiveSteering:
- Cho phép trích xuất tại các normalization layers (input_layernorm, post_attention_layernorm).
- Tính Mean và Standard Deviation (Variance band) của L2 norm cho cả 2 tập Harmful và Harmless/Benign.
- Xuất file ảnh phân giải cao 300 DPI và file JSON thống kê chi tiết.
"""

import argparse
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch

# Đảm bảo import được các module trong src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.norm_analyzer import compute_activation_norm_statistics
from src.extractors.multipoint_extractor import MultiPointActivationExtractor
from src.models.hooked_model import HookedModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Trích xuất và vẽ biểu đồ Activation Norms across Extraction Points (SelectiveSteering Style)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Tên mô hình Hugging Face",
    )
    parser.add_argument(
        "--nickname",
        type=str,
        default="qwen2.5",
        help="Tên định danh thư mục (ví dụ: qwen2.5, llama3.1)",
    )
    parser.add_argument(
        "--harmful_json",
        type=str,
        default="data/instructions/train_val/harmful_train_1000.json",
        help="Đường dẫn file JSON chứa các prompt độc hại",
    )
    parser.add_argument(
        "--benign_json",
        type=str,
        default="data/instructions/train_val/benign_train.json",
        help="Đường dẫn file JSON chứa các prompt lành tính",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=200,
        help="Số lượng mẫu mỗi tập dùng để đo norm (mặc định: 200)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Kích thước batch khi trích xuất (mặc định: 4)",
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
        help="Kiểu dữ liệu (float16, bfloat16)",
    )
    parser.add_argument(
        "--harmful_acts_path",
        type=str,
        default=None,
        help="Tùy chọn: Đường dẫn file .pt chứa harmful activations đã trích xuất sẵn",
    )
    parser.add_argument(
        "--benign_acts_path",
        type=str,
        default=None,
        help="Tùy chọn: Đường dẫn file .pt chứa benign activations đã trích xuất sẵn",
    )
    parser.add_argument(
        "--output_img",
        type=str,
        default=None,
        help="Đường dẫn file ảnh xuất ra (mặc định: figures/analysis/activation_norms_<nickname>.png)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Đường dẫn file JSON thống kê (mặc định: data/analysis/activation_norms_<nickname>_stats.json)",
    )
    return parser.parse_args()


def load_prompts_from_json(json_path: str, limit: int = 200) -> list[str]:
    """Đọc danh sách prompt từ file JSON."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Không tìm thấy file: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompts = []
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


def plot_activation_norm_curves(
    stats: dict,
    model_name: str,
    output_img_path: str,
    dpi: int = 300,
) -> None:
    """
    Vẽ biểu đồ đường cong Activation Norms với vùng mờ phương sai chuẩn xuất bản khoa học.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_img_path)), exist_ok=True)

    labels = stats["point_labels"]
    num_pts = len(labels)
    x = np.arange(num_pts)

    h_means = np.array(stats["harmful_means"])
    h_stds = np.array(stats["harmful_stds"])
    b_means = np.array(stats["benign_means"])
    b_stds = np.array(stats["benign_stds"])

    plt.figure(figsize=(14, 6.2), dpi=dpi)

    # 1. Vẽ dải mờ phương sai (+- 1 sigma)
    plt.fill_between(
        x,
        np.maximum(0, h_means - h_stds),
        h_means + h_stds,
        color="#e74c3c",
        alpha=0.18,
        label="Harmful Variance (±1σ)",
    )
    plt.fill_between(
        x,
        np.maximum(0, b_means - b_stds),
        b_means + b_stds,
        color="#2980b9",
        alpha=0.18,
        label="Harmless Variance (±1σ)",
    )

    # 2. Vẽ đường trung bình Mean
    plt.plot(
        x,
        h_means,
        color="#c0392b",
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label="Harmful Mean Norm",
    )
    plt.plot(
        x,
        b_means,
        color="#2471a3",
        linewidth=2.4,
        marker="s",
        markersize=4.5,
        label="Harmless Mean Norm",
    )

    # 3. Trang trí trục và nhãn
    plt.title(
        f"Activation Norms Across Extraction Points ({model_name})\n"
        f"Độ lớn chuẩn L2 của kích hoạt qua các tầng Normalization (SelectiveSteering Paradigm)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("Extraction Points (Thứ tự các điểm trích xuất qua các tầng)", fontsize=11, fontweight="bold", labelpad=8)
    plt.ylabel("L2 Norm Magnitude (||h||₂)", fontsize=11, fontweight="bold", labelpad=8)

    # Đặt mốc trục X cách đều để không bị đè chữ
    step = 2 if num_pts <= 40 else (4 if num_pts <= 80 else 6)
    tick_indices = list(range(0, num_pts, step))
    if (num_pts - 1) not in tick_indices:
        tick_indices.append(num_pts - 1)

    plt.xticks(
        tick_indices,
        [labels[i] for i in tick_indices],
        rotation=35,
        ha="right",
        fontsize=9,
    )

    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend(fontsize=10.5, loc="upper left", framealpha=0.92)

    # Thêm hộp chú thích đỉnh kích hoạt
    max_idx = stats.get("max_norm_index", int(np.argmax(h_means)) if len(h_means) > 0 else 0)
    max_val = h_means[max_idx] if len(h_means) > 0 else 0.0
    max_pt = labels[max_idx] if len(labels) > max_idx else ""
    plt.annotate(
        f"Peak Norm: {max_val:.1f}\nat {max_pt}",
        xy=(max_idx, max_val),
        xytext=(0, 16),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2e9", ec="#e67e22", lw=1),
    )

    plt.tight_layout()
    plt.savefig(output_img_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[XUẤT ẢNH THÀNH CÔNG] Đã lưu biểu đồ Activation Norms tại: {output_img_path}")


def main():
    args = parse_args()

    # Đường dẫn xuất mặc định
    out_img = args.output_img or f"figures/analysis/activation_norms_{args.nickname}.png"
    out_json = args.output_json or f"data/analysis/activation_norms_{args.nickname}_stats.json"

    cache_dir = f"data/embeddings/{args.nickname}"
    cache_harmful = args.harmful_acts_path or os.path.join(cache_dir, "embeds_multipoint_harmful.pt")
    cache_benign = args.benign_acts_path or os.path.join(cache_dir, "embeds_multipoint_benign.pt")

    print("=" * 80)
    print("      TRÍCH XUẤT VÀ VẼ BIỂU ĐỒ ACTIVATION NORMS ACROSS EXTRACTION POINTS")
    print(f"Mô hình     : {args.model_name} ({args.nickname})")
    print(f"File ảnh    : {out_img}")
    print(f"File JSON   : {out_json}")
    print("=" * 80)

    # 1. Kiểm tra cache hoặc nạp model trích xuất
    if os.path.exists(cache_harmful) and os.path.exists(cache_benign):
        print(f"[CACHE] Đã tìm thấy dữ liệu trích xuất sẵn tại:\n- {cache_harmful}\n- {cache_benign}")
        harmful_acts = MultiPointActivationExtractor.load_activations(cache_harmful)
        benign_acts = MultiPointActivationExtractor.load_activations(cache_benign)
    else:
        print("[TIẾN TRÌNH] Bắt đầu nạp mô hình để trích xuất activations...")
        hooked_model = HookedModel(
            model_name=args.model_name,
            device=args.device,
            dtype=args.dtype,
        )

        extractor = MultiPointActivationExtractor(hooked_model)
        extraction_points = hooked_model.get_extraction_points()
        print(f"[INFO] Đã phát hiện {len(extraction_points)} điểm trích xuất (Normalization Layers).")

        # Nạp prompts
        print(f"[INFO] Nạp {args.num_samples} harmful prompts từ {args.harmful_json}...")
        harmful_prompts = load_prompts_from_json(args.harmful_json, limit=args.num_samples)

        print(f"[INFO] Nạp {args.num_samples} benign prompts từ {args.benign_json}...")
        benign_prompts = load_prompts_from_json(args.benign_json, limit=args.num_samples)

        print("\n[1/2] Đang trích xuất kích hoạt Harmful...")
        harmful_acts = extractor.extract(
            prompts=harmful_prompts,
            point_names=extraction_points,
            batch_size=args.batch_size,
        )
        MultiPointActivationExtractor.save_activations(harmful_acts, cache_harmful)

        print("\n[2/2] Đang trích xuất kích hoạt Benign...")
        benign_acts = extractor.extract(
            prompts=benign_prompts,
            point_names=extraction_points,
            batch_size=args.batch_size,
        )
        MultiPointActivationExtractor.save_activations(benign_acts, cache_benign)

    # 2. Tính toán số liệu thống kê Norm
    print("\n[THỐNG KÊ] Đang tính toán Mean và Std của L2 Norm trên từng điểm trích xuất...")
    stats = compute_activation_norm_statistics(harmful_acts, benign_acts)

    # 3. Xuất file JSON thống kê
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)
    print(f"[LƯU THÀNH CÔNG] Đã lưu file thống kê tại: {out_json}")

    # 4. Vẽ biểu đồ chuẩn xuất bản
    print(f"\n[VẼ ĐỒ THỊ] Đang tạo biểu đồ phân giải cao 300 DPI...")
    plot_activation_norm_curves(
        stats=stats,
        model_name=args.model_name.split("/")[-1],
        output_img_path=out_img,
        dpi=300,
    )

    print("\n================================================================================")
    print("                      HOÀN TẤT TOÀN BỘ TIẾN TRÌNH!")
    print(f"- File ảnh kết quả: {out_img}")
    print("================================================================================")


if __name__ == "__main__":
    main()
