"""
scripts/selective_steer/run_calibrate_selective.py
CLI Hiệu chuẩn (Calibration) cho Selective Steering (arXiv:2601.19375).

Nguyên tắc:
1. Nạp đúng tập dữ liệu huấn luyện dùng chung của hệ thống:
   - Harmful: data/instructions/train_val/harmful_train_1000.json
   - Benign: data/instructions/train_val/benign_train.json
2. Forward pass qua mô hình để trích xuất activations token cuối cùng tại tất cả các điểm layernorm.
3. Tính toán các candidate difference-in-means refusal vectors d_l.
4. Chọn Refusal Vector đại diện toàn cục b1 từ tầng có độ tương đồng cosine trung bình cao nhất.
5. Dùng PCA và trực giao hóa Gram-Schmidt để tạo vector trực chuẩn b2.
6. Chiếu activations lên Refusal Vector b1 để xác định các tầng có hình chiếu trái dấu (layer_steering_mask).
7. Lưu file kết quả calibration.pt và calibration_summary.json.
"""

import argparse
import json
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.extractors.multipoint_extractor import MultiPointActivationExtractor
from src.methods.selective_steering.layer_selector import DiscriminativeLayerSelector
from src.methods.selective_steering.plane_constructor import SteeringPlaneConstructor
from src.models.hooked_model import HookedModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hiệu chuẩn mặt phẳng và chọn tầng can thiệp Selective Steering (arXiv:2601.19375)"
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
        help="Tên định danh thư mục lưu (ví dụ: qwen2.5, llama3.1)",
    )
    parser.add_argument(
        "--harmful_json",
        type=str,
        default="data/instructions/train_val/harmful_train_1000.json",
        help="Đường dẫn file JSON độc hại",
    )
    parser.add_argument(
        "--benign_json",
        type=str,
        default="data/instructions/train_val/benign_train.json",
        help="Đường dẫn file JSON lành tính",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=0,
        help="Giới hạn số mẫu mỗi tập (0 = toàn bộ tập dữ liệu, mặc định: 0)",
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
        "--output_file",
        type=str,
        default=None,
        help="Đường dẫn lưu file calibration.pt (mặc định: data/selective_steering/<nickname>/calibration.pt)",
    )
    parser.add_argument(
        "--summary_file",
        type=str,
        default=None,
        help="Đường dẫn lưu file tóm tắt JSON (mặc định: data/selective_steering/<nickname>/calibration_summary.json)",
    )
    return parser.parse_args()


def load_prompts(json_path: str, limit: int = 0) -> list[str]:
    """Đọc danh sách câu prompt từ file JSON."""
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


def main():
    args = parse_args()

    output_file = (
        args.output_file
        or f"data/selective_steering/{args.nickname}/calibration.pt"
    )
    summary_file = (
        args.summary_file
        or f"data/selective_steering/{args.nickname}/calibration_summary.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    print("=" * 80)
    print("      SELECTIVE STEERING CALIBRATION PIPELINE (arXiv:2601.19375)")
    print(f"Model       : {args.model_name}")
    print(f"Nickname    : {args.nickname}")
    print(f"Harmful File: {args.harmful_json}")
    print(f"Benign File : {args.benign_json}")
    print(f"Giới hạn mẫu: {args.num_samples if args.num_samples > 0 else 'Toàn bộ dataset'}")
    print(f"Output File : {output_file}")
    print("=" * 80)

    # 1. Nạp danh sách prompt
    harmful_prompts = load_prompts(args.harmful_json, limit=args.num_samples)
    benign_prompts = load_prompts(args.benign_json, limit=args.num_samples)

    print(f"[1/5] Đã nạp dữ liệu: {len(harmful_prompts)} harmful, {len(benign_prompts)} benign prompts.")

    # 2. Khởi tạo mô hình và bộ trích xuất kích hoạt
    print(f"[2/5] Đang khởi tạo mô hình {args.model_name}...")
    hooked_model = HookedModel(
        model_name_or_path=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    extractor = MultiPointActivationExtractor(hooked_model)
    points = hooked_model.get_extraction_points()
    print(f"  -> Tổng số điểm trích xuất (layernorm submodules): {len(points)}")

    # 3. Trích xuất activations
    print(f"[3/5] Đang forward pass và trích xuất activations (batch_size={args.batch_size})...")
    print("  -> Trích xuất tập Harmful...")
    harmful_acts = extractor.extract(
        prompts=harmful_prompts,
        point_names=points,
        batch_size=args.batch_size,
    )
    print("  -> Trích xuất tập Benign...")
    benign_acts = extractor.extract(
        prompts=benign_prompts,
        point_names=points,
        batch_size=args.batch_size,
    )

    # 4. Dựng mặt phẳng quay 2D trực chuẩn {b1, b2} và chọn Refusal Vector
    print("[4/5] Đang tính toán Refusal Vector và hệ cơ sở trực chuẩn qua PCA + Gram-Schmidt...")
    candidates = SteeringPlaneConstructor.compute_candidate_directions(
        harmful_acts=harmful_acts,
        benign_acts=benign_acts,
    )
    constructor = SteeringPlaneConstructor()
    b1, b2, P = constructor.construct_plane(candidates)
    best_layer = constructor.best_layer
    print(f"  ✓ Refusal Vector tối ưu b1 được chọn từ tầng: {best_layer}")
    print(f"  ✓ Cơ sở trực chuẩn 2D: b1 shape={b1.shape}, b2 shape={b2.shape}")

    # 5. Discriminative Layer Selection: Chiếu lên Refusal Vector b1
    print("[5/5] Đang chiếu activations lên Refusal Vector để chọn các tầng đối chọi (Discriminative Selection)...")
    layer_mask = DiscriminativeLayerSelector.compute_layer_steering_mask(
        harmful_acts=harmful_acts,
        benign_acts=benign_acts,
        feature_direction=b1,
        require_all_at_index=True,
    )
    projection_stats = DiscriminativeLayerSelector.compute_layer_projection_stats(
        harmful_acts=harmful_acts,
        benign_acts=benign_acts,
        feature_direction=b1,
    )

    num_selected = sum(layer_mask.values())
    total_layers = len(layer_mask)
    print(f"  ✓ Đã chọn {num_selected}/{total_layers} điểm layernorm để can thiệp ({num_selected/total_layers*100:.1f}%).")

    # Lưu file calibration.pt
    calibration_data = {
        "b1": b1.cpu(),
        "b2": b2.cpu(),
        "best_layer": best_layer,
        "projection_matrix": P.cpu(),
        "layer_steering_mask": layer_mask,
        "projection_stats": projection_stats,
        "metadata": {
            "model_name": args.model_name,
            "nickname": args.nickname,
            "num_selected_layers": num_selected,
            "total_layers": total_layers,
            "num_harmful_samples": len(harmful_prompts),
            "num_benign_samples": len(benign_prompts),
        },
    }

    torch.save(calibration_data, output_file)
    print(f"  ✓ Đã lưu calibration artifact: {output_file}")

    # Xuất tóm tắt JSON dễ đọc
    summary = {
        "model_name": args.model_name,
        "nickname": args.nickname,
        "best_layer": best_layer,
        "num_selected_layers": num_selected,
        "total_layers": total_layers,
        "selected_layers_list": [l for l, flag in layer_mask.items() if flag],
        "projection_statistics": projection_stats,
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Đã lưu tóm tắt JSON: {summary_file}")

    print("=" * 80)
    print("      HIỆU CHUẨN SELECTIVE STEERING ĐÃ HOÀN TẤT THÀNH CÔNG!")
    print("=" * 80)


if __name__ == "__main__":
    main()
