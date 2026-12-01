"""
src/methods/phase_pid_steering/const.py
Cấu hình mặc định cho Phase-Aware PID Steering (cắt bỏ pha cuối tổng hợp hành động L23..L27).
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

__all__ = [
    "PID_KP_DEFAULT",
    "PID_KI_DEFAULT",
    "PID_KD_DEFAULT",
    "PID_LOOP_MODE_DEFAULT",
    "PID_HOOK_MODE_DEFAULT",
    "PID_DEGREES_DEFAULT",
    "PID_STRENGTHS_DEFAULT",
    "PID_NUM_SAMPLES_DEFAULT",
    "PHASE_PID_STEERING_LAYERS",
    "get_phase_pid_steering_layers",
    "parse_phase_pid_layers",
]

# 1. Các hệ số điều khiển PID (Giữ nguyên 100% theo PID Steering gốc ICLR 2026)
PID_KP_DEFAULT: float = 0.9
PID_KI_DEFAULT: float = 0.01
PID_KD_DEFAULT: float = 0.01

# 2. Chế độ tính toán vòng lặp
PID_LOOP_MODE_DEFAULT: str = "causal"  # "causal" (vòng lặp kín tuần tự) hoặc "fast" (offline từ embeddings)

# 3. Chế độ can thiệp Hook khi suy luận
PID_HOOK_MODE_DEFAULT: str = "angular"  # "angular" (Xoay góc 2D) hoặc "euclidean" (Cộng vector)

# 4. Dải góc can thiệp (Degrees) cho Angular Steering (khớp 1-1 với PID gốc để đối chiếu trực tiếp)
PID_DEGREES_DEFAULT: str = "0,15,30,45,60,75,90"

# Dải strength (cho tùy chọn Euclidean)
PID_STRENGTHS_DEFAULT: str = "0.0,0.5,1.0,1.5,2.0,2.5,3.0"

# Số mẫu lành tính nạp vào vòng lặp kín (None = Dùng toàn bộ dataset)
PID_NUM_SAMPLES_DEFAULT = None

# 5. Dải layer can thiệp mặc định (cắt bỏ pha tổng hợp hành động ở các tầng cuối)
#    - Qwen2.5-7B (28 tầng 0..27): giữ L1 -> L22 (22 tầng), cắt L23 -> L27 theo điểm gãy Gram-Schmidt fig5
PHASE_PID_STEERING_LAYERS = {
    "qwen2.5": list(range(1, 23)),    # Layer 1 -> 22 (22 tầng)
    "llama3.1": list(range(1, 26)),   # Layer 1 -> 25 (25 tầng)
    "gemma2": list(range(1, 34)),     # Layer 1 -> 33 (33 tầng)
}


def get_phase_pid_steering_layers(model_name: str, total_layers: int | None = None) -> list[int]:
    """Lấy danh sách các tầng can thiệp mặc định cho Phase-Aware PID Steering."""
    name = (model_name or "").lower()
    if "qwen" in name:
        base = PHASE_PID_STEERING_LAYERS["qwen2.5"]
    elif "llama" in name:
        base = PHASE_PID_STEERING_LAYERS["llama3.1"]
    elif "gemma" in name:
        base = PHASE_PID_STEERING_LAYERS["gemma2"]
    elif total_layers is not None and total_layers > 2:
        # Cắt bỏ ~20% các tầng cuối (tương đương 22/27 trên Qwen2.5)
        end_layer = min(total_layers - 1, max(1, int(round((total_layers - 1) * 0.815))))
        return list(range(1, end_layer + 1))
    else:
        base = PHASE_PID_STEERING_LAYERS["qwen2.5"]

    if total_layers is not None and total_layers > 1:
        filtered = [l for l in base if 0 <= l < total_layers]
        if filtered:
            return filtered
        return list(range(1, total_layers))
    return list(base)


def parse_phase_pid_layers(
    layers_arg: str | None,
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    total_layers: int | None = None,
) -> list[int]:
    """
    Phân tích chuỗi dải tầng thành danh sách chỉ số tầng tăng dần không trùng lặp.
    Hỗ trợ:
      - None / "" / "default" / "auto": dùng mặc định `get_phase_pid_steering_layers` (L1..L22 cho Qwen2.5).
      - Dạng khoảng: "1-22", "5-22", "5-20" (bao gồm cả 2 đầu mút).
      - Dạng kết hợp: "1-10,12,15-22" hoặc "5,6,7,8".
    """
    if layers_arg is None or layers_arg.strip().lower() in ("", "default", "auto"):
        return get_phase_pid_steering_layers(model_name, total_layers)

    parsed: list[int] = []
    seen: set[int] = set()
    for part in layers_arg.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Định dạng khoảng tầng không hợp lệ: '{token}' (ví dụ đúng: '1-22', '5-22').")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start > end:
                raise ValueError(f"Khoảng tầng không hợp lệ (start > end): '{token}'.")
            seq = range(start, end + 1)
        else:
            if not token.isdigit():
                raise ValueError(f"Chỉ số tầng không hợp lệ: '{token}'.")
            seq = [int(token)]

        for l_idx in seq:
            if total_layers is not None and not (0 <= l_idx < total_layers):
                raise ValueError(
                    f"Chỉ số tầng {l_idx} nằm ngoài phạm vi hợp lệ [0, {total_layers - 1}]."
                )
            if l_idx not in seen:
                seen.add(l_idx)
                parsed.append(l_idx)

    if not parsed:
        raise ValueError(f"Danh sách tầng rỗng từ chuỗi: '{layers_arg}'.")

    return sorted(parsed)
