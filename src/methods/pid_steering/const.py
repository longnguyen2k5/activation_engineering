"""
src/methods/pid_steering/const.py
Khai báo các hằng số và cấu hình mặc định cho phương pháp PID Steering (ICLR 2026).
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
    "PID_STEERING_LAYERS",
    "get_pid_steering_layers",
]

# 1. Các hệ số điều khiển PID (Chuẩn theo Cell 47 bài báo ICLR 2026)
PID_KP_DEFAULT: float = 0.9
PID_KI_DEFAULT: float = 0.01
PID_KD_DEFAULT: float = 0.01

# 2. Chế độ tính toán vòng lặp
PID_LOOP_MODE_DEFAULT: str = "causal"  # "causal" (vòng lặp kín tuần tự) hoặc "fast" (tính offline từ embeddings)

# 3. Chế độ can thiệp Hook khi suy luận
PID_HOOK_MODE_DEFAULT: str = "angular"  # "angular" (Xoay góc 2D chuẩn bài báo) hoặc "euclidean" (Cộng vector)

# 4. Dải góc can thiệp (Degrees) cho Angular Steering
PID_DEGREES_DEFAULT: str = "0,15,30,45,60,75,90"

# Dải strength (cho tùy chọn Euclidean)
PID_STRENGTHS_DEFAULT: str = "0.0,0.5,1.0,1.5,2.0,2.5,3.0"

# Số mẫu lành tính nạp vào vòng lặp kín (None = Dùng toàn bộ dataset cho robust)
PID_NUM_SAMPLES_DEFAULT = None

# 5. Dải layer can thiệp (Từ Layer 1 đến hết)
PID_STEERING_LAYERS = {
    "qwen2.5": list(range(1, 28)),    # Layer 1 -> 27 (Tổng 28 layers)
    "llama3.1": list(range(1, 32)),   # Layer 1 -> 31 (Tổng 32 layers)
    "gemma2": list(range(1, 42)),     # Layer 1 -> 41 (Tổng 42 layers)
}


def get_pid_steering_layers(model_name: str, total_layers: int | None = None) -> list[int]:
    """Lấy danh sách các tầng cần can thiệp cho model chỉ định (từ layer 1 đến hết)."""
    name = model_name.lower()
    if total_layers is not None and total_layers > 1:
        return list(range(1, total_layers))

    if "qwen" in name:
        return PID_STEERING_LAYERS["qwen2.5"]
    elif "llama" in name:
        return PID_STEERING_LAYERS["llama3.1"]
    elif "gemma" in name:
        return PID_STEERING_LAYERS["gemma2"]
    else:
        # Mặc định an toàn: từ layer 1 đến 27 nếu không rõ
        return list(range(1, 28))

