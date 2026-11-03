"""
src/methods/pid_steering
Gói mô-đun triển khai phương pháp PID Steering (ICLR 2026).
"""

from src.methods.pid_steering.const import (
    PID_DEGREES_DEFAULT,
    PID_HOOK_MODE_DEFAULT,
    PID_KD_DEFAULT,
    PID_KI_DEFAULT,
    PID_KP_DEFAULT,
    PID_LOOP_MODE_DEFAULT,
    PID_NUM_SAMPLES_DEFAULT,
    PID_STEERING_LAYERS,
    PID_STRENGTHS_DEFAULT,
    get_pid_steering_layers,
)
from src.methods.pid_steering.hook import apply_pid_steering
from src.methods.pid_steering.pid_calculator import (
    compute_pid_vectors_causal,
    compute_pid_vectors_fast,
)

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
    "compute_pid_vectors_causal",
    "compute_pid_vectors_fast",
    "apply_pid_steering",
]

