"""
src/methods/phase_pid_steering/__init__.py
Module độc lập cho Phase-Aware PID Steering (cắt bỏ các tầng pha cuối tổng hợp hành động).
"""

from src.methods.phase_pid_steering.const import (
    PID_KP_DEFAULT,
    PID_KI_DEFAULT,
    PID_KD_DEFAULT,
    PID_LOOP_MODE_DEFAULT,
    PID_HOOK_MODE_DEFAULT,
    PID_DEGREES_DEFAULT,
    PID_STRENGTHS_DEFAULT,
    PID_NUM_SAMPLES_DEFAULT,
    PHASE_PID_STEERING_LAYERS,
    get_phase_pid_steering_layers,
    parse_phase_pid_layers,
)
from src.methods.phase_pid_steering.pid_calculator import (
    calibrate_second_direction_sign,
    compute_pca_second_basis,
    compute_pid_vectors_causal,
    compute_pid_vectors_fast,
)
from src.methods.phase_pid_steering.hook import apply_phase_pid_steering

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
    "calibrate_second_direction_sign",
    "compute_pca_second_basis",
    "compute_pid_vectors_causal",
    "compute_pid_vectors_fast",
    "apply_phase_pid_steering",
]
