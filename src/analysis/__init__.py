"""
src/analysis package
Công cụ phân tích, chẩn đoán triệu chứng lỗi (Failure Diagnosis & Error Analysis)
cho các phương pháp Activation Steering (AlphaSteer & PID Steering).
"""

from src.analysis.failure_detector import diagnose_failure_case, FailureDiagnosis
from src.analysis.cross_comparator import cross_compare_evaluations
from src.analysis.html_builder import build_interactive_dashboard

__all__ = [
    "diagnose_failure_case",
    "FailureDiagnosis",
    "cross_compare_evaluations",
    "build_interactive_dashboard",
]

