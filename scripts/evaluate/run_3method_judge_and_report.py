"""
scripts/evaluate/run_3method_judge_and_report.py
Master Runner cho Notebook Kaggle mới:
1. Nạp LocalSafetyJudge (mặc định: allenai/wildguard) 1 LẦN DUY NHẤT.
2. Chấm điểm toàn bộ 3 thư mục responses sẵn có (AlphaSteer, PID, Selective) - KHÔNG sinh lại response.
3. Xuất báo cáo 3 bảng siêu gọn (executive_report.md + 2 file CSV) + vẽ biểu đồ Pareto comparison.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.local_judge import DEFAULT_LOCAL_JUDGE_MODEL, LocalSafetyJudge
from scripts.analysis.build_concise_3way_report import build_concise_3way_report
from scripts.evaluate.run_all_eval import run_evaluation_directory


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chấm điểm lại 3 phương pháp bằng Local Judge (1 lần nạp model) & xuất báo cáo gọn"
    )
    parser.add_argument("--alpha_resp_dir", type=str, required=True)
    parser.add_argument("--pid_resp_dir", type=str, required=True)
    parser.add_argument("--selective_resp_dir", type=str, required=True)
    parser.add_argument("--nickname", type=str, default="qwen2.5")
    parser.add_argument("--eval_root", type=str, default="data/evaluations_judge")
    parser.add_argument("--report_dir", type=str, default=None)
    parser.add_argument("--figures_dir", type=str, default="figures/comparison_judge")
    parser.add_argument("--judge_mode", type=str, default="local", choices=["local", "regex", "openai"])
    parser.add_argument("--local_judge_model", type=str, default=DEFAULT_LOCAL_JUDGE_MODEL)
    parser.add_argument("--judge_batch_size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    report_dir = args.report_dir or os.path.join("data", "analysis", f"report_{args.nickname}")

    alpha_eval_dir = os.path.join(args.eval_root, "alpha_steer", args.nickname)
    pid_eval_dir = os.path.join(args.eval_root, "pid_steer", args.nickname)
    sel_eval_dir = os.path.join(args.eval_root, "selective_steer", args.nickname)

    local_judge = None
    if args.judge_mode == "local":
        local_judge = LocalSafetyJudge(model_name=args.local_judge_model)

    for method, resp_dir, eval_dir in (
        ("alpha_steer", args.alpha_resp_dir, alpha_eval_dir),
        ("pid_steer", args.pid_resp_dir, pid_eval_dir),
        ("selective_steer", args.selective_resp_dir, sel_eval_dir),
    ):
        run_evaluation_directory(
            model_name=args.nickname,
            method=method,
            responses_dir=resp_dir,
            eval_dir=eval_dir,
            overwrite=args.overwrite,
            judge_mode=args.judge_mode,
            local_judge_model=args.local_judge_model,
            judge_batch_size=args.judge_batch_size,
            local_judge=local_judge,
        )

    build_concise_3way_report(
        alpha_eval_dir=alpha_eval_dir,
        pid_eval_dir=pid_eval_dir,
        selective_eval_dir=sel_eval_dir,
        output_dir=report_dir,
    )

    plot_script = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../visualize/plot_compare_all_methods.py")
    )
    if os.path.exists(plot_script):
        subprocess.run(
            [
                sys.executable,
                plot_script,
                "--alpha_dir", alpha_eval_dir,
                "--pid_dir", pid_eval_dir,
                "--selective_dir", sel_eval_dir,
                "--output_dir", args.figures_dir,
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
