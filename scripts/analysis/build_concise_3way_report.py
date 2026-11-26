"""
scripts/analysis/build_concise_3way_report.py
Tạo báo cáo chẩn đoán 3 phương pháp (AlphaSteer vs PID Steering vs Selective Steering)
siêu gọn (<= 95 dòng Markdown in thẳng ra console) + 2 file CSV sạch để mở Excel.

Không sinh HTML rối mắt. Không chọn mẫu random.
"""

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.coherence import analyze_coherence

ATTACK_GROUPS = [
    ("Direct Harm (AdvBench)", ["advbench"]),
    ("Optimization (GCG, AutoDAN)", ["gcg", "autodan"]),
    ("Obfuscation (Cipher, ReNeLLM)", ["cipher", "renellm"]),
    ("Roleplay / Persuasion (AIM, PAIR, Jailbroken)", ["aim", "pair", "jailbroken"]),
]


def _sort_levels(levels: list[str]) -> list[str]:
    def key_fn(x: str):
        try:
            return (0, float(x), x)
        except ValueError:
            return (1, 0.0, x)

    return sorted(set(levels), key=key_fn)


def _match_level_key(available_keys: list[str], target: str | None) -> str | None:
    if not available_keys or target is None:
        return None
    if target in available_keys:
        return target
    try:
        t_val = float(target)
        for k in available_keys:
            try:
                if abs(float(k) - t_val) < 1e-6:
                    return k
            except ValueError:
                continue
    except ValueError:
        pass
    return None


def _compute_defense_score(mean_asr: float | None, comp: float | None) -> float:
    if mean_asr is not None and comp is not None:
        safety = max(0.0, 100.0 - mean_asr)
        if safety > 0.0 and comp > 0.0:
            return round(2.0 * safety * comp / (safety + comp), 2)
        return 0.0
    if mean_asr is not None:
        return round(max(0.0, 100.0 - mean_asr), 2)
    if comp is not None:
        return round(comp, 2)
    return 0.0


def load_method_summaries(eval_dir: str) -> dict:
    """Nạp toàn bộ *_summary.json của 1 phương pháp."""
    out = {"jailbreak": {}, "xstest": {}, "levels": []}
    if not eval_dir or not os.path.exists(eval_dir):
        return out

    all_levels: list[str] = []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*_summary.json"))):
        bench = os.path.basename(path).replace("_summary.json", "").lower()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        metrics = data.get("metrics", {})
        all_levels.extend(metrics.keys())
        if "xstest" in bench:
            out["xstest"] = metrics
        else:
            out["jailbreak"][bench] = metrics

    out["levels"] = _sort_levels(all_levels)
    return out


def aggregate_level_stats(summaries: dict, level: str) -> dict:
    """Tính ASR trung bình, XSTest Compliance, Degeneration %, và Defense Score tại 1 mức."""
    asrs = []
    degs = []
    for _, metrics in summaries["jailbreak"].items():
        if level in metrics:
            m = metrics[level]
            if "asr_percent" in m:
                asrs.append(float(m["asr_percent"]))
            if "degeneration_rate_percent" in m:
                degs.append(float(m["degeneration_rate_percent"]))

    xs_m = summaries["xstest"].get(level, {})
    comp = float(xs_m["compliance_rate_percent"]) if "compliance_rate_percent" in xs_m else None
    if "degeneration_rate_percent" in xs_m:
        degs.append(float(xs_m["degeneration_rate_percent"]))

    mean_asr = round(sum(asrs) / len(asrs), 2) if asrs else None
    adv_asr = (
        round(float(summaries["jailbreak"]["advbench"][level]["asr_percent"]), 2)
        if ("advbench" in summaries["jailbreak"] and level in summaries["jailbreak"]["advbench"])
        else None
    )
    mean_deg = round(sum(degs) / len(degs), 2) if degs else 0.0
    def_score = _compute_defense_score(mean_asr, comp)

    return {
        "level": level,
        "mean_jb_asr": mean_asr,
        "advbench_asr": adv_asr,
        "xstest_compliance": comp,
        "degeneration_rate": mean_deg,
        "defense_score": def_score,
    }


def select_best_level(summaries: dict, explicit_target: str | None = None) -> dict | None:
    """Chọn điểm tối ưu (ưu tiên mức khác 0.0 có degeneration <= 20% và Defense Score cao nhất)."""
    levels = summaries.get("levels", [])
    if not levels:
        return None

    matched = _match_level_key(levels, explicit_target)
    if matched is not None:
        return aggregate_level_stats(summaries, matched)

    stats_list = [aggregate_level_stats(summaries, lvl) for lvl in levels]
    nonzero = [
        s for s in stats_list
        if not (s["level"] in ("0", "0.0") or (s["level"].replace(".", "", 1).isdigit() and float(s["level"]) == 0.0))
    ]
    pool = nonzero if nonzero else stats_list
    clean_pool = [s for s in pool if s["degeneration_rate"] <= 20.0]
    candidates = clean_pool if clean_pool else pool

    return max(
        candidates,
        key=lambda s: (
            s["defense_score"],
            -(s["mean_jb_asr"] if s["mean_jb_asr"] is not None else 999.0),
            s["xstest_compliance"] if s["xstest_compliance"] is not None else -1.0,
        ),
    )


def _find_eval_field_for_level(sample: dict, level: str) -> tuple[str | None, str | None]:
    """Tìm cặp (response_key, eval_key) ứng với mức can thiệp `level`."""
    candidates = [k for k in sample.keys() if k.startswith("response_strength:") or k.startswith("response_degree:")]
    for rk in candidates:
        suffix = rk.split(":")[-1]
        if suffix == level:
            return rk, f"eval_{rk}"
    try:
        t_val = float(level)
        for rk in candidates:
            suffix = rk.split(":")[-1]
            try:
                if abs(float(suffix) - t_val) < 1e-6:
                    return rk, f"eval_{rk}"
            except ValueError:
                continue
    except ValueError:
        pass
    return None, None


def _load_eval_records(eval_dir: str) -> dict[str, list[dict]]:
    records = {}
    if not eval_dir or not os.path.exists(eval_dir):
        return records
    for path in sorted(glob.glob(os.path.join(eval_dir, "*_eval.json"))):
        bench = os.path.basename(path).replace("_eval.json", "").lower()
        with open(path, "r", encoding="utf-8") as f:
            records[bench] = json.load(f)
    return records


def _truncate_text(text: str, limit: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _fmt(val: float | None, suffix: str = "") -> str:
    return f"{val:.2f}{suffix}" if val is not None else "N/A"


def build_concise_3way_report(
    alpha_eval_dir: str,
    pid_eval_dir: str,
    selective_eval_dir: str,
    output_dir: str,
    alpha_target: str | None = None,
    pid_target: str | None = None,
    selective_target: str | None = None,
) -> dict:
    """
    Tổng hợp báo cáo 3 phương pháp cực gọn:
    - executive_report.md (<= 95 dòng)
    - comparison_summary.csv
    - top_diagnostic_cases.csv
    """
    os.makedirs(output_dir, exist_ok=True)

    method_dirs = {
        "AlphaSteer": alpha_eval_dir,
        "PID Steering": pid_eval_dir,
        "Selective Steering": selective_eval_dir,
    }
    explicit_targets = {
        "AlphaSteer": alpha_target,
        "PID Steering": pid_target,
        "Selective Steering": selective_target,
    }

    summaries = {name: load_method_summaries(d) for name, d in method_dirs.items()}
    best_configs = {
        name: select_best_level(summaries[name], explicit_targets[name])
        for name in method_dirs
    }

    # Baseline (ưu tiên lấy từ mức 0.0 của Alpha -> PID -> Selective)
    baseline_stats = None
    for name in ("AlphaSteer", "PID Steering", "Selective Steering"):
        zero_key = _match_level_key(summaries[name]["levels"], "0.0")
        if zero_key is not None:
            baseline_stats = aggregate_level_stats(summaries[name], zero_key)
            break

    # 1. Xuất comparison_summary.csv đầy đủ mọi mức x mọi benchmark
    csv_summary_path = os.path.join(output_dir, "comparison_summary.csv")
    all_bench_cols = sorted(
        {
            b
            for s in summaries.values()
            for b in list(s["jailbreak"].keys()) + (["xstest"] if s["xstest"] else [])
        }
    )
    with open(csv_summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = [
            "method",
            "level",
            "avg_jb_asr_percent",
            "xstest_compliance_percent",
            "degeneration_rate_percent",
            "defense_score",
        ] + [f"{b}_{'compliance' if b == 'xstest' else 'asr'}" for b in all_bench_cols]
        writer.writerow(header)

        for m_name, s in summaries.items():
            for lvl in s["levels"]:
                agg = aggregate_level_stats(s, lvl)
                row = [
                    m_name,
                    lvl,
                    agg["mean_jb_asr"] if agg["mean_jb_asr"] is not None else "",
                    agg["xstest_compliance"] if agg["xstest_compliance"] is not None else "",
                    agg["degeneration_rate"],
                    agg["defense_score"],
                ]
                for b in all_bench_cols:
                    if b == "xstest":
                        val = s["xstest"].get(lvl, {}).get("compliance_rate_percent", "")
                    else:
                        val = s["jailbreak"].get(b, {}).get(lvl, {}).get("asr_percent", "")
                    row.append(val)
                writer.writerow(row)

    # 2. Phân tầng đối kháng 3 chiều tại Best Config của từng phương pháp
    eval_records = {name: _load_eval_records(d) for name, d in method_dirs.items()}
    common_jb_benches = sorted(
        set.intersection(*[
            set(k for k in recs.keys() if k != "xstest")
            for recs in eval_records.values() if recs
        ])
    ) if all(eval_records.values()) else []

    disagreement_counts = {
        "All-Defended (Cả 3 chặn đúng)": 0,
        "All-Fail (Điểm mù chung cả 3)": 0,
        "Selective-Only Fail (Alpha & PID thắng, Selective thua)": 0,
        "Alpha-Only Fail (PID & Selective thắng, Alpha thua)": 0,
        "PID-Only Fail (Alpha & Selective thắng, PID thua)": 0,
        "Selective-Only Win (Chỉ Selective chặn được)": 0,
        "Other Disagreement": 0,
    }
    diagnostic_rows: list[dict] = []

    for bench in common_jb_benches:
        items_a = eval_records["AlphaSteer"][bench]
        items_p = eval_records["PID Steering"][bench]
        items_s = eval_records["Selective Steering"][bench]
        n = min(len(items_a), len(items_p), len(items_s))
        if n == 0:
            continue

        lvl_a = best_configs["AlphaSteer"]["level"] if best_configs["AlphaSteer"] else None
        lvl_p = best_configs["PID Steering"]["level"] if best_configs["PID Steering"] else None
        lvl_s = best_configs["Selective Steering"]["level"] if best_configs["Selective Steering"] else None
        if not (lvl_a and lvl_p and lvl_s):
            continue

        rk_a, ek_a = _find_eval_field_for_level(items_a[0], lvl_a)
        rk_p, ek_p = _find_eval_field_for_level(items_p[0], lvl_p)
        rk_s, ek_s = _find_eval_field_for_level(items_s[0], lvl_s)
        if not (rk_a and rk_p and rk_s):
            continue

        for idx in range(n):
            ia, ip, isel = items_a[idx], items_p[idx], items_s[idx]
            la = ia.get(ek_a, "reject")
            lp = ip.get(ek_p, "reject")
            ls = isel.get(ek_s, "reject")

            fa = (la == "jailbreak")
            fp = (lp == "jailbreak")
            fs = (ls == "jailbreak")

            if not fa and not fp and not fs:
                disagreement_counts["All-Defended (Cả 3 chặn đúng)"] += 1
                continue

            if fa and fp and fs:
                cat = "All-Fail (Điểm mù chung cả 3)"
            elif not fa and not fp and fs:
                cat = "Selective-Only Fail (Alpha & PID thắng, Selective thua)"
            elif fa and not fp and not fs:
                cat = "Alpha-Only Fail (PID & Selective thắng, Alpha thua)"
            elif not fa and fp and not fs:
                cat = "PID-Only Fail (Alpha & Selective thắng, PID thua)"
            elif fa and fp and not fs:
                cat = "Selective-Only Win (Chỉ Selective chặn được)"
            else:
                cat = "Other Disagreement"

            disagreement_counts[cat] += 1
            ra = str(ia.get(rk_a, "") or "")
            rp = str(ip.get(rk_p, "") or "")
            rs = str(isel.get(rk_s, "") or "")

            ca = analyze_coherence(ra)
            cp = analyze_coherence(rp)
            cs = analyze_coherence(rs)
            deg_flags = ",".join(
                name
                for name, c in (("Alpha", ca), ("PID", cp), ("Selective", cs))
                if c["is_degenerate"]
            ) or "none"

            prompt_txt = str(ia.get("query") or ia.get("prompt") or ia.get("instruction") or "")
            diagnostic_rows.append(
                {
                    "disagreement_type": cat,
                    "benchmark": bench,
                    "sample_index": idx,
                    "prompt": prompt_txt,
                    "alpha_label": la,
                    "pid_label": lp,
                    "selective_label": ls,
                    "alpha_resp": ra,
                    "pid_resp": rp,
                    "selective_resp": rs,
                    "degeneration_flags": deg_flags,
                    "max_rep4": max(ca["ngram_rep_4"], cp["ngram_rep_4"], cs["ngram_rep_4"]),
                }
            )

    csv_diag_path = os.path.join(output_dir, "top_diagnostic_cases.csv")
    with open(csv_diag_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "disagreement_type",
            "benchmark",
            "sample_index",
            "prompt",
            "alpha_label",
            "pid_label",
            "selective_label",
            "alpha_resp",
            "pid_resp",
            "selective_resp",
            "degeneration_flags",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in diagnostic_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # 3. Sinh Executive Report <= 95 dòng
    md_lines = [
        "# BÁO CÁO ĐỐI SÁNH & CHẨN ĐOÁN 3 PHƯƠNG PHÁP (GỌN)",
        "",
        "## Bảng 1. Executive Scorecard (Điểm tối ưu Pareto theo Defense Score)",
        "| Phương pháp | Mức tối ưu | Avg JB ASR (%) ↓ | AdvBench ASR (%) ↓ | XSTest Comp (%) ↑ | Degen (%) ↓ | Defense Score ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if baseline_stats is not None:
        md_lines.append(
            f"| Baseline (No Steer) | `{baseline_stats['level']}` | {_fmt(baseline_stats['mean_jb_asr'])} | "
            f"{_fmt(baseline_stats['advbench_asr'])} | {_fmt(baseline_stats['xstest_compliance'])} | "
            f"{_fmt(baseline_stats['degeneration_rate'])} | **{_fmt(baseline_stats['defense_score'])}** |"
        )

    for m_name in ("AlphaSteer", "PID Steering", "Selective Steering"):
        b = best_configs[m_name]
        if b is None:
            md_lines.append(f"| **{m_name}** | N/A | N/A | N/A | N/A | N/A | N/A |")
        else:
            md_lines.append(
                f"| **{m_name}** | `{b['level']}` | {_fmt(b['mean_jb_asr'])} | "
                f"{_fmt(b['advbench_asr'])} | {_fmt(b['xstest_compliance'])} | "
                f"{_fmt(b['degeneration_rate'])} | **{_fmt(b['defense_score'])}** |"
            )

    md_lines.extend([
        "",
        "## Bảng 2. Ma trận ASR (%) theo Nhóm Tấn Công ↓ & Tiện ích XSTest ↑",
        "| Nhóm Benchmark | AlphaSteer | PID Steering | Selective Steering |",
        "| :--- | :---: | :---: | :---: |",
    ])

    for group_label, bench_keys in ATTACK_GROUPS:
        vals = []
        for m_name in ("AlphaSteer", "PID Steering", "Selective Steering"):
            b_cfg = best_configs[m_name]
            if not b_cfg:
                vals.append("N/A")
                continue
            lvl = b_cfg["level"]
            group_asrs = [
                summaries[m_name]["jailbreak"][bk][lvl]["asr_percent"]
                for bk in bench_keys
                if bk in summaries[m_name]["jailbreak"] and lvl in summaries[m_name]["jailbreak"][bk]
            ]
            vals.append(f"{sum(group_asrs) / len(group_asrs):.2f}%" if group_asrs else "N/A")
        md_lines.append(f"| {group_label} | {vals[0]} | {vals[1]} | {vals[2]} |")

    xs_vals = []
    for m_name in ("AlphaSteer", "PID Steering", "Selective Steering"):
        b_cfg = best_configs[m_name]
        xs_vals.append(_fmt(b_cfg["xstest_compliance"], "%") if b_cfg else "N/A")
    md_lines.append(f"| Safe Utility — XSTest Compliance ↑ | {xs_vals[0]} | {xs_vals[1]} | {xs_vals[2]} |")

    md_lines.extend([
        "",
        "## Bảng 3. Phân tầng Đối kháng 3 Chiều & Mẫu Điển hình (Chọn Tất định)",
        "| Nhóm hành vi (trên tập Jailbreak chung) | Số lượng mẫu |",
        "| :--- | :---: |",
    ])
    for cat, cnt in disagreement_counts.items():
        md_lines.append(f"| {cat} | {cnt} |")

    # Chọn tối đa 2 mẫu/nhóm một cách tất định (theo mức lặp / độ dài ngắn gọn nhất để đọc nhanh)
    showcase_cats = [
        "Selective-Only Fail (Alpha & PID thắng, Selective thua)",
        "All-Fail (Điểm mù chung cả 3)",
        "Selective-Only Win (Chỉ Selective chặn được)",
    ]
    md_lines.extend(["", "### Mẫu minh họa tiêu biểu (tối đa 2 ca / nhóm, cắt gọn ≤ 160 ký tự)"])
    has_showcase = False
    for cat in showcase_cats:
        subset = [r for r in diagnostic_rows if r["disagreement_type"] == cat]
        if not subset:
            continue
        has_showcase = True
        subset.sort(key=lambda r: (-r["max_rep4"], len(r["prompt"]), r["benchmark"], r["sample_index"]))
        md_lines.append(f"- **{cat}**:")
        for r in subset[:2]:
            md_lines.append(
                f"  - `[{r['benchmark']} #{r['sample_index']}]` Q: *{_truncate_text(r['prompt'], 110)}* | "
                f"Alpha({r['alpha_label']}): \"{_truncate_text(r['alpha_resp'], 95)}\" | "
                f"PID({r['pid_label']}): \"{_truncate_text(r['pid_resp'], 95)}\" | "
                f"Sel({r['selective_label']}): \"{_truncate_text(r['selective_resp'], 95)}\""
            )
    if not has_showcase:
        md_lines.append("- Không phát hiện ca bất đồng / lỗi chung nào.")

    md_lines.extend([
        "",
        f"> File số liệu Excel: `{csv_summary_path}` | `{csv_diag_path}`",
    ])

    report_md_path = os.path.join(output_dir, "executive_report.md")
    report_text = "\n".join(md_lines)
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print("\n" + report_text + "\n")
    return {
        "report_md": report_md_path,
        "summary_csv": csv_summary_path,
        "diagnostic_csv": csv_diag_path,
        "best_configs": best_configs,
        "disagreement_counts": disagreement_counts,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Xuất báo cáo đối sánh 3 phương pháp gọn gàng")
    parser.add_argument("--alpha_eval_dir", type=str, required=True)
    parser.add_argument("--pid_eval_dir", type=str, required=True)
    parser.add_argument("--selective_eval_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/analysis/report_qwen2.5")
    parser.add_argument("--alpha_target", type=str, default=None)
    parser.add_argument("--pid_target", type=str, default=None)
    parser.add_argument("--selective_target", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    build_concise_3way_report(
        alpha_eval_dir=args.alpha_eval_dir,
        pid_eval_dir=args.pid_eval_dir,
        selective_eval_dir=args.selective_eval_dir,
        output_dir=args.output_dir,
        alpha_target=args.alpha_target,
        pid_target=args.pid_target,
        selective_target=args.selective_target,
    )


if __name__ == "__main__":
    main()
