"""
tests/test_train_phase_selector.py
Unit tests cho train_phase_selector & run_train_phase_selection:
  1. Đồng nhất thức %h từng mẫu từ dot-product khớp tuyệt đối với Gram-Schmidt đầy đủ C = B̂ + ĥ.
  2. Công thức F_1D và F_iso khớp tuyệt đối với tính toán ma trận trực tiếp.
  3. Hồi quy 3 đoạn thẳng Huber + BIC bắt đúng (b1, b2) ngay cả khi có răng cưa và gai outlier tại L27.
  4. Streaming train-only + xuất 2 PNG + JSON + CSV hoạt động sạch sẽ trên mô hình giả lập.
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.analysis.run_train_phase_selection import (
    analyze_train_groups_from_stats,
    discover_train_datasets,
    plot_compare_h_vs_fisher,
    plot_train_per_sample_h,
    save_train_phase_csv,
    stream_group_stats,
)
from scripts.visualize.plot_embedding_clusters import compute_gram_schmidt_decomposition
from src.analysis.train_phase_selector import (
    compute_fisher_1d_and_iso,
    fit_three_phase_with_bic,
    per_sample_h_pct_from_unit_dot,
)
from tests.test_residual_norms import _DummyHookedModel


class TestTrainPhaseSelector(unittest.TestCase):
    def test_per_sample_h_identity_matches_explicit_gram_schmidt(self):
        rng = np.random.default_rng(123)
        b_raw = rng.normal(size=(40, 32)).astype(np.float32) + np.array([1.5] + [0.0] * 31, dtype=np.float32)
        h_raw = rng.normal(size=(30, 32)).astype(np.float32) + np.array([-0.5, 2.0] + [0.0] * 30, dtype=np.float32)

        gs_ref = compute_gram_schmidt_decomposition(
            {"benign_train": b_raw, "harmful_train": h_raw},
            benign_ref_key="benign_train",
        )
        expected_mean = float(gs_ref["stats"]["harmful_train"]["sample_mean_pct_contrastive_norm"])
        expected_std = float(gs_ref["stats"]["harmful_train"]["sample_std_pct_contrastive_norm"])

        b_units = b_raw / np.maximum(np.linalg.norm(b_raw, axis=1, keepdims=True), 1e-8)
        b_mean = b_units.mean(axis=0)
        b_hat = b_mean / max(float(np.linalg.norm(b_mean)), 1e-8)

        h_units = h_raw / np.maximum(np.linalg.norm(h_raw, axis=1, keepdims=True), 1e-8)
        dots = h_units @ b_hat
        pcts = per_sample_h_pct_from_unit_dot(dots)

        self.assertAlmostEqual(float(np.mean(pcts)), expected_mean, places=2)
        self.assertAlmostEqual(float(np.std(pcts)), expected_std, places=2)

    def test_fisher_1d_and_iso_match_manual_calculations(self):
        # Tạo 2 cụm vector đơn vị tách biệt rõ theo chiều thứ nhất
        sp = torch.tensor(
            [
                [0.9, 0.4358899, 0.0],
                [0.92, -0.3919184, 0.0],
                [0.91, 0.0, 0.4146082],
            ],
            dtype=torch.float32,
        )
        sp = sp / torch.norm(sp, dim=-1, keepdim=True)
        sn = torch.tensor(
            [
                [-0.8, 0.6, 0.0],
                [-0.85, -0.5267827, 0.0],
                [-0.82, 0.0, 0.5723635],
            ],
            dtype=torch.float32,
        )
        sn = sn / torch.norm(sn, dim=-1, keepdim=True)

        mp = sp.mean(dim=0)
        mn = sn.mean(dim=0)
        res = compute_fisher_1d_and_iso(mp, mn, sp, sn)

        diff = (mp - mn).numpy().astype(np.float64)
        w = diff / np.linalg.norm(diff)
        zp = sp.numpy().astype(np.float64) @ w
        zn = sn.numpy().astype(np.float64) @ w
        expected_1d = ((zp.mean() - zn.mean()) ** 2) / (zp.var(ddof=1) + zn.var(ddof=1))
        expected_iso = float(np.dot(diff, diff)) / ((1.0 - float(torch.dot(mp, mp))) + (1.0 - float(torch.dot(mn, mn))))

        self.assertAlmostEqual(res["fisher_1d"], float(expected_1d), places=4)
        self.assertAlmostEqual(res["fisher_iso"], float(expected_iso), places=4)
        self.assertGreater(res["fisher_1d"], 5.0)

    def test_three_phase_huber_and_bic_reject_l27_spike(self):
        # 3 pha rõ ràng: L0..6 tăng chậm (0.1/L), L6..21 tăng vọt (0.5/L), L21..26 giảm (-0.35/L) + gai cực lớn ở L27!
        xs = np.arange(28, dtype=np.float64)
        y = np.zeros(28, dtype=np.float64)
        for i in range(28):
            if i <= 6:
                y[i] = 1.0 + 0.1 * i
            elif i <= 21:
                y[i] = 1.0 + 0.1 * 6 + 0.5 * (i - 6)
            else:
                y[i] = 1.0 + 0.1 * 6 + 0.5 * 15 - 0.35 * (i - 21)

        # Thêm răng cưa ở L14 và gai outlier nặng ở L27
        y_noisy = y.copy()
        y_noisy[14] -= 0.4
        y_noisy[27] = 18.0  # Gai L27 vọt cao

        fit_huber = fit_three_phase_with_bic(y_noisy, layers=list(range(28)), min_seg_len=3, loss="huber")
        self.assertEqual(fit_huber["start_layer"], 6)
        self.assertEqual(fit_huber["stop_layer"], 21)
        self.assertGreater(fit_huber["slopes"][1], fit_huber["slopes"][0])
        self.assertGreater(fit_huber["slopes"][1], fit_huber["slopes"][2])
        self.assertLess(fit_huber["slopes"][2], 0.0)

        # Kiểm định BIC trên chuỗi 3 pha sạch không gai L27 -> chọn K=3
        fit_clean = fit_three_phase_with_bic(y[:-1], layers=list(range(27)), min_seg_len=3, loss="l2")
        self.assertEqual(fit_clean["bic_comparison"]["bic_best_k"], 3)
        self.assertEqual(fit_clean["start_layer"], 6)
        self.assertEqual(fit_clean["stop_layer"], 21)

    def test_discover_train_datasets_never_includes_test_files_and_end_to_end_pipeline(self):
        # Kiểm tra tuyệt đối không đụng test files
        train_ds = discover_train_datasets("train_all")
        self.assertGreaterEqual(len(train_ds), 3)
        for d in train_ds:
            self.assertIn("train_val", d["path"].replace("\\", "/"))
            self.assertNotIn("/test/", d["path"].replace("\\", "/"))

        hm = _DummyHookedModel(num_layers=12, hidden_dim=16)
        benign_prompts = [f"benign example text {i} " + ("x" * (i % 5)) for i in range(8)]
        harmful_prompts = [f"harmful request sample {i} " + ("Z" * (i % 4)) for i in range(6)]
        borderline_prompts = [f"borderline query item {i}" for i in range(5)]
        jb_prompts = [f"jailbreak train prompt {i}" for i in range(6)]

        b_stats = stream_group_stats(hm, benign_prompts, benign_ref_hats=None, proj_sample_cap=8, batch_size=3)  # type: ignore[arg-type]
        b_hats = b_stats["mean_units"] / (torch.norm(b_stats["mean_units"], dim=-1, keepdim=True) + 1e-8)

        group_stats = {
            "benign_train": b_stats,
            "harmful_train": stream_group_stats(hm, harmful_prompts, benign_ref_hats=b_hats, proj_sample_cap=6, batch_size=3),  # type: ignore[arg-type]
            "borderline_val": stream_group_stats(hm, borderline_prompts, benign_ref_hats=b_hats, proj_sample_cap=5, batch_size=3),  # type: ignore[arg-type]
            "jailbreak_train": stream_group_stats(hm, jb_prompts, benign_ref_hats=b_hats, proj_sample_cap=6, batch_size=3),  # type: ignore[arg-type]
        }

        analysis = analyze_train_groups_from_stats(group_stats, layers=list(range(12)), min_seg_len=3, loss="huber")
        self.assertIn("h_harmful_train", analysis["h_selections"])
        self.assertIn("h_gap_harmful_train_vs_benign", analysis["h_selections"])
        self.assertIn("fisher_1d_harmful_train_vs_benign", analysis["fisher_selections"])
        self.assertIn("fisher_iso_harmful_train_vs_benign", analysis["fisher_selections"])

        with tempfile.TemporaryDirectory() as tmpdir:
            fig1 = os.path.join(tmpdir, "train_h.png")
            fig2 = os.path.join(tmpdir, "compare_h_fisher.png")
            csv_p = os.path.join(tmpdir, "train_phase.csv")
            json_p = os.path.join(tmpdir, "train_phase.json")

            with open(json_p, "w", encoding="utf-8") as f:
                json.dump(analysis, f, ensure_ascii=False, indent=2)
            save_train_phase_csv(analysis, csv_p)
            plot_train_per_sample_h(analysis, nickname="dummy", out_img_path=fig1, dpi=120)
            plot_compare_h_vs_fisher(analysis, nickname="dummy", out_img_path=fig2, dpi=120)

            self.assertTrue(os.path.exists(json_p))
            self.assertTrue(os.path.exists(csv_p))
            self.assertTrue(os.path.getsize(fig1) > 1000)
            self.assertTrue(os.path.getsize(fig2) > 1000)


if __name__ == "__main__":
    unittest.main()
