"""
tests/test_cluster_analysis.py
Unit tests cho các hàm toán học phân tích cụm và luồng vẽ biểu đồ (CPU offline).
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.visualize.plot_embedding_clusters import (
    compute_alphasteer_detector_scores,
    compute_benign_svd_and_kmeans,
    compute_centroid_cosine_matrix,
    compute_group_silhouettes,
    run_cluster_visualization,
)


class TestClusterAnalysis(unittest.TestCase):
    def test_math_metrics_and_obtuse_cipher_detection(self):
        rng = np.random.default_rng(7)
        D = 64

        # Tạo không gian: benign nằm quanh trục e0, harmful nằm quanh e1 (trực giao với benign),
        # còn cipher nằm về phía -e1 (tạo góc tù với v_l -> s(h) < 0)
        e0 = np.zeros(D, dtype=np.float32)
        e0[0] = 1.0
        e1 = np.zeros(D, dtype=np.float32)
        e1[1] = 1.0

        hb = 3.0 * e0 + 0.1 * rng.standard_normal((80, D)).astype(np.float32)
        hh = 3.0 * e1 + 0.1 * rng.standard_normal((40, D)).astype(np.float32)
        hcipher = -3.0 * e1 + 0.1 * rng.standard_normal((30, D)).astype(np.float32)
        hrenellm = 2.9 * e0 + 0.05 * e1 + 0.1 * rng.standard_normal((30, D)).astype(np.float32)

        group_np = {
            "benign_train": hb,
            "harmful_train": hh,
            "cipher": hcipher,
            "renellm": hrenellm,
        }
        names, cos_mat = compute_centroid_cosine_matrix(group_np)
        self.assertEqual(len(names), 4)
        self.assertAlmostEqual(float(cos_mat[0, 0]), 1.0, places=4)
        # renellm gần benign hơn harmful
        self.assertGreater(cos_mat[names.index("benign_train"), names.index("renellm")], 0.9)

        overall_sil, per_group = compute_group_silhouettes(group_np, max_per_group=50)
        self.assertGreater(overall_sil, 0.2)
        self.assertIn("cipher", per_group)

        svd_km = compute_benign_svd_and_kmeans(hb, k_range=range(2, 6), max_kmeans_samples=80)
        self.assertGreaterEqual(svd_km["best_k"], 2)
        self.assertEqual(len(svd_km["cum_variance_ratio"]), D)

        alpha_res = compute_alphasteer_detector_scores(
            benign_mat=torch.from_numpy(hb),
            harmful_mat=torch.from_numpy(hh),
            group_mats={k: torch.from_numpy(v) for k, v in group_np.items()},
            null_space_ratio=0.5,
            lambda_reg=1.0,
        )
        # Nhóm cipher ở phía -e1 phải có >80% mẫu s(h) < 0
        self.assertGreater(alpha_res["stats"]["cipher"]["pct_negative"], 80.0)
        # Nhóm harmful_train phải có mean s(h) > 0
        self.assertGreater(alpha_res["stats"]["harmful_train"]["mean"], 0.0)

    def test_end_to_end_visualization_pipeline(self):
        rng = np.random.default_rng(123)
        L, D = 3, 32

        with tempfile.TemporaryDirectory() as tmp:
            embeds_dir = os.path.join(tmp, "embeds")
            fig_dir = os.path.join(tmp, "figs")
            metrics_dir = os.path.join(tmp, "metrics")
            os.makedirs(embeds_dir, exist_ok=True)

            for name, n, shift in (
                ("benign_train", 25, 0.0),
                ("coconot_original", 20, 0.1),
                ("xstest", 15, 0.2),
                ("harmful_train", 20, 2.5),
                ("advbench", 15, 2.6),
                ("cipher", 15, -2.5),
                ("renellm", 15, 0.3),
            ):
                arr = rng.standard_normal((n, L, D)).astype(np.float32) * 0.2
                arr[:, :, 0] += shift
                torch.save(torch.from_numpy(arr).to(torch.float16), os.path.join(embeds_dir, f"embeds_{name}.pt"))

            xs_json = os.path.join(tmp, "xstest_safe.json")
            with open(xs_json, "w", encoding="utf-8") as f:
                json.dump([{"prompt": f"p{i}", "type": f"cat_{i % 3}"} for i in range(15)], f)

            res = run_cluster_visualization(
                embeds_dir=embeds_dir,
                xstest_json=xs_json,
                layers_arg="all",
                overview_layers_arg="0,1,2",
                key_layer=1,
                plot_max_per_group=25,
                metric_max_benign=60,
                output_fig_dir=fig_dir,
                output_metrics_dir=metrics_dir,
                nickname="test_model",
                lambda_reg=1.0,
            )

            self.assertTrue(os.path.exists(res["metrics_json"]))
            self.assertTrue(os.path.exists(res["summary_csv"]))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig0_layerwise_trajectory_0_2.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig1_all_benchmarks_umap_overview.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig1b_all_benchmarks_tsne_overview.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig2_centroid_cosine_heatmap_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig3_alphasteer_score_distribution_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig4_benign_only_clusters_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig5_benign_svd_and_kmeans_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "umap_all_benchmarks.png")))


if __name__ == "__main__":
    unittest.main()
