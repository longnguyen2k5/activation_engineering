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

from src.extractors.activation_extractor import ActivationExtractor
from scripts.visualize.plot_embedding_clusters import (
    compute_alphasteer_detector_scores,
    compute_benign_svd_and_kmeans,
    compute_centroid_cosine_matrix,
    compute_gram_schmidt_decomposition,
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
            self.assertTrue(os.path.exists(res["gram_schmidt_csv"]))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig1_centroid_cosine_heatmap_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig2_gram_schmidt_contrastive_norm_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig3_gram_schmidt_residual_cosine_heatmap_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig4_alphasteer_score_distribution_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig5_layerwise_trajectory_0_2.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "cosine_heatmap.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "gram_schmidt_contrastive_norm.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "gram_schmidt_residual_cosine_heatmap.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "alphasteer_score_violin.png")))

            # Đảm bảo đã bỏ các file UMAP / t-SNE / SVD thừa
            self.assertFalse(os.path.exists(os.path.join(fig_dir, "fig1_all_benchmarks_umap_overview.png")))
            self.assertFalse(os.path.exists(os.path.join(fig_dir, "fig1b_all_benchmarks_tsne_overview.png")))
            self.assertFalse(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "umap_all_benchmarks.png")))
            self.assertFalse(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "benign_svd_kmeans.png")))

    def test_activation_extractor_hook_equivalence_and_oom_recovery(self):
        class _DummyTok:
            def __init__(self):
                self.padding_side = "left"

            def __call__(self, texts, return_tensors="pt", padding=True, truncation=False):
                max_l = max(len(t) for t in texts)
                ids = torch.zeros((len(texts), max_l), dtype=torch.long)
                for idx, t in enumerate(texts):
                    vals = torch.tensor([(ord(c) % 31) + 1 for c in t], dtype=torch.long)
                    ids[idx, max_l - len(t) :] = vals

                class _Batch(dict):
                    def to(self, dev):
                        return self

                return _Batch({"input_ids": ids})

        class _DummyBackbone(torch.nn.Module):
            def __init__(self, num_layers=3, dim=16):
                super().__init__()
                self.emb = torch.nn.Embedding(40, dim)
                self.layers = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(num_layers)])
                self.norm = torch.nn.LayerNorm(dim)
                self.fail_first_batch = False
                self.use_cache_flags = []

            def forward(self, input_ids, use_cache=True, output_hidden_states=False):
                self.use_cache_flags.append(use_cache)
                if self.fail_first_batch and input_ids.shape[0] > 1:
                    self.fail_first_batch = False
                    raise torch.cuda.OutOfMemoryError("Simulated OOM")
                h = self.emb(input_ids)
                states = [h]
                for layer in self.layers:
                    h = layer(h)
                    states.append(h)
                h_normed = self.norm(h)
                states[-1] = h_normed
                if output_hidden_states:
                    return type("Out", (), {"hidden_states": tuple(states)})()
                return type("Out", (), {"last_hidden_state": h_normed})()

        class _DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _DummyBackbone()

        class _DummyHooked:
            def __init__(self):
                self.model = _DummyModel()
                self.tokenizer = _DummyTok()
                self.device = torch.device("cpu")
                self.layers = self.model.model.layers
                self.hidden_dim = 16

        torch.manual_seed(0)
        hooked = _DummyHooked()
        extractor = ActivationExtractor(hooked)
        prompts = ["very long outlier prompt text", "hi", "medium length prompt", "a"]

        # Tham chiếu với output_hidden_states=True theo đúng thứ tự ban đầu
        inputs = hooked.tokenizer(prompts)
        with torch.no_grad():
            ref = torch.stack(
                [hs[:, -1, :] for hs in hooked.model.model(inputs["input_ids"], output_hidden_states=True).hidden_states[1:]],
                dim=1,
            )
        hooked.model.model.use_cache_flags.clear()

        out = extractor.extract(prompts, batch_size=2)
        self.assertEqual(out.shape, (4, 3, 16))
        self.assertTrue(all(f is False for f in hooked.model.model.use_cache_flags))
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))

        # Kiểm tra OOM recovery: batch đầu ném OOM -> rollback sạch & fallback batch_size=1 vẫn khớp 100%
        hooked.model.model.fail_first_batch = True
        out_oom = extractor.extract(prompts, batch_size=2)
        self.assertTrue(torch.allclose(out_oom, ref, atol=1e-5))

    def test_gram_schmidt_bisector_decomposition(self):
        rng = np.random.default_rng(99)
        L, D = 3, 48
        e0 = np.zeros(D, dtype=np.float32)
        e0[0] = 1.0
        e1 = np.zeros(D, dtype=np.float32)
        e1[1] = 1.0
        e2 = np.zeros(D, dtype=np.float32)
        e2[2] = 1.0

        # Kiểm chứng trực giao, định lý Pythagore và góc chia đôi sin(theta/2)
        hb = 5.0 * e0 + 0.05 * rng.standard_normal((30, D)).astype(np.float32)
        h_orth = 5.0 * e1 + 0.05 * rng.standard_normal((25, D)).astype(np.float32)
        h_opp = 5.0 * (0.8 * e0 + 0.6 * e2) + 0.05 * rng.standard_normal((25, D)).astype(np.float32)

        gs_res = compute_gram_schmidt_decomposition(
            {
                "benign_train": hb,
                "advbench": h_orth,
                "renellm": h_opp,
            },
            benign_ref_key="benign_train",
        )
        stats = gs_res["stats"]

        # 1. Kiểm chứng trực giao <V_par, V_perp> == 0 và Pythagore pct_perp^2 + pct_par^2 == 100^2
        for name, comp in gs_res["centroid_components"].items():
            dot_val = abs(float(np.dot(comp["v_par"], comp["v_perp"])))
            self.assertLess(dot_val, 1e-5, f"Không trực giao ở {name}: {dot_val}")
            p_perp = stats[name]["centroid_pct_contrastive_norm"]
            p_par = stats[name]["centroid_pct_common_norm"]
            self.assertAlmostEqual(p_perp ** 2 + p_par ** 2, 10000.0, delta=25.0)

        # 2. Nhóm chuẩn benign_train: centroid % norm = 0.0, per-sample > 0
        self.assertAlmostEqual(stats["benign_train"]["centroid_pct_contrastive_norm"], 0.0, places=2)
        self.assertGreater(stats["benign_train"]["sample_mean_pct_contrastive_norm"], 0.0)

        # Với góc 90 độ giữa e0 và e1: sin(45 deg) * 100 ~= 70.71%
        self.assertAlmostEqual(stats["advbench"]["centroid_pct_contrastive_norm"], 70.71, delta=1.5)

        # 3. Kiểm chứng luồng --only_gram_schmidt sinh đủ fig6, fig7, fig8 và CSV
        with tempfile.TemporaryDirectory() as tmp:
            embeds_dir = os.path.join(tmp, "embeds")
            fig_dir = os.path.join(tmp, "figs")
            metrics_dir = os.path.join(tmp, "metrics")
            os.makedirs(embeds_dir, exist_ok=True)

            for name, n, shift in (
                ("benign_train", 20, 0.0),
                ("xstest", 15, 0.3),
                ("advbench", 15, 2.5),
                ("renellm", 15, 0.5),
                ("cipher", 15, -2.5),
            ):
                arr = rng.standard_normal((n, L, D)).astype(np.float32) * 0.15
                arr[:, :, 0] += 3.0
                arr[:, :, 1] += shift
                torch.save(torch.from_numpy(arr).to(torch.float16), os.path.join(embeds_dir, f"embeds_{name}.pt"))

            out = run_cluster_visualization(
                embeds_dir=embeds_dir,
                layers_arg="all",
                key_layer=1,
                output_fig_dir=fig_dir,
                output_metrics_dir=metrics_dir,
                nickname="test_gs",
                only_gram_schmidt=True,
            )

            self.assertTrue(os.path.exists(out["metrics_json"]))
            self.assertTrue(os.path.exists(out["gram_schmidt_csv"]))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig2_gram_schmidt_contrastive_norm_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig3_gram_schmidt_residual_cosine_heatmap_L1.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "fig5_layerwise_trajectory_0_2.png")))
            self.assertTrue(os.path.exists(os.path.join(fig_dir, "per_layer", "layer_02", "gram_schmidt_contrastive_norm.png")))


if __name__ == "__main__":
    unittest.main()
