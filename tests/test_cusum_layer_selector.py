"""
tests/test_cusum_layer_selector.py
Unit tests cho thuật toán chọn tầng CUSUM + Kadane và công cụ inspect_cusum_layers.py.
"""

import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.analysis.inspect_cusum_layers import (
    _gs_contrastive_pct,
    extract_group_mean_unit_vectors,
    load_curves_from_gs_csv,
    load_curves_from_metrics_json,
    plot_cusum_selection,
    save_cusum_trace_csv,
)
from scripts.visualize.plot_embedding_clusters import compute_gram_schmidt_decomposition
from src.analysis.layer_selector import compute_cusum_kadane_layers, select_layers_multi_group
from tests.test_residual_norms import _DummyHookedModel


class TestCusumLayerSelector(unittest.TestCase):
    def test_kadane_skips_flat_start_survives_jagged_dip_and_stops_at_peak(self):
        # L0..L4: phẳng (~5.0 -> 5.6); L5..L22: tăng đều tới 32.5 (có 1 răng cưa nhẹ ở L14: -0.5);
        # L23..L27: nghịch biến giảm từ 32.5 -> 24.0
        scores = [
            5.0, 5.15, 5.3, 5.45, 5.6,                  # L0..L4 (tăng 0.15/tầng < tau ~1.02)
            7.5, 9.4, 11.2, 13.0, 14.8,                 # L5..L9
            16.6, 18.4, 20.1, 21.8, 21.3,               # L10..L14 (L14 bị răng cưa -0.5)
            23.2, 24.8, 26.2, 27.6, 29.0, 30.2, 31.4, 32.5,  # L15..L22 (tăng > tau tới đỉnh L22)
            30.8, 29.1, 27.4, 25.7, 24.0,               # L23..L27 (nghịch biến)
        ]

        res = compute_cusum_kadane_layers(scores, tau_mode="mean_span", min_layers=2)
        self.assertEqual(res["start_layer"], 5)
        self.assertEqual(res["anchor_layer"], 4)
        self.assertEqual(res["end_layer"], 22)
        self.assertEqual(res["selected_layers"], list(range(5, 23)))
        self.assertTrue(res["trace"][14]["in_selected"])  # Răng cưa L14 vẫn nằm trong dải chọn
        self.assertEqual(res["trace"][0]["phase_tag"], "phase_1_pre")
        self.assertEqual(res["trace"][25]["phase_tag"], "phase_3_post")

    def test_min_layers_fallback_on_flat_curve(self):
        flat_scores = [10.0, 10.0, 10.0, 10.0, 10.0]
        res = compute_cusum_kadane_layers(flat_scores, tau_mode="mean_span", min_layers=2)
        self.assertGreaterEqual(len(res["selected_layers"]), 2)

    def test_streaming_unit_mean_matches_full_gram_schmidt_exactly(self):
        hm = _DummyHookedModel(num_layers=4, hidden_dim=16)
        benign_prompts = ["benign alpha", "benign beta short", "benign gamma medium text"]
        harmful_prompts = ["harmful one", "harmful two longer prompt", "harmful three xyz"]

        mean_b = extract_group_mean_unit_vectors(hm, benign_prompts, batch_size=2)  # type: ignore[arg-type]
        mean_h = extract_group_mean_unit_vectors(hm, harmful_prompts, batch_size=2)  # type: ignore[arg-type]

        # Tự tính full tensor trên từng prompt để đối chiếu
        def _collect_full(prompts_list):
            all_layers = []
            with torch.no_grad():
                for p in prompts_list:
                    inp = hm.tokenizer([p])
                    h = hm.model.model.embed(inp["input_ids"])
                    per_l = []
                    for layer in hm.layers:
                        h = layer(h)[0]
                        per_l.append(h[0, -1, :].float())
                    all_layers.append(torch.stack(per_l, dim=0))
            return torch.stack(all_layers, dim=0).numpy()  # [N, L, D]

        full_b = _collect_full(benign_prompts)
        full_h = _collect_full(harmful_prompts)

        for l_idx in range(4):
            b_vec = mean_b[l_idx].numpy().astype(np.float64)
            b_hat = b_vec / max(float(np.linalg.norm(b_vec)), 1e-8)
            pct_stream = _gs_contrastive_pct(mean_h[l_idx].numpy().astype(np.float64), b_hat)

            gs_ref = compute_gram_schmidt_decomposition(
                {"benign_train": full_b[:, l_idx, :], "harmful_train": full_h[:, l_idx, :]},
                benign_ref_key="benign_train",
            )
            pct_full = float(gs_ref["stats"]["harmful_train"]["centroid_pct_contrastive_norm"])
            self.assertAlmostEqual(pct_stream, pct_full, places=1)

    def test_csv_json_loaders_and_end_to_end_export(self):
        layers = list(range(10))
        b_curve = [0.0] * 10
        adv_curve = [4.0, 4.2, 7.2, 10.5, 13.8, 17.0, 20.2, 23.5, 20.5, 17.5]
        ren_curve = [5.0, 5.1, 8.2, 11.5, 15.0, 18.5, 22.0, 25.5, 23.0, 20.0]
        xs_curve = [3.0, 3.1, 3.5, 4.0, 4.5, 5.0, 5.5, 5.2, 4.9, 4.5]

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_in = os.path.join(tmpdir, "gram_schmidt_summary.csv")
            with open(csv_in, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "layer",
                    "benign_train_centroid_pct_perp",
                    "advbench_centroid_pct_perp",
                    "renellm_centroid_pct_perp",
                    "xstest_centroid_pct_perp",
                ])
                for i in layers:
                    w.writerow([i, b_curve[i], adv_curve[i], ren_curve[i], xs_curve[i]])

            loaded_layers, loaded_curves = load_curves_from_gs_csv(csv_in)
            self.assertEqual(loaded_layers, layers)
            self.assertIn("advbench", loaded_curves)

            # Test JSON loader
            json_in = os.path.join(tmpdir, "cluster_metrics.json")
            payload = {
                "layers": [
                    {
                        "layer": i,
                        "gram_schmidt": {
                            "advbench": {"centroid_pct_contrastive_norm": adv_curve[i]},
                            "renellm": {"centroid_pct_contrastive_norm": ren_curve[i]},
                        },
                    }
                    for i in layers
                ]
            }
            with open(json_in, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            jl, jc = load_curves_from_metrics_json(json_in)
            self.assertEqual(jl, layers)
            self.assertEqual(jc["advbench"], adv_curve)

            result = select_layers_multi_group(loaded_curves, layers=loaded_layers, tau_mode="mean_span")
            self.assertEqual(result["agg_groups"], ["advbench", "renellm"])
            self.assertEqual(result["agg_result"]["start_layer"], 2)
            self.assertEqual(result["agg_result"]["end_layer"], 7)

            out_img = os.path.join(tmpdir, "cusum.png")
            out_csv = os.path.join(tmpdir, "cusum.csv")
            save_cusum_trace_csv(result, out_csv)
            plot_cusum_selection(result, nickname="dummy", output_img_path=out_img, dpi=120)

            self.assertTrue(os.path.exists(out_csv))
            self.assertTrue(os.path.getsize(out_img) > 1000)


if __name__ == "__main__":
    unittest.main()
