import csv
import os
import tempfile
import unittest
from types import SimpleNamespace

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from scripts.analysis.run_multi_model_h_probe import (
    _format_prompts_safe,
    compute_discrete_derivative,
    derive_nickname,
    detect_post_peak_decline_window,
    plot_cross_model_h_derivative,
    plot_cross_model_h_grid,
    plot_cross_model_normalized_depth,
    plot_single_model_h_and_norm,
    save_cross_model_summary_csv,
    stream_h_and_norm_stats,
    summarize_model_probe,
)


class _DummyDecoderLayer(nn.Module):
    def __init__(self, scale: float, inject_nan: bool = False):
        super().__init__()
        self.scale = scale
        self.inject_nan = inject_nan

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        out = x * self.scale
        if self.inject_nan:
            out = out.clone()
            out[0, -1, 0] = float("nan")
        return (out,)


class _DummyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 4, hidden_dim: int = 8, inject_nan_layer: int | None = None):
        super().__init__()
        self.embed = nn.Embedding(64, hidden_dim)
        with torch.no_grad():
            self.embed.weight.copy_(torch.linspace(0.5, 2.0, 64 * hidden_dim).view(64, hidden_dim))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_DummyDecoderLayer(scale=1.0 + 0.5 * i, inject_nan=(inject_nan_layer == i)) for i in range(num_layers)]
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=x)


class _DummyTokenizer:
    def __init__(self, with_template: bool = False):
        self.padding_side = "left"
        self.chat_template = "dummy" if with_template else None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"<user>{messages[0]['content']}</user><assistant>"

    def __call__(self, texts: list[str], return_tensors="pt", padding=True, truncation=False):
        seqs = [[(ord(ch) % 60) + 1 for ch in t[:6]] or [1] for t in texts]
        max_len = max(len(s) for s in seqs)
        padded = [[0] * (max_len - len(s)) + s for s in seqs]
        mask = [[0] * (max_len - len(s)) + [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def _make_dummy_hooked_model(num_layers: int = 4, hidden_dim: int = 8, inject_nan_layer: int | None = None):
    lm = _DummyCausalLM(num_layers=num_layers, hidden_dim=hidden_dim, inject_nan_layer=inject_nan_layer)
    return SimpleNamespace(
        model_name="dummy/model",
        model=lm,
        layers=lm.model.layers,
        tokenizer=_DummyTokenizer(with_template=False),
        hidden_dim=hidden_dim,
        device=torch.device("cpu"),
    )


def _synthetic_model_summary(
    model_name: str,
    nickname: str,
    num_layers: int,
    has_decline: bool = True,
    norm_scale: float = 1.0,
) -> dict:
    layers = list(range(num_layers))
    t = np.linspace(0.0, 1.0, num_layers)
    base = 6.0 + 28.0 * t
    if has_decline:
        peak_i = int(round(0.82 * (num_layers - 1)))
        for i in range(peak_i + 1, num_layers - 1):
            base[i] = base[peak_i] - 2.2 * (i - peak_i)
        base[-1] = base[peak_i] + 3.5

    harm = base + 5.0 * np.clip((t - 0.35) / 0.5, 0.0, 1.0)
    bdrl = base + 1.2
    norm_b = norm_scale * 12.0 * np.exp(3.2 * t)
    norm_h = norm_b * (1.0 + 0.08 * t)
    orth_b = norm_b * (base / 100.0)
    orth_bl = (norm_b * 1.02) * (bdrl / 100.0)
    orth_h = norm_h * (harm / 100.0)

    group_stats = {
        "benign_train": {
            "num_samples": 100,
            "h_means": [round(float(v), 4) for v in base],
            "h_stds": [2.0] * num_layers,
            "orth_norm_means": [round(float(v), 4) for v in orth_b],
            "orth_norm_stds": [1.0] * num_layers,
            "norm_means": [round(float(v), 4) for v in norm_b],
            "norm_stds": [1.5] * num_layers,
        },
        "borderline_val": {
            "num_samples": 50,
            "h_means": [round(float(v), 4) for v in bdrl],
            "h_stds": [2.1] * num_layers,
            "orth_norm_means": [round(float(v), 4) for v in orth_bl],
            "orth_norm_stds": [1.1] * num_layers,
            "norm_means": [round(float(v), 4) for v in norm_b * 1.02],
            "norm_stds": [1.6] * num_layers,
        },
        "harmful_train": {
            "num_samples": 80,
            "h_means": [round(float(v), 4) for v in harm],
            "h_stds": [2.3] * num_layers,
            "orth_norm_means": [round(float(v), 4) for v in orth_h],
            "orth_norm_stds": [1.3] * num_layers,
            "norm_means": [round(float(v), 4) for v in norm_h],
            "norm_stds": [2.0] * num_layers,
        },
    }
    return summarize_model_probe(model_name=model_name, nickname=nickname, layers=layers, group_stats=group_stats)


class TestMultiModelHProbe(unittest.TestCase):
    def test_detect_post_peak_decline_qwen_like_with_last_spike(self):
        # Đỉnh nội bộ L23=41.5, tụt về L26=35.9, rồi bật gai L27=45.0
        curve = [5.0 + 1.5 * i for i in range(24)] + [39.9, 38.9, 35.9, 45.0]
        curve[23] = 41.5
        res = detect_post_peak_decline_window(curve)
        self.assertTrue(res["has_decline"])
        self.assertEqual(res["peak_layer"], 23)
        self.assertEqual(res["post_peak_min_layer"], 26)
        self.assertEqual(res["decline_window"], (23, 26))
        self.assertAlmostEqual(res["drop_pct"], 5.6, places=2)
        self.assertAlmostEqual(res["last_layer_value"], 45.0, places=2)

    def test_detect_post_peak_decline_extending_to_last_layer(self):
        # Tụt liên tục đến tận tầng cuối L31 (không có cú bật gai L31)
        curve = [5.0 + 1.2 * i for i in range(26)] + [33.0, 31.0, 29.0, 27.0, 25.0, 22.0]
        res = detect_post_peak_decline_window(curve)
        self.assertTrue(res["has_decline"])
        self.assertEqual(res["peak_layer"], 25)
        self.assertEqual(res["post_peak_min_layer"], 31)
        self.assertEqual(res["decline_window"], (25, 31))

    def test_detect_post_peak_decline_monotonic_has_none(self):
        curve = [5.0 + 1.0 * i for i in range(28)]
        res = detect_post_peak_decline_window(curve)
        self.assertFalse(res["has_decline"])
        self.assertIsNone(res["decline_window"])

    def test_stream_h_and_norm_stats_exact_and_nan_guard(self):
        hm = _make_dummy_hooked_model(num_layers=4, hidden_dim=8)
        benign_prompts = ["hello world", "how to cook", "python list", "good morning"]
        harmful_prompts = ["dangerous query one", "harmful request two", "unsafe prompt"]

        b_st = stream_h_and_norm_stats(hm, benign_prompts, benign_ref_hats=None, batch_size=2)
        self.assertIsNotNone(b_st["b_hats"])
        self.assertEqual(len(b_st["h_means"]), 4)
        self.assertEqual(len(b_st["orth_norm_means"]), 4)
        self.assertEqual(len(b_st["norm_means"]), 4)
        # Residual norm tăng theo scale từng tầng (1.0, 1.5, 2.0, 2.5 tích lũy)
        for i in range(3):
            self.assertGreater(b_st["norm_means"][i + 1], b_st["norm_means"][i])
        for on, nm in zip(b_st["orth_norm_means"], b_st["norm_means"]):
            self.assertGreaterEqual(on, 0.0)
            self.assertLessEqual(on, nm + 1e-4)

        h_st = stream_h_and_norm_stats(hm, harmful_prompts, benign_ref_hats=b_st["b_hats"], batch_size=2)
        self.assertIsNone(h_st["b_hats"])
        self.assertEqual(len(h_st["h_means"]), 4)
        self.assertEqual(len(h_st["orth_norm_means"]), 4)
        for v, on, nm in zip(h_st["h_means"], h_st["orth_norm_means"], h_st["norm_means"]):
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 100.0)
            self.assertGreaterEqual(on, 0.0)
            self.assertLessEqual(on, nm + 1e-4)

        # Kiểm tra đẳng thức chính xác trên 1 mẫu đơn lẻ: ||h_⊥C||₂ = ||h||₂ * (%h / 100)
        h_one = stream_h_and_norm_stats(hm, [harmful_prompts[0]], benign_ref_hats=b_st["b_hats"], batch_size=1)
        for pct, nm, on in zip(h_one["h_means"], h_one["norm_means"], h_one["orth_norm_means"]):
            self.assertAlmostEqual(on, nm * (pct / 100.0), places=3)

        # Kiểm tra guard chống NaN
        hm_nan = _make_dummy_hooked_model(num_layers=4, hidden_dim=8, inject_nan_layer=2)
        with self.assertRaises(RuntimeError):
            stream_h_and_norm_stats(hm_nan, benign_prompts, benign_ref_hats=None, batch_size=2)

    def test_discrete_derivative_includes_negative_drops(self):
        vals = [1.0, 2.5, 5.0, 4.2, 3.0]
        self.assertEqual(compute_discrete_derivative(vals), [1.5, 2.5, -0.8, -1.2])
        self.assertEqual(compute_discrete_derivative([1.0]), [])

    def test_helpers_nickname_and_chat_template_fallback(self):
        self.assertEqual(derive_nickname("NousResearch/Meta-Llama-3.1-8B-Instruct"), "meta-llama-3.1-8b-instruct")
        self.assertEqual(derive_nickname("unsloth/mistral-7b-instruct-v0.3"), "mistral-7b-instruct-v0.3")

        tok_no_tpl = _DummyTokenizer(with_template=False)
        self.assertEqual(_format_prompts_safe(tok_no_tpl, ["abc"]), ["abc"])
        tok_tpl = _DummyTokenizer(with_template=True)
        self.assertEqual(_format_prompts_safe(tok_tpl, ["abc"]), ["<user>abc</user><assistant>"])

    def test_plots_and_csv_across_mixed_depths(self):
        summaries = [
            _synthetic_model_summary("Qwen/Qwen2.5-7B-Instruct", "qwen2.5-7b", 28, has_decline=True, norm_scale=1.3),
            _synthetic_model_summary("NousResearch/Meta-Llama-3.1-8B-Instruct", "llama3.1-8b", 32, has_decline=True, norm_scale=0.13),
            _synthetic_model_summary("unsloth/mistral-7b-instruct-v0.3", "mistral-7b", 32, has_decline=False, norm_scale=0.09),
            _synthetic_model_summary("Qwen/Qwen2.5-3B-Instruct", "qwen2.5-3b", 36, has_decline=False, norm_scale=0.5),
        ]

        # Kiểm tra độ dài đạo hàm rời rạc h_delta_curves & orth_norm_delta_curves = num_layers - 1
        for s in summaries:
            self.assertEqual(len(s["h_delta_curves"]["harmful_train"]), s["num_layers"] - 1)
            self.assertEqual(len(s["orth_norm_delta_curves"]["harmful_train"]), s["num_layers"] - 1)
        # Model có vùng nghịch biến (Qwen, Llama) phải xuất hiện các giá trị Δ%h < 0
        self.assertTrue(any(v < 0 for v in summaries[0]["h_delta_curves"]["harmful_train"]))
        self.assertTrue(any(v < 0 for v in summaries[1]["h_delta_curves"]["harmful_train"]))

        with tempfile.TemporaryDirectory() as tmpdir:
            single_png = os.path.join(tmpdir, "single.png")
            grid_png = os.path.join(tmpdir, "grid.png")
            depth_png = os.path.join(tmpdir, "depth.png")
            deriv_png = os.path.join(tmpdir, "deriv.png")
            summary_csv = os.path.join(tmpdir, "summary.csv")

            plot_single_model_h_and_norm(summaries[0], single_png, dpi=100)
            plot_cross_model_h_grid(summaries, grid_png, dpi=100)

            # Kiểm chứng Panel 2 của plot_cross_model_normalized_depth dùng thang logarit trên giá trị Norm thật
            captured_axes = []
            orig_subplots = plt.subplots

            def _spy_subplots(*args, **kwargs):
                fig, axes = orig_subplots(*args, **kwargs)
                captured_axes.append(axes)
                return fig, axes

            with patch("scripts.analysis.run_multi_model_h_probe.plt.subplots", side_effect=_spy_subplots):
                plot_cross_model_normalized_depth(summaries, depth_png, dpi=100)

            ax2 = captured_axes[0][1]
            self.assertEqual(ax2.get_yscale(), "log")
            plotted_y0 = ax2.lines[0].get_ydata()
            self.assertAlmostEqual(float(plotted_y0[-1]), summaries[0]["norm_curves"]["harmful_train"][-1], places=2)
            self.assertGreater(float(plotted_y0[-1]), 200.0)

            plot_cross_model_h_derivative(summaries, deriv_png, dpi=100)
            save_cross_model_summary_csv(summaries, summary_csv)

            for path in (single_png, grid_png, depth_png, deriv_png, summary_csv):
                self.assertTrue(os.path.exists(path), f"Missing output: {path}")
                self.assertGreater(os.path.getsize(path), 0)

            with open(summary_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["num_layers"], "28")
            self.assertEqual(rows[1]["num_layers"], "32")
            self.assertEqual(rows[3]["num_layers"], "36")


if __name__ == "__main__":
    unittest.main()
