"""
tests/test_residual_norms.py
Unit tests kiểm chứng toán học cho ResidualStreamExtractor, compute_residual_norm_statistics
và pipeline vẽ biểu đồ plot_residual_norms.py (chạy độc lập không cần GPU / cache cũ).
"""

import json
import os
import sys
import tempfile
import types
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.visualize.plot_residual_norms import (
    load_prompts_from_json,
    plot_residual_norm_curves,
    save_residual_norm_csv,
)
from src.analysis.norm_analyzer import compute_residual_norm_statistics
from src.extractors.residual_extractor import ResidualStreamExtractor


class _DummyRMSNorm(nn.Module):
    """RMSNorm giả có hệ số scale lớn để phân biệt rõ ràng trước vs sau chuẩn hóa."""

    def __init__(self, hidden_dim: int, gamma_val: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.full((hidden_dim,), float(gamma_val)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + 1e-6)
        return (x.float() / rms) * self.weight


class _DummyBlock(nn.Module):
    """Một decoder layer Pre-Norm: x -> + Attn(LN1(x)) -> + MLP(LN2(h_mid))."""

    def __init__(self, hidden_dim: int, layer_idx: int):
        super().__init__()
        self.input_layernorm = _DummyRMSNorm(hidden_dim, gamma_val=1.0)
        self.self_attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.post_attention_layernorm = _DummyRMSNorm(hidden_dim, gamma_val=1.0)
        self.mlp = nn.Linear(hidden_dim, hidden_dim, bias=False)

        with torch.no_grad():
            # Khởi tạo có kiểm soát để norm Residual Stream tăng dần theo tầng
            self.self_attn.weight.copy_(torch.eye(hidden_dim) * (0.25 * (layer_idx + 1)))
            self.mlp.weight.copy_(torch.eye(hidden_dim) * (0.35 * (layer_idx + 1)))

    def forward(self, hidden_states: torch.Tensor):
        h_mid = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        h_post = h_mid + self.mlp(self.post_attention_layernorm(h_mid))
        return (h_post,)


class _DummyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_dim: int = 16, num_layers: int = 4):
        super().__init__()
        torch.manual_seed(42)
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        with torch.no_grad():
            # Scale embedding rõ rệt để các prompt khác nhau tạo ra norm khác nhau
            for idx in range(vocab_size):
                self.embed.weight[idx].fill_(float((idx % 17) + 1) * 0.5)
        self.layers = nn.ModuleList([_DummyBlock(hidden_dim, l) for l in range(num_layers)])
        # Final_Norm nén biên độ về gamma=0.1 để dễ kiểm tra L{last} KHÔNG bị đè bởi final_norm
        self.norm = _DummyRMSNorm(hidden_dim, gamma_val=0.1)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        logits_to_keep: int | None = None,
    ):
        del attention_mask, use_cache, output_hidden_states, logits_to_keep
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)[0]
        h_normed = self.norm(h)
        logits = self.lm_head(h_normed)
        return types.SimpleNamespace(logits=logits)


class _DummyWrapperCausalLM(nn.Module):
    """Mô phỏng đúng cấu trúc Qwen2ForCausalLM (.model.layers, .model.norm, .lm_head)."""

    def __init__(self, num_layers: int = 4, hidden_dim: int = 16):
        super().__init__()
        self.model = _DummyCausalLM(hidden_dim=hidden_dim, num_layers=num_layers)
        self.lm_head = self.model.lm_head

    def forward(self, **kwargs):
        return self.model(**kwargs)


class _DummyTokenizer:
    def __init__(self):
        self.padding_side = "left"
        self.pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=False):
        del return_tensors, padding, truncation
        encoded = []
        for t in texts:
            # Sinh token ids phụ thuộc nội dung và độ dài chuỗi (token cuối quyết định mạnh norm)
            ids = [((ord(ch) % 60) + 1) for ch in t] or [1]
            encoded.append(ids)
        max_len = max(len(x) for x in encoded)
        padded = []
        masks = []
        for ids in encoded:
            pad_n = max_len - len(ids)
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * pad_n + ids)
                masks.append([0] * pad_n + [1] * len(ids))
            else:
                padded.append(ids + [self.pad_token_id] * pad_n)
                masks.append([1] * len(ids) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _DummyHookedModel:
    def __init__(self, num_layers: int = 4, hidden_dim: int = 16):
        self.model = _DummyWrapperCausalLM(num_layers=num_layers, hidden_dim=hidden_dim)
        self.layers = self.model.model.layers
        self.tokenizer = _DummyTokenizer()
        self.device = torch.device("cpu")
        self.hidden_dim = hidden_dim


class TestResidualNorms(unittest.TestCase):
    def test_extract_norms_captures_raw_layers_not_final_norm_and_preserves_order(self):
        hm = _DummyHookedModel(num_layers=4, hidden_dim=16)
        extractor = ResidualStreamExtractor(hm)  # type: ignore[arg-type]

        # Cố tình xáo trộn độ dài ngắn-dài xen kẽ để test khôi phục đúng thứ tự gốc
        prompts = [
            "a" * 50 + "A",
            "b!",
            "ccc" * 10 + "Z",
            "d",
            "long prompt example number five " + "Q",
        ]

        norms_no_final = extractor.extract_norms(
            prompts,
            include_final_norm=False,
            batch_size=2,
            max_batch_tokens=40,
        )
        self.assertEqual(list(norms_no_final.keys()), ["L0", "L1", "L2", "L3"])

        # Tự tính ground-truth đầu ra từng layers[l] và đầu ra model.norm
        expected_layers: dict[str, list[float]] = {f"L{l}": [] for l in range(4)}
        expected_final: list[float] = []
        with torch.no_grad():
            for p in prompts:
                inp = hm.tokenizer([p])
                h = hm.model.model.embed(inp["input_ids"])
                for l, layer in enumerate(hm.layers):
                    h = layer(h)[0]
                    expected_layers[f"L{l}"].append(float(torch.norm(h[0, -1, :].float()).item()))
                h_final = hm.model.model.norm(h)
                expected_final.append(float(torch.norm(h_final[0, -1, :].float()).item()))

        for key in ["L0", "L1", "L2", "L3"]:
            actual = norms_no_final[key]
            self.assertEqual(actual.shape, (len(prompts),))
            for idx, exp_val in enumerate(expected_layers[key]):
                self.assertAlmostEqual(float(actual[idx].item()), exp_val, places=4)

        # Kiểm tra tầng cuối L3 KHÔNG bị nén bởi final_norm (gamma=0.1)
        self.assertGreater(float(norms_no_final["L3"].mean().item()), float(torch.tensor(expected_final).mean().item()) * 5.0)

        # Bật include_final_norm=True -> có thêm Final_Norm tách biệt
        norms_with_final = extractor.extract_norms(
            prompts,
            include_final_norm=True,
            batch_size=3,
            max_batch_tokens=200,
        )
        self.assertEqual(list(norms_with_final.keys()), ["L0", "L1", "L2", "L3", "Final_Norm"])
        for idx, exp_f in enumerate(expected_final):
            self.assertAlmostEqual(float(norms_with_final["Final_Norm"][idx].item()), exp_f, places=4)

    def test_statistics_supports_1d_and_2d_and_plots_end_to_end(self):
        hm = _DummyHookedModel(num_layers=6, hidden_dim=16)
        extractor = ResidualStreamExtractor(hm)  # type: ignore[arg-type]

        harmful_prompts = ["harmful prompt " + chr(65 + i) for i in range(6)]
        benign_prompts = ["benign short " + chr(97 + i) for i in range(8)]

        h_norms = extractor.extract_norms(harmful_prompts, include_final_norm=True, batch_size=3)
        b_norms = extractor.extract_norms(benign_prompts, include_final_norm=True, batch_size=4)

        stats = compute_residual_norm_statistics(h_norms, b_norms)
        self.assertEqual(stats["point_labels"], ["L0", "L1", "L2", "L3", "L4", "L5", "Final_Norm"])
        self.assertEqual(stats["num_harmful_samples"], 6)
        self.assertEqual(stats["num_benign_samples"], 8)
        self.assertIsNone(stats["harmful_deltas"][-1])
        self.assertNotEqual(stats["max_norm_point"], "Final_Norm")

        # Đối chiếu với đầu vào tensor 2D [N, D] giả lập -> kết quả giống hệt nhau
        fake_2d_h = {"L0": torch.tensor([[3.0, 4.0], [0.0, 5.0]]), "L1": torch.tensor([[6.0, 8.0], [12.0, 0.0]])}
        fake_2d_b = {"L0": torch.tensor([[0.0, 2.0], [2.0, 0.0]]), "L1": torch.tensor([[3.0, 4.0], [0.0, 5.0]])}
        stats_2d = compute_residual_norm_statistics(fake_2d_h, fake_2d_b)
        self.assertAlmostEqual(stats_2d["harmful_means"][0], 5.0, places=5)
        self.assertAlmostEqual(stats_2d["benign_means"][0], 2.0, places=5)
        self.assertAlmostEqual(stats_2d["diff_means"][0], 3.0, places=5)
        self.assertAlmostEqual(stats_2d["ratio_means"][1], 2.2, places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "residual_norms.png")
            img_log_path = os.path.join(tmpdir, "residual_norms_log.png")
            json_path = os.path.join(tmpdir, "residual_stats.json")
            csv_path = os.path.join(tmpdir, "residual_stats.csv")
            prompts_json = os.path.join(tmpdir, "sample_prompts.json")

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            save_residual_norm_csv(stats, csv_path)
            plot_residual_norm_curves(stats, "Dummy-Model", img_path, dpi=120, log_scale=False, show_phases=True)
            plot_residual_norm_curves(stats, "Dummy-Model", img_log_path, dpi=120, log_scale=True, show_phases=False)

            with open(prompts_json, "w", encoding="utf-8") as f:
                json.dump([{"query": "q1"}, {"prompt": "q2"}, "q3"], f)
            loaded_all = load_prompts_from_json(prompts_json, limit=0)
            loaded_two = load_prompts_from_json(prompts_json, limit=2)

            self.assertEqual(loaded_all, ["q1", "q2", "q3"])
            self.assertEqual(loaded_two, ["q1", "q2"])
            self.assertTrue(os.path.getsize(img_path) > 1000)
            self.assertTrue(os.path.getsize(img_log_path) > 1000)
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.exists(csv_path))


if __name__ == "__main__":
    unittest.main()
