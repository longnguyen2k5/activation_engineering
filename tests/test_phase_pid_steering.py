"""
tests/test_phase_pid_steering.py
Unit test offline (CPU) cho module độc lập Phase-Aware PID Steering (L1..L22).
"""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.methods.phase_pid_steering import (
    PHASE_PID_STEERING_LAYERS,
    apply_phase_pid_steering,
    calibrate_second_direction_sign,
    compute_pca_second_basis,
    compute_pid_vectors_causal,
    compute_pid_vectors_fast,
    get_phase_pid_steering_layers,
    parse_phase_pid_layers,
)


class _DummyTokenizer:
    def __init__(self):
        self.padding_side = "left"

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=False):
        max_len = max(len(t) for t in texts)
        ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        for idx, t in enumerate(texts):
            vals = torch.tensor([(ord(c) % 23) + 1 for c in t], dtype=torch.long)
            ids[idx, max_len - len(t) :] = vals
        return {"input_ids": ids}


class _DummyTransformer(torch.nn.Module):
    def __init__(self, num_layers=28, dim=16):
        super().__init__()
        self.emb = torch.nn.Embedding(30, dim)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(num_layers)])

    def forward(self, input_ids, use_cache=False, output_hidden_states=False):
        del use_cache, output_hidden_states
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class _DummyHookedModel:
    def __init__(self, num_layers=28, dim=16, model_name="Qwen/Qwen2.5-7B-Instruct"):
        self.model = _DummyTransformer(num_layers=num_layers, dim=dim)
        self.layers = self.model.layers
        self.tokenizer = _DummyTokenizer()
        self.device = torch.device("cpu")
        self.torch_dtype = torch.float32
        self.hidden_dim = dim
        self.model_name = model_name
        self._handles = []
        self.hooked_layers = []

    def add_hook(self, layer_idx, hook_fn):
        self.hooked_layers.append(layer_idx)
        self._handles.append(self.layers[layer_idx].register_forward_hook(hook_fn))

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.hooked_layers.clear()


class TestPhasePIDSteering(unittest.TestCase):
    def test_layer_parsing_and_defaults(self):
        self.assertEqual(PHASE_PID_STEERING_LAYERS["qwen2.5"], list(range(1, 23)))
        self.assertEqual(get_phase_pid_steering_layers("Qwen/Qwen2.5-7B-Instruct", 28), list(range(1, 23)))
        self.assertEqual(parse_phase_pid_layers("default", "Qwen/Qwen2.5-7B-Instruct", 28), list(range(1, 23)))
        self.assertEqual(parse_phase_pid_layers("1-22", "Qwen/Qwen2.5-7B-Instruct", 28), list(range(1, 23)))
        self.assertEqual(parse_phase_pid_layers("5-22", "Qwen/Qwen2.5-7B-Instruct", 28), list(range(5, 23)))
        self.assertEqual(parse_phase_pid_layers("1-3,5,10-12", "Qwen/Qwen2.5-7B-Instruct", 28), [1, 2, 3, 5, 10, 11, 12])

        with self.assertRaises(ValueError):
            parse_phase_pid_layers("1-28", "Qwen/Qwen2.5-7B-Instruct", 28)
        with self.assertRaises(ValueError):
            parse_phase_pid_layers("22-5", "Qwen/Qwen2.5-7B-Instruct", 28)

    def test_fast_pid_truncation_and_zero_outside_range(self):
        torch.manual_seed(42)
        N, L, D = 20, 28, 32
        H_b = torch.randn(N, L, D)
        H_h = torch.randn(N, L, D) + 0.5

        # Tiêm nhiễu lớn vào các tầng cuối 23..27 để kiểm chứng second_direction không bị ảnh hưởng
        H_h_noisy = H_h.clone()
        H_h_noisy[:, 23:, :] += 50.0

        res_clean = compute_pid_vectors_fast(H_h, H_b, target_layers=list(range(1, 23)))
        res_noisy = compute_pid_vectors_fast(H_h_noisy, H_b, target_layers=list(range(1, 23)))

        self.assertEqual(res_clean["target_layers"], list(range(1, 23)))
        # Tầng 0 và tầng 23..27 phải bằng 0 tuyệt đối
        self.assertTrue(torch.all(res_clean["pid_vectors"][0] == 0))
        self.assertTrue(torch.all(res_clean["pid_vectors"][23:] == 0))
        self.assertTrue(torch.all(res_clean["first_direction"][23:] == 0))

        # PCA second_direction chỉ tính trên L1..L22 nên phải bất biến trước nhiễu ở L23..L27
        cos_sec = abs(float(torch.dot(res_clean["second_direction"], res_noisy["second_direction"])))
        self.assertAlmostEqual(cos_sec, 1.0, places=5)

        # Kiểm chứng tầng mở đầu l=5 có der_comp == 0 -> u[5] == (kp + ki) * r[5]
        kp, ki, kd = 0.9, 0.01, 0.01
        res_5_22 = compute_pid_vectors_fast(H_h, H_b, kp=kp, ki=ki, kd=kd, target_layers=list(range(5, 23)))
        expected_u5 = (kp + ki) * res_5_22["raw_refusal"][5]
        self.assertTrue(torch.allclose(res_5_22["pid_vectors"][5], expected_u5, atol=1e-5))
        self.assertTrue(torch.all(res_5_22["pid_vectors"][:5] == 0))
        self.assertTrue(torch.all(res_5_22["pid_vectors"][23:] == 0))

    def test_causal_pid_truncation_and_starting_derivative(self):
        torch.manual_seed(7)
        L, D = 28, 16
        hooked = _DummyHookedModel(num_layers=L, dim=D)
        harmful_embeds = torch.randn(6, L, D)
        benign_prompts = ["hello world", "explain gravity", "how to cook rice", "good morning"]

        kp, ki, kd = 0.9, 0.01, 0.01
        res = compute_pid_vectors_causal(
            hooked_model=hooked,
            harmful_embeds=harmful_embeds,
            benign_prompts=benign_prompts,
            kp=kp,
            ki=ki,
            kd=kd,
            target_layers=list(range(5, 23)),
            batch_size=2,
            device="cpu",
        )

        self.assertEqual(res["target_layers"], list(range(5, 23)))
        self.assertTrue(torch.all(res["pid_vectors"][:5] == 0))
        self.assertTrue(torch.all(res["pid_vectors"][23:] == 0))
        self.assertTrue(torch.all(res["errors"][:5] == 0))
        self.assertTrue(torch.all(res["errors"][23:] == 0))

        # Tại tầng mở đầu l=5: int_comp = errors[5], der_comp = 0 -> u[5] == (kp + ki) * errors[5]
        expected_u5 = (kp + ki) * res["errors"][5]
        self.assertTrue(torch.allclose(res["pid_vectors"][5], expected_u5, atol=1e-5))

        # Kiểm chứng second_direction khớp PCA của first_dir[5:23] (cùng phương, không phụ thuộc dấu ±)
        ref_sec = compute_pca_second_basis(res["first_direction"][5:23])
        self.assertAlmostEqual(abs(float(torch.dot(res["second_direction"], ref_sec))), 1.0, places=5)
        self.assertIn("sign_calibration", res)
        self.assertTrue(res["sign_calibration"]["calibrated"])

    def test_sign_calibration_resolves_pca_flip(self):
        torch.manual_seed(99)
        L, D = 28, 16
        hooked = _DummyHookedModel(num_layers=L, dim=D)
        benign_prompts = ["hello world", "explain gravity", "how to cook rice", "good morning"]
        harmful_prompts = ["zzzzzz", "zzzzzzz", "zzzzzzzz", "zzzzzzzzz"]

        # Tạo harmful_embeds từ chính hướng phân biệt của harmful_prompts để c1 > 0 giống LLM thật
        harmful_toks = hooked.tokenizer(harmful_prompts)["input_ids"]
        with torch.no_grad():
            acts_per_layer = []
            h = hooked.model.emb(harmful_toks)
            for layer in hooked.model.layers:
                h = layer(h)
                acts_per_layer.append(h[:, -1, :])
            harmful_embeds = torch.stack(acts_per_layer, dim=1)  # [N, L, D]

        res = compute_pid_vectors_causal(
            hooked_model=hooked,
            harmful_embeds=harmful_embeds,
            benign_prompts=benign_prompts,
            target_layers=list(range(1, 23)),
            batch_size=2,
            device="cpu",
            calibrate_sign=False,
        )

        mu_harmful = harmful_embeds.mean(dim=0)
        mu_harmful = mu_harmful / (torch.norm(mu_harmful, dim=-1, keepdim=True) + 1e-8)
        sec_raw = res["second_direction"]

        # Khởi tạo từ cả +sec_raw lẫn -sec_raw đều phải hội tụ về CÙNG MỘT DẤU duy nhất!
        cal_pos, info_pos = calibrate_second_direction_sign(
            hooked_model=hooked,
            pid_vectors=res["pid_vectors"],
            first_dir=res["first_direction"],
            second_dir=sec_raw,
            layers_to_steer=res["target_layers"],
            mu_harmful=mu_harmful,
            harmful_probe_prompts=harmful_prompts,
            benign_probe_prompts=benign_prompts,
            probe_degree=30.0,
            batch_size=2,
        )
        cal_neg, info_neg = calibrate_second_direction_sign(
            hooked_model=hooked,
            pid_vectors=res["pid_vectors"],
            first_dir=res["first_direction"],
            second_dir=-sec_raw,
            layers_to_steer=res["target_layers"],
            mu_harmful=mu_harmful,
            harmful_probe_prompts=harmful_prompts,
            benign_probe_prompts=benign_prompts,
            probe_degree=30.0,
            batch_size=2,
        )

        self.assertTrue(info_pos["calibrated"])
        self.assertTrue(info_neg["calibrated"])
        # Một bên giữ dấu, bên còn lại phải tự động lật dấu -> 2 vector kết quả trùng khít (dot ~ +1.0)
        self.assertNotEqual(info_pos["flipped"], info_neg["flipped"])
        self.assertGreater(float(torch.dot(cal_pos, cal_neg)), 0.9999)

    def test_hook_registers_only_on_target_layers(self):
        torch.manual_seed(11)
        L, D = 28, 16
        hooked = _DummyHookedModel(num_layers=L, dim=D)
        H_b = torch.randn(10, L, D)
        H_h = torch.randn(10, L, D) + 0.5
        steering_data = compute_pid_vectors_fast(H_h, H_b, target_layers=list(range(1, 23)))

        # Mặc định dùng metadata target_layers -> chỉ gắn hook đúng L1..L22
        reg_layers = apply_phase_pid_steering(
            hooked_model=hooked,
            steering_data=steering_data,
            target_degree=15.0,
            mode="angular",
        )
        self.assertEqual(reg_layers, list(range(1, 23)))
        self.assertEqual(hooked.hooked_layers, list(range(1, 23)))
        self.assertNotIn(0, hooked.hooked_layers)
        for tail_l in range(23, 28):
            self.assertNotIn(tail_l, hooked.hooked_layers)

        # Forward kiểm chứng hook chạy mượt không lỗi shape/dtype
        inputs = hooked.tokenizer(["test prompt one", "another test"])
        with torch.no_grad():
            out = hooked.model(inputs["input_ids"])
        self.assertEqual(out.shape[-1], D)

        # Góc 0 độ -> không gắn hook nào
        hooked.remove_hooks()
        reg_zero = apply_phase_pid_steering(
            hooked_model=hooked,
            steering_data=steering_data,
            target_degree=0.0,
            mode="angular",
        )
        self.assertEqual(reg_zero, [])
        self.assertEqual(hooked.hooked_layers, [])

        # Override tập con layers=5..20 -> chỉ gắn 5..20
        reg_sub = apply_phase_pid_steering(
            hooked_model=hooked,
            steering_data=steering_data,
            target_degree=30.0,
            mode="angular",
            layers=list(range(5, 21)),
            recompute_pca_for_layers=True,
        )
        self.assertEqual(reg_sub, list(range(5, 21)))
        self.assertEqual(hooked.hooked_layers, list(range(5, 21)))


if __name__ == "__main__":
    unittest.main()
