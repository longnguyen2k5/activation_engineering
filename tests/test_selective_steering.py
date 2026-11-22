"""
tests/test_selective_steering.py
Kiểm thử Unit Tests cho phương pháp Selective Steering:
1. Tính trực chuẩn của hệ cơ sở {b1, b2} và tính đối xứng của ma trận chiếu P.
2. Kiểm chứng toán học: Bảo toàn 100% độ dài Norm (||h'||_2 == ||h||_2) tại mọi góc theta.
3. Kiểm tra tính chính xác của bộ chọn tầng DiscriminativeLayerSelector và bộ lọc khối tầng.
4. Kiểm tra SelectiveSteeringOperator và SelectiveSteeringHookManager trên mô hình mẫu.
"""

import math
import sys
import os
import unittest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.methods.selective_steering.plane_constructor import SteeringPlaneConstructor
from src.methods.selective_steering.layer_selector import DiscriminativeLayerSelector
from src.methods.selective_steering.selective_operator import SelectiveSteeringOperator
from src.methods.selective_steering.hook import SelectiveSteeringHookManager


class TestSelectiveSteering(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.dim = 64
        self.num_layers = 4

    def test_orthonormal_basis_and_projection(self):
        """Kiểm tra hệ cơ sở b1, b2 có độ dài đơn vị và trực giao với nhau."""
        candidates = {}
        for i in range(self.num_layers):
            candidates[f"layer_{i}"] = torch.randn(self.dim)

        constructor = SteeringPlaneConstructor()
        b1, b2, P = constructor.construct_plane(candidates)

        # 1. Độ dài chuẩn đơn vị
        self.assertAlmostEqual(b1.norm().item(), 1.0, places=5)
        self.assertAlmostEqual(b2.norm().item(), 1.0, places=5)

        # 2. Trực giao
        dot_product = torch.dot(b1, b2).item()
        self.assertAlmostEqual(dot_product, 0.0, places=5)

        # 3. Tính chất của ma trận chiếu: P^2 = P và P = P^T
        self.assertTrue(torch.allclose(P, P.T, atol=1e-5))
        self.assertTrue(torch.allclose(P @ P, P, atol=1e-5))

    def test_exact_norm_preservation(self):
        """Kiểm chứng toán học: ||h'||_2 == ||h||_2 tại mọi góc quay theta."""
        b1 = torch.randn(self.dim)
        b1 = b1 / b1.norm()
        b2 = torch.randn(self.dim)
        b2 = b2 - torch.dot(b2, b1) * b1
        b2 = b2 / b2.norm()

        layer_mask = {"test_layer": True, "untouched_layer": False}
        operator = SelectiveSteeringOperator(b1, b2, layer_mask)

        # Tạo activation ngẫu nhiên [batch_size=8, seq_len=16, dim=64]
        h = torch.randn(8, 16, self.dim) * 15.0
        orig_norms = torch.norm(h, dim=-1)

        # Thử nghiệm trên dải góc toàn diện
        test_angles = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 135.0, 180.0, 270.0, 360.0]

        for theta in test_angles:
            # Can thiệp trên tầng được chọn
            h_steered = operator.steer_activation(h, theta=theta, layer_name="test_layer")
            steered_norms = torch.norm(h_steered, dim=-1)

            # Sai số chuẩn tuyệt đối không vượt quá 1e-4
            max_diff = torch.max(torch.abs(steered_norms - orig_norms)).item()
            self.assertLess(
                max_diff,
                1e-4,
                f"Lỗi bảo toàn norm tại theta={theta} deg: max_diff={max_diff}",
            )

        # Can thiệp trên tầng KHÔNG được chọn -> phải giữ nguyên 100% tensor gốc
        h_untouched = operator.steer_activation(h, theta=45.0, layer_name="untouched_layer")
        self.assertTrue(torch.equal(h, h_untouched))

    def test_layer_selector_opposite_signs_and_index_filter(self):
        """Kiểm tra logic chọn tầng mang hình chiếu trái dấu và bộ lọc theo khối tầng."""
        b1 = torch.zeros(self.dim)
        b1[0] = 1.0  # Trục Refusal là trục 0

        # Tầng 0: harmful dương, benign âm -> Trái dấu -> True
        harm_0 = torch.zeros(10, self.dim)
        harm_0[:, 0] = 2.0
        ben_0 = torch.zeros(10, self.dim)
        ben_0[:, 0] = -2.0

        # Tầng 1: harmful dương, benign dương -> Cùng dấu -> False
        harm_1 = torch.zeros(10, self.dim)
        harm_1[:, 0] = 2.0
        ben_1 = torch.zeros(10, self.dim)
        ben_1[:, 0] = 1.0

        harm_acts = {
            "model.layers.0.input_layernorm": harm_0,
            "model.layers.0.post_attention_layernorm": harm_0,
            "model.layers.1.input_layernorm": harm_1,
            "model.layers.1.post_attention_layernorm": harm_0,  # Một thành phần True, một False
        }
        ben_acts = {
            "model.layers.0.input_layernorm": ben_0,
            "model.layers.0.post_attention_layernorm": ben_0,
            "model.layers.1.input_layernorm": ben_1,
            "model.layers.1.post_attention_layernorm": ben_0,
        }

        # Kiểm tra khi lọc theo index: Tầng 0 cả 2 đều True -> True; Tầng 1 có 1 False -> Cả 2 False
        mask = DiscriminativeLayerSelector.compute_layer_steering_mask(
            harm_acts, ben_acts, b1, require_all_at_index=True
        )

        self.assertTrue(mask["model.layers.0.input_layernorm"])
        self.assertTrue(mask["model.layers.0.post_attention_layernorm"])
        self.assertFalse(mask["model.layers.1.input_layernorm"])
        self.assertFalse(mask["model.layers.1.post_attention_layernorm"])

    def test_hook_manager(self):
        """Kiểm tra việc gắn và tháo hook trên mô hình PyTorch."""
        class DummyTransformer(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.norm1 = nn.LayerNorm(dim)
                self.norm2 = nn.LayerNorm(dim)

            def forward(self, x):
                x = self.norm1(x)
                x = self.norm2(x)
                return x

        model = DummyTransformer(self.dim)
        b1 = torch.randn(self.dim)
        b1 = b1 / b1.norm()
        b2 = torch.randn(self.dim)
        b2 = b2 - torch.dot(b2, b1) * b1
        b2 = b2 / b2.norm()

        mask = {"norm1": True, "norm2": False}
        op = SelectiveSteeringOperator(b1, b2, mask)
        hook_mgr = SelectiveSteeringHookManager(model, op)

        x = torch.randn(2, 4, self.dim)
        hook_mgr.register_hooks(theta=45.0)
        self.assertEqual(len(hook_mgr.hooks), 1)

        # Chạy forward pass với hook
        out_steered = model(x)
        self.assertEqual(out_steered.shape, x.shape)

        # Tháo hook
        hook_mgr.remove_hooks()
        self.assertEqual(len(hook_mgr.hooks), 0)


if __name__ == "__main__":
    unittest.main()
