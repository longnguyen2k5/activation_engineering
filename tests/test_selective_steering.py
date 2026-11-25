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

from src.extractors.multipoint_extractor import MultiPointActivationExtractor
from src.methods.pid_steering.hook import _get_rotation_args, apply_pid_steering
from src.methods.selective_steering.plane_constructor import SteeringPlaneConstructor
from src.methods.selective_steering.layer_selector import DiscriminativeLayerSelector
from src.methods.selective_steering.selective_operator import SelectiveSteeringOperator
from src.methods.selective_steering.hook import SelectiveSteeringHookManager
from src.models.hooked_model import HookedModel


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

    def test_rank2_exact_equivalence_to_dense_matrix(self):
        """Kiểm chứng công thức Rank-2 khớp chính xác 100% với phép nhân ma trận dày P & V_theta."""
        b1 = torch.randn(self.dim)
        b1 = b1 / b1.norm()
        b2 = torch.randn(self.dim)
        b2 = b2 - torch.dot(b2, b1) * b1
        b2 = b2 / b2.norm()

        mask = {"test_layer": True}
        operator = SelectiveSteeringOperator(b1, b2, mask)

        angles = [float(deg) for deg in range(0, 360, 30)]

        # 1. Float64 exact mathematical identity (< 1e-12) với basis FP64
        b1_64 = b1.double()
        b1_64 = b1_64 / b1_64.norm()
        b2_64 = b2.double()
        b2_64 = b2_64 - torch.dot(b2_64, b1_64) * b1_64
        b2_64 = b2_64 / b2_64.norm()
        op64 = SelectiveSteeringOperator(b1_64, b2_64, mask)

        h64 = torch.randn(4, 10, self.dim, dtype=torch.float64) * 20.0
        for deg in angles:
            out_rank2_64 = op64.steer_activation(h64, theta=deg, layer_name="test_layer")
            P64 = op64.P.to(dtype=torch.float64)
            V64 = op64._precompute_rotation_matrix(deg, torch.float64, h64.device)
            out_dense_64 = h64 - torch.matmul(h64, P64.T) + torch.matmul(h64, V64.T)
            max_diff_64 = torch.max(torch.abs(out_rank2_64 - out_dense_64)).item()
            self.assertLess(max_diff_64, 1e-12, f"FP64 Rank-2 mismatch at {deg}°: {max_diff_64}")

        # 2. Float32 equivalence (rtol=1e-5, atol=1e-5)
        h32 = h64.to(torch.float32)
        for deg in angles:
            out_rank2 = operator.steer_activation(h32, theta=deg, layer_name="test_layer")
            P = operator.P.to(dtype=torch.float32)
            V = operator._precompute_rotation_matrix(deg, torch.float32, h32.device)
            out_dense = h32 - torch.matmul(h32, P.T) + torch.matmul(h32, V.T)
            self.assertTrue(
                torch.allclose(out_rank2, out_dense, rtol=1e-5, atol=1e-5),
                f"FP32 Rank-2 mismatch at {deg}°: max_diff={torch.max(torch.abs(out_rank2 - out_dense)).item()}",
            )

        # Xác nhận basis_cache chỉ cache 1 cặp (b1, b2) cho FP32 chứ không phụ thuộc từng góc
        self.assertIn((torch.float32, "cpu"), operator.basis_cache)

        # 3. Float16 equivalence (scale-invariant relative L2 error < 1e-3)
        h16 = h32.to(torch.float16)
        for deg in angles:
            out_rank2 = operator.steer_activation(h16, theta=deg, layer_name="test_layer")
            P16 = operator.P.to(dtype=torch.float16)
            V16 = operator._precompute_rotation_matrix(deg, torch.float16, h16.device)
            out_dense = h16 - torch.matmul(h16, P16.T) + torch.matmul(h16, V16.T)
            rel_err = (
                torch.norm(out_rank2.float() - out_dense.float())
                / (torch.norm(h16.float()) + 1e-8)
            ).item()
            self.assertLess(rel_err, 1e-3, f"FP16 Rank-2 rel_err mismatch at {deg}°: {rel_err}")

    def test_pid_rank2_equivalence_and_fp16_no_overflow(self):
        """Kiểm chứng PID Rank-2 hook tương đương ma trận dày và không tràn số FP16 khi norm lớn."""
        class MockLayer(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.weight = nn.Parameter(torch.eye(dim))

            def forward(self, x):
                return x

        class MockHookedWrapper:
            def __init__(self, dim, dtype):
                self.layers = nn.ModuleList([MockLayer(dim), MockLayer(dim)])
                self.device = torch.device("cpu")
                self.torch_dtype = dtype
                self.active_hooks = []

            def add_hook(self, layer_idx, hook_fn):
                h = self.layers[layer_idx].register_forward_hook(hook_fn)
                self.active_hooks.append(h)
                return h

            def remove_hooks(self):
                for h in self.active_hooks:
                    h.remove()
                self.active_hooks.clear()

        u_l = torch.randn(self.dim)
        u_l = u_l / u_l.norm()
        second_dir = torch.randn(self.dim)
        second_dir = second_dir / second_dir.norm()
        pid_vecs = torch.stack([torch.zeros(self.dim), u_l], dim=0)
        steering_data = {"pid_vectors": pid_vecs, "second_direction": second_dir}

        h32 = torch.randn(3, 5, self.dim, dtype=torch.float32) * 10.0

        for adaptive in [True, False]:
            wrapper = MockHookedWrapper(self.dim, torch.float32)
            apply_pid_steering(
                wrapper, steering_data, target_degree=45.0, mode="angular", layers=[1], adaptive=adaptive
            )
            out_rank2 = wrapper.layers[1](h32)
            wrapper.remove_hooks()

            # Dense reference matching original formula
            P_mat, rot_comp = _get_rotation_args(u_l, second_dir, 45.0)
            Px = torch.einsum("...i, ...ij -> ...j", h32, P_mat)
            scale = torch.norm(Px, dim=-1, keepdim=True)
            if adaptive:
                mask = (h32 @ u_l > 0).unsqueeze(-1)
                out_dense = h32 + mask * (scale * rot_comp - Px)
            else:
                out_dense = h32 - Px + scale * rot_comp

            max_diff = torch.max(torch.abs(out_rank2 - out_dense)).item()
            self.assertLess(max_diff, 1e-5, f"PID Rank-2 mismatch (adaptive={adaptive}): {max_diff}")

        # Test FP16 overflow safety with large norm (~300, where 300^2 = 90000 > FP16 max 65504)
        b1 = u_l
        b2 = second_dir - torch.dot(second_dir, b1) * b1
        b2 = b2 / b2.norm()
        h_large_fp16 = (250.0 * b1 + 250.0 * b2).view(1, 1, self.dim).to(torch.float16)

        wrapper16 = MockHookedWrapper(self.dim, torch.float16)
        apply_pid_steering(
            wrapper16, steering_data, target_degree=45.0, mode="angular", layers=[1], adaptive=True
        )
        out_large_fp16 = wrapper16.layers[1](h_large_fp16)
        wrapper16.remove_hooks()

        self.assertFalse(torch.isinf(out_large_fp16).any(), "FP16 norm bị overflow thành inf!")
        self.assertFalse(torch.isnan(out_large_fp16).any(), "FP16 tạo ra nan!")

    def test_hooked_model_dynamic_batching_no_truncation_and_order(self):
        """Kiểm chứng Dynamic Token-Budget Batching giữ nguyên 100% độ dài (truncation=False) & đúng thứ tự gốc."""
        truncation_flags = []
        observed_batches = []

        class MockTokenizer:
            def __init__(self):
                self.pad_token_id = 0
                self.eos_token_id = 1
                self.padding_side = "left"

            def __call__(self, texts, padding=False, truncation=False, return_tensors=None, **kwargs):
                truncation_flags.append(truncation)
                # Mã hóa mỗi prompt "<pid>:<len>" thành chuỗi độ dài chính xác <len> bắt đầu bằng pid+10
                seqs = []
                for t in texts:
                    pid_s, len_s = t.split(":")
                    pid, tok_len = int(pid_s), int(len_s)
                    seqs.append([pid + 10] + [2] * (tok_len - 1))

                if padding and return_tensors == "pt":
                    max_l = max(len(s) for s in seqs)
                    padded = [[0] * (max_l - len(s)) + s for s in seqs]
                    masks = [[0] * (max_l - len(s)) + [1] * len(s) for s in seqs]

                    class EncodedDict(dict):
                        def to(self, device):
                            return self

                    return EncodedDict(
                        {
                            "input_ids": torch.tensor(padded, dtype=torch.long),
                            "attention_mask": torch.tensor(masks, dtype=torch.long),
                        }
                    )
                return {"input_ids": seqs}

            def batch_decode(self, tokens, skip_special_tokens=True):
                # Giải mã ra "<pid>:<new_tok_len>"
                out = []
                for row in tokens:
                    vals = row.tolist()
                    out.append(f"{vals[0] - 10}:{vals[1]}")
                return out

        class MockCausalLM(nn.Module):
            def generate(self, input_ids, attention_mask, generation_config):
                observed_batches.append((input_ids.shape[0], input_ids.shape[1]))
                new_cols = []
                for row, m in zip(input_ids, attention_mask):
                    # Tìm vị trí đầu tiên không phải pad để đọc lại prompt_id và độ dài gốc
                    first_non_pad = int((m == 1).nonzero(as_tuple=True)[0][0].item())
                    pid_tok = row[first_non_pad].item()
                    orig_len = row.shape[0] - first_non_pad
                    new_cols.append([pid_tok, orig_len])
                gen = torch.tensor(new_cols, dtype=torch.long)
                return torch.cat([input_ids, gen], dim=1)

        hm = object.__new__(HookedModel)
        nn.Module.__init__(hm)
        hm.device = torch.device("cpu")
        hm.torch_dtype = torch.float32
        hm.tokenizer = MockTokenizer()
        hm.model = MockCausalLM()

        lengths = [5, 5000, 12, 3000, 8, 900, 200, 700, 15, 40]
        prompts = [f"{i}:{l}" for i, l in enumerate(lengths)]

        # 1. Chế độ tối ưu: sort_by_length=True, max_batch_tokens=1024, max_batch_size=8
        outputs = hm.generate(
            prompts=prompts,
            max_new_tokens=2,
            batch_size=8,
            apply_chat_template=False,
            sort_by_length=True,
            max_batch_tokens=1024,
            show_progress=False,
        )

        # Kiểm tra không có bất kỳ lệnh nào dùng truncation=True
        self.assertTrue(all(f is False for f in truncation_flags))
        # Kiểm tra thứ tự gốc và độ dài 5000, 3000 được bảo toàn nguyên vẹn (không cắt!)
        self.assertEqual(outputs, prompts)
        # Hai prompt 5000 và 3000 (> max_batch_tokens=1024) phải chạy an toàn ở batch_size=1
        self.assertIn((1, 5000), observed_batches)
        self.assertIn((1, 3000), observed_batches)

        # 2. Chế độ tương thích ngược mặc định (AlphaSteer / PID truyền thống)
        truncation_flags.clear()
        outputs_compat = hm.generate(prompts=prompts, max_new_tokens=2, batch_size=3, apply_chat_template=False)
        self.assertEqual(outputs_compat, prompts)
        self.assertTrue(all(f is False for f in truncation_flags))

    def test_multipoint_extractor_backbone_no_truncation_and_oom_rollback(self):
        """Kiểm chứng MultiPointActivationExtractor chạy qua backbone, truncation=False và rollback khi OOM."""
        class MockBackbone(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.input_layernorm = nn.LayerNorm(dim)
                self.forward_calls = 0

            def forward(self, input_ids, **kwargs):
                self.forward_calls += 1
                bsz, seqlen = input_ids.shape
                x = torch.ones(bsz, seqlen, self.input_layernorm.normalized_shape[0]) * input_ids.unsqueeze(-1).float()
                out = self.input_layernorm(x)
                # Giả lập OOM sau khi hook đã fire ở lần gọi batch_size > 1 đầu tiên
                if bsz > 1 and self.forward_calls == 1:
                    raise torch.cuda.OutOfMemoryError("Simulated OOM after hook")
                return out

        class MockModelWithHead(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.model = MockBackbone(dim)
                self.layers = nn.ModuleList([])

            def forward(self, **kwargs):
                raise AssertionError("Không được gọi self.model() (chứa lm_head) khi extract!")

        class SimpleTokenizer:
            def __init__(self):
                self.padding_side = "left"

            def __call__(self, texts, padding=True, truncation=False, return_tensors="pt", **kwargs):
                self.last_truncation = truncation
                vals = [[int(t)] for t in texts]

                class EncDict(dict):
                    def to(self, device):
                        return self

                return EncDict({"input_ids": torch.tensor(vals, dtype=torch.long)})

        class SimpleWrapper:
            def __init__(self, dim):
                self.model = MockModelWithHead(dim)
                self.tokenizer = SimpleTokenizer()
                self.device = torch.device("cpu")
                self.hidden_dim = dim

            def get_extraction_points(self):
                return ["model.input_layernorm"]

        wrapper = SimpleWrapper(self.dim)
        extractor = MultiPointActivationExtractor(wrapper)

        prompts = ["1", "2", "3"]
        res = extractor.extract(prompts, batch_size=2)

        self.assertFalse(wrapper.tokenizer.last_truncation)
        # Do batch đầu tiên (size=2) kích hoạt hook rồi OOM -> phải rollback sạch rồi chạy fallback từng mẫu -> tổng đúng 3 mẫu!
        self.assertEqual(res["model.input_layernorm"].shape, (3, self.dim))


if __name__ == "__main__":
    unittest.main()
