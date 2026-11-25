"""
src/extractors/multipoint_extractor.py
Trích xuất Activation đa điểm (Multi-Point Activation Extraction) trên các tầng Transformer.
Kế thừa cơ chế từ SelectiveSteering:
- Cho phép gắn forward hooks vào các submodule trung gian (chẳng hạn như input_layernorm và post_attention_layernorm).
- Trích xuất biểu diễn ngữ cảnh của token cuối cùng tại từng điểm trích xuất.
- Hỗ trợ xử lý batch, chống tràn RAM/VRAM, và lưu/nạp file cache .pt.
"""

from collections import defaultdict
import os
from typing import Any
import torch
from torch import nn
from tqdm import tqdm

from src.models.hooked_model import HookedModel


class MultiPointActivationExtractor:
    """
    Bộ trích xuất kích hoạt đa điểm (Multi-Point Extractor) cho mô hình Transformer.
    """

    def __init__(self, hooked_model: HookedModel):
        self.hooked_model = hooked_model
        self.model = hooked_model.model
        self.tokenizer = hooked_model.tokenizer
        self.device = hooked_model.device
        self.hidden_dim = hooked_model.hidden_dim

        self.hooks: list[Any] = []
        self.captured_acts: dict[str, list[torch.Tensor]] = defaultdict(list)
        self.target_points: list[str] = []

    def format_prompts(self, prompts: list[str]) -> list[str]:
        """Chuẩn hóa danh sách prompts qua chat template nếu có."""
        formatted = []
        for text in prompts:
            if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
                chat_text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                formatted.append(chat_text)
            else:
                formatted.append(text)
        return formatted

    def register_extraction_hooks(self, point_names: list[str]) -> None:
        """
        Đăng ký forward hooks trên danh sách các submodule extraction points.
        """
        self.remove_hooks()
        self.target_points = point_names
        self.captured_acts.clear()

        # Tìm và đăng ký hook vào từng submodule
        module_dict = dict(self.model.named_modules())
        for name in point_names:
            if name in module_dict:
                mod = module_dict[name]

                def make_hook(p_name: str):
                    def hook_fn(module, input, output):
                        # Lấy tensor activation (nếu là tuple thì lấy phần tử đầu tiên)
                        act = output[0] if isinstance(output, tuple) else output
                        # Trích xuất activation của token cuối cùng (giữ nguyên dtype gốc để giảm 2x-4x RAM CPU): [batch_size, hidden_dim]
                        last_tok = act[:, -1, :].detach().cpu()
                        self.captured_acts[p_name].append(last_tok)
                    return hook_fn

                h = mod.register_forward_hook(make_hook(name))
                self.hooks.append(h)
            else:
                print(f"[CẢNH BÁO] Không tìm thấy submodule: '{name}'")

    def remove_hooks(self) -> None:
        """Tháo gỡ toàn bộ hook đã đăng ký."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    @torch.no_grad()
    def extract(
        self,
        prompts: list[str],
        point_names: list[str] | None = None,
        batch_size: int = 4,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Thực hiện forward pass qua backbone và gom kích hoạt tại tất cả extraction points.

        Returns:
            Dict[str, torch.Tensor]: Ánh xạ point_name -> Tensor [num_samples, hidden_dim].
        """
        points = point_names or self.hooked_model.get_extraction_points()
        self.register_extraction_hooks(points)

        formatted_prompts = self.format_prompts(prompts)
        self.captured_acts.clear()

        original_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        # Gọi trực tiếp backbone (bỏ qua lm_head 152k vocab, tiết kiệm 5-7GB VRAM mà vẫn kích hoạt đủ hooks)
        backbone = getattr(
            self.model, "model", getattr(self.model, "transformer", self.model)
        )
        self.model.eval()

        tok_kwargs: dict[str, Any] = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": truncation,
        }
        if truncation and max_length is not None:
            tok_kwargs["max_length"] = max_length

        try:
            for i in tqdm(range(0, len(formatted_prompts), batch_size), desc="Extracting multi-point activations"):
                batch_text = formatted_prompts[i : i + batch_size]
                prev_lens = {p: len(self.captured_acts[p]) for p in self.target_points}
                try:
                    inputs = self.tokenizer(batch_text, **tok_kwargs)
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Forward pass qua backbone để kích hoạt hooks
                    _ = backbone(**inputs)
                except torch.cuda.OutOfMemoryError:
                    # Rollback phần batch dở để tránh ghi trùng lặp, giải phóng VRAM rồi fallback batch_size=1
                    for p in self.target_points:
                        self.captured_acts[p] = self.captured_acts[p][: prev_lens[p]]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    for single_text in batch_text:
                        single_inputs = self.tokenizer([single_text], **tok_kwargs)
                        single_inputs = {k: v.to(self.device) for k, v in single_inputs.items()}
                        _ = backbone(**single_inputs)
                        del single_inputs
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

        finally:
            self.remove_hooks()
            self.tokenizer.padding_side = original_padding

        # Ghép nối các tensor theo chiều batch (sample) và giải phóng từng tầng để tránh nhân đôi RAM CPU
        result: dict[str, torch.Tensor] = {}
        for p_name in self.target_points:
            chunks = self.captured_acts.pop(p_name, None)
            if chunks:
                result[p_name] = torch.cat(chunks, dim=0)

        return result

    @staticmethod
    def save_activations(acts_dict: dict[str, torch.Tensor], save_path: str) -> None:
        """Lưu dictionary kích hoạt vào file .pt."""
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(acts_dict, save_path)
        print(f"[LƯU THÀNH CÔNG] Đã lưu kích hoạt đa điểm tại: {save_path}")

    @staticmethod
    def load_activations(load_path: str) -> dict[str, torch.Tensor]:
        """Nạp dictionary kích hoạt từ file .pt."""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Không tìm thấy file: {load_path}")
        return torch.load(load_path, map_location="cpu", weights_only=False)
