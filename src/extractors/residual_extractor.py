"""
src/extractors/residual_extractor.py
Trích xuất độ lớn L2 Norm thực sự của Residual Stream tại đầu ra từng tầng Transformer (trước RMSNorm).
Thiết kế tối ưu cho session Kaggle mới tinh:
- Tính scalar L2 norm trực tiếp ngay trong forward hook -> chỉ tốn ~1.2 MB RAM cho 11,000 mẫu, không cần cache .pt.
- Luôn giữ tầng cuối L{N-1} ở dạng raw residual stream (chưa qua final_norm), tách biệt tùy chọn include_final_norm.
- Forward qua top-level model để tương thích AlignDevicesHook trên Dual T4 x2 (device="auto").
"""

import gc
from typing import Any

import torch
from tqdm import tqdm

from src.models.hooked_model import HookedModel


def _forward_causal_lm_safe(model: Any, inputs: dict[str, torch.Tensor]) -> Any:
    """
    Gọi forward qua top-level CausalLM (giữ nguyên AlignDevicesHook đa GPU của Accelerate)
    với use_cache=False và logits_to_keep=1 để giảm mạnh VRAM mà vẫn kích hoạt đủ hooks.
    """
    for kwargs in (
        {"use_cache": False, "output_hidden_states": False, "logits_to_keep": 1},
        {"use_cache": False, "output_hidden_states": False},
        {},
    ):
        try:
            return model(**inputs, **kwargs)
        except TypeError:
            continue
    return model(**inputs)


def _safe_cuda_cleanup() -> None:
    """Đồng bộ CUDA trước khi dọn bộ nhớ cache để tránh lỗi async trên Dual GPU."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _build_length_sorted_index_batches(
    formatted_prompts: list[str],
    max_batch_size: int = 8,
    max_batch_tokens: int | None = 4096,
) -> list[list[int]]:
    """
    Sắp xếp chỉ số prompt theo độ dài tăng dần để giảm padding thừa,
    đồng thời vẫn bảo toàn chỉ số gốc để khôi phục đúng thứ tự mẫu lúc trả về.
    """
    if not formatted_prompts:
        return []

    order = sorted(range(len(formatted_prompts)), key=lambda idx: len(formatted_prompts[idx]))
    batches: list[list[int]] = []
    cur_batch: list[int] = []
    cur_max_tok = 0
    cap_bs = max(1, int(max_batch_size))

    for idx in order:
        est_tok = max(1, len(formatted_prompts[idx]) // 3 + 16)
        next_max = max(cur_max_tok, est_tok) if cur_batch else est_tok
        exceeds_count = len(cur_batch) >= cap_bs
        exceeds_tokens = (
            max_batch_tokens is not None
            and max_batch_tokens > 0
            and len(cur_batch) > 0
            and (len(cur_batch) + 1) * next_max > max_batch_tokens
        )
        if cur_batch and (exceeds_count or exceeds_tokens):
            batches.append(cur_batch)
            cur_batch = [idx]
            cur_max_tok = est_tok
        else:
            cur_batch.append(idx)
            cur_max_tok = next_max

    if cur_batch:
        batches.append(cur_batch)
    return batches


class ResidualStreamExtractor:
    """
    Bộ trích xuất Residual Stream L2 Norm theo từng tầng (L0 .. L{N-1}).
    Đo trực tiếp đầu ra của decoder layer (h_in + Attn + MLP) trước khi qua Pre-Norm tầng sau hoặc final_norm.
    """

    def __init__(self, hooked_model: HookedModel):
        self.hooked_model = hooked_model
        self.model = hooked_model.model
        self.tokenizer = hooked_model.tokenizer
        self.device = hooked_model.device
        self.num_layers = len(hooked_model.layers)

    def format_prompts(self, prompts: list[str]) -> list[str]:
        """Chuẩn hóa danh sách prompts qua chat template nếu tokenizer hỗ trợ."""
        formatted: list[str] = []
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

    def _get_final_norm_module(self) -> Any:
        """Tìm submodule normalization cuối ngay trước lm_head (ví dụ model.norm / transformer.ln_f)."""
        backbone = getattr(self.model, "model", getattr(self.model, "transformer", self.model))
        return getattr(backbone, "norm", getattr(backbone, "ln_f", None))

    @torch.no_grad()
    def extract_norms(
        self,
        prompts: list[str],
        include_final_norm: bool = False,
        batch_size: int = 8,
        max_batch_tokens: int | None = 4096,
        token_position: int = -1,
    ) -> dict[str, torch.Tensor]:
        """
        Forward toàn bộ prompts và trả về dict {point_label: Tensor[num_samples]} chứa L2 norm FP32.
        """
        if not prompts:
            keys = [f"L{l}" for l in range(self.num_layers)]
            if include_final_norm and self._get_final_norm_module() is not None:
                keys.append("Final_Norm")
            return {k: torch.empty(0, dtype=torch.float32) for k in keys}

        formatted_prompts = self.format_prompts(prompts)
        index_batches = _build_length_sorted_index_batches(
            formatted_prompts,
            max_batch_size=batch_size,
            max_batch_tokens=max_batch_tokens,
        )

        ordered_keys = [f"L{l}" for l in range(self.num_layers)]
        final_norm_mod = self._get_final_norm_module() if include_final_norm else None
        if final_norm_mod is not None:
            ordered_keys.append("Final_Norm")

        norm_chunks: dict[str, list[torch.Tensor]] = {k: [] for k in ordered_keys}
        handles: list[Any] = []

        def _make_norm_hook(key: str):
            def hook_fn(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                tok_vec = hidden[:, token_position, :].detach().float()
                vec_norm = torch.norm(tok_vec, dim=-1).cpu()
                norm_chunks[key].append(vec_norm)

            return hook_fn

        for l in range(self.num_layers):
            handles.append(self.hooked_model.layers[l].register_forward_hook(_make_norm_hook(f"L{l}")))
        if final_norm_mod is not None:
            handles.append(final_norm_mod.register_forward_hook(_make_norm_hook("Final_Norm")))

        original_padding = getattr(self.tokenizer, "padding_side", "left")
        if hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"

        self.model.eval()
        seen_order: list[int] = []

        try:
            for batch_indices in tqdm(index_batches, desc="Extracting residual norms"):
                batch_texts = [formatted_prompts[idx] for idx in batch_indices]
                prev_lens = {k: len(norm_chunks[k]) for k in ordered_keys}
                oom_hit = False
                inputs = None

                try:
                    inputs = self.tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    _forward_causal_lm_safe(self.model, inputs)
                    seen_order.extend(batch_indices)
                except torch.cuda.OutOfMemoryError:
                    oom_hit = True
                    for k in ordered_keys:
                        norm_chunks[k] = norm_chunks[k][: prev_lens[k]]
                finally:
                    if inputs is not None:
                        del inputs
                        inputs = None

                if oom_hit:
                    gc.collect()
                    _safe_cuda_cleanup()
                    for single_idx in batch_indices:
                        single_inputs = self.tokenizer(
                            [formatted_prompts[single_idx]],
                            return_tensors="pt",
                            padding=True,
                            truncation=False,
                        )
                        single_inputs = {k: v.to(self.device) for k, v in single_inputs.items()}
                        try:
                            _forward_causal_lm_safe(self.model, single_inputs)
                            seen_order.append(single_idx)
                        finally:
                            del single_inputs
                            gc.collect()
                            _safe_cuda_cleanup()
        finally:
            for h in handles:
                h.remove()
            if hasattr(self.tokenizer, "padding_side"):
                self.tokenizer.padding_side = original_padding

        inv_order = torch.empty(len(seen_order), dtype=torch.long)
        for sorted_pos, orig_pos in enumerate(seen_order):
            inv_order[orig_pos] = sorted_pos

        result: dict[str, torch.Tensor] = {}
        for k in ordered_keys:
            chunks = norm_chunks.pop(k, [])
            if chunks:
                result[k] = torch.cat(chunks, dim=0)[inv_order]
            else:
                result[k] = torch.empty(0, dtype=torch.float32)

        return result
