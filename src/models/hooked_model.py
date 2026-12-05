from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


class HookedModel(nn.Module):
    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cuda",
        dtype: str = "float16",
        cache_dir: str | None = None,
        model_name_or_path: str | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name or model_name_or_path
        if not self.model_name:
            raise ValueError("Cần cung cấp model_name hoặc model_name_or_path")

        # Hỗ trợ device="auto" (multi-GPU như 2x T4 trên Kaggle)
        if device == "auto" and torch.cuda.is_available():
            self.device_map = "auto"
            self.device = torch.device("cuda:0")
        elif device.startswith("cuda") and torch.cuda.is_available():
            self.device_map = device
            self.device = torch.device(device)
        else:
            self.device_map = None
            self.device = torch.device("cpu")

        self.torch_dtype = (
            torch.bfloat16
            if dtype == "bfloat16"
            else (torch.float16 if dtype == "float16" else torch.float32)
        )
        # 1. Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, cache_dir=cache_dir, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        # Model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if self.device_map is None:
            self.model = self.model.to(self.device)
        self.model.eval()

        self.layers = self._detect_transformer_layers()

        self.hidden_dim = self.model.config.hidden_size
        self.active_hooks: list[RemovableHandle] = []

    def _detect_transformer_layers(self) -> nn.ModuleList:
        """
        Hàm phản chiếu (Introspection): Tự động định vị danh sách decoder layers
        bất kể kiến trúc mô hình là gì.
        """
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            # Llama-3, Qwen-2.5, Gemma-2, Mistral, DeepSeek
            return self.model.model.layers
        elif hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "h"
        ):
            # GPT-2, Falcon, Bloom
            return self.model.transformer.h
        elif hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            # Pythia, GPT-NeoX
            return self.model.gpt_neox.layers
        else:
            raise AttributeError(
                f"Không thể tự động nhận diện cấu trúc tầng của {type(self.model)}!"
            )

    def add_hook(
        self,
        layer_idx: int,
        hook_fn: Callable[..., Any],
    ) -> RemovableHandle:
        """Gắn forward hook vào tầng chỉ định và lưu handle để dọn dẹp sau này."""
        if layer_idx < 0 or layer_idx >= len(self.layers):
            raise IndexError(
                f"Layer {layer_idx} nằm ngoài dải [0, {len(self.layers) - 1}]"
            )

        handle = self.layers[layer_idx].register_forward_hook(hook_fn)
        self.active_hooks.append(handle)
        return handle

    def add_submodule_hook(
        self,
        submodule_name: str,
        hook_fn: Callable[..., Any],
    ) -> RemovableHandle:
        """Gắn forward hook vào một submodule cụ thể theo tên (ví dụ: 'model.layers.0.input_layernorm')."""
        for name, module in self.model.named_modules():
            if name == submodule_name:
                handle = module.register_forward_hook(hook_fn)
                self.active_hooks.append(handle)
                return handle
        raise ValueError(f"Không tìm thấy submodule: '{submodule_name}' trong mô hình!")

    def get_extraction_points(
        self,
        point_types: list[str] | None = None,
    ) -> list[str]:
        """
        Tự động phát hiện và trả về danh sách tên submodule dùng làm điểm trích xuất.
        Mặc định tìm các normalization layers: 'layernorm', 'rmsnorm'
        (ví dụ: input_layernorm và post_attention_layernorm của từng layer).
        """
        types = point_types or ["layernorm", "rmsnorm"]
        norm_layers = []
        for name, module in self.model.named_modules():
            if any(t in name.lower() for t in types):
                norm_layers.append(name)
        return norm_layers

    def remove_hooks(self) -> None:
        """Tháo gỡ toàn bộ hook đã đăng ký và làm sạch danh sách."""
        for handle in self.active_hooks:
            handle.remove()
        self.active_hooks.clear()

    def _resolve_eos_token_id(self) -> int | list[int] | None:
        """
        Gộp đầy đủ các token kết thúc từ model.generation_config và tokenizer
        (nhất là <|eot_id|> = 128009 trên Llama-3/3.1) theo đúng thứ tự, không trùng lặp.
        """
        eos_ids: list[int] = []

        def _append_eos(val: Any) -> None:
            if val is None:
                return
            items = val if isinstance(val, (list, tuple)) else [val]
            for item in items:
                if item is not None:
                    int_id = int(item)
                    if int_id not in eos_ids:
                        eos_ids.append(int_id)

        model_gen_cfg = getattr(self.model, "generation_config", None)
        _append_eos(getattr(model_gen_cfg, "eos_token_id", None))
        _append_eos(getattr(self.tokenizer, "eos_token_id", None))

        if self.tokenizer is not None and hasattr(self.tokenizer, "convert_tokens_to_ids"):
            eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            unk_id = getattr(self.tokenizer, "unk_token_id", None)
            if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id and eot_id not in eos_ids:
                eos_ids.append(eot_id)

        if not eos_ids:
            return None
        return eos_ids[0] if len(eos_ids) == 1 else eos_ids

    @torch.inference_mode()
    def generate(
        self,
        prompts: list[str] | None = None,
        max_new_tokens: int = 128,
        batch_size: int = 4,
        apply_chat_template: bool = True,
        sort_by_length: bool = False,
        max_batch_tokens: int | None = None,
        show_progress: bool = False,
        **kwargs: Any,
    ) -> list[str]:
        """
        Sinh chuỗi tự hồi quy với xử lý batch an toàn (KHÔNG truncation, KHÔNG lọc bỏ mẫu dài).
        Hỗ trợ opt-in Length-Sorted Dynamic Token-Budget Batching + OOM Fallback về batch_size=1.
        """
        if prompts is None:
            prompts = kwargs.pop("formatted_prompt", None) or kwargs.pop("formatted_prompts", None)
        else:
            kwargs.pop("formatted_prompt", None)
            kwargs.pop("formatted_prompts", None)

        if prompts is None:
            raise ValueError("Cần truyền danh sách câu hỏi qua tham số 'prompts'.")

        n = len(prompts)
        if n == 0:
            return []

        self.tokenizer.padding_side = "left"

        if apply_chat_template and hasattr(
            self.tokenizer, "apply_chat_template"
        ):
            formatted_all = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in prompts
            ]
        else:
            formatted_all = list(prompts)

        # Xây dựng danh sách các batch chỉ số (tuyệt đối KHÔNG truncate và KHÔNG bỏ mẫu)
        if not sort_by_length and max_batch_tokens is None:
            batches = [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
        else:
            tokenized_ids = self.tokenizer(
                formatted_all,
                padding=False,
                truncation=False,
            )["input_ids"]
            lengths = [len(ids) for ids in tokenized_ids]
            indices = list(range(n))
            if sort_by_length:
                # Sắp xếp giảm dần để bộ cấp phát CUDA giữ khối lớn trước, giảm phân mảnh VRAM
                indices.sort(key=lambda idx: lengths[idx], reverse=True)

            batches = []
            cur_batch: list[int] = []
            cur_max_len = 0
            for idx in indices:
                seq_len = lengths[idx]
                next_max_len = max(cur_max_len, seq_len) if cur_batch else seq_len
                exceeds_count = len(cur_batch) >= batch_size
                exceeds_tokens = (
                    max_batch_tokens is not None
                    and len(cur_batch) > 0
                    and (len(cur_batch) + 1) * next_max_len > max_batch_tokens
                )
                if cur_batch and (exceeds_count or exceeds_tokens):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max_len = seq_len
                else:
                    cur_batch.append(idx)
                    cur_max_len = next_max_len
            if cur_batch:
                batches.append(cur_batch)

        def _generate_indices(batch_indices: list[int]) -> list[str]:
            batch_texts = [formatted_all[idx] for idx in batch_indices]
            try:
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                ).to(self.device)

                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]

                gen_kwargs = dict(kwargs)
                resolved_eos = gen_kwargs.pop("eos_token_id", None)
                if resolved_eos is None:
                    resolved_eos = self._resolve_eos_token_id()

                generation_config = GenerationConfig(
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=resolved_eos,
                    **gen_kwargs,
                )

                output_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    generation_config=generation_config,
                )

                # Cắt bỏ phần prompt input ban đầu, chỉ lấy token mới sinh
                new_tokens = output_ids[:, input_ids.shape[1] :]
                decoded_batch = self.tokenizer.batch_decode(
                    new_tokens, skip_special_tokens=True
                )
                return [text.strip() for text in decoded_batch]
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(batch_indices) > 1:
                    mid = len(batch_indices) // 2
                    return _generate_indices(batch_indices[:mid]) + _generate_indices(batch_indices[mid:])
                raise

        all_completions: list[str] = [""] * n
        pbar = tqdm(total=n, desc="Generating", unit="prompt") if show_progress else None
        try:
            for batch_indices in batches:
                decoded_batch = _generate_indices(batch_indices)
                for orig_idx, text in zip(batch_indices, decoded_batch):
                    all_completions[orig_idx] = text
                if pbar is not None:
                    pbar.update(len(batch_indices))
        finally:
            if pbar is not None:
                pbar.close()

        return all_completions
