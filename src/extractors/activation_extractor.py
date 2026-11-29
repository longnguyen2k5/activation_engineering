import gc
import torch
from src.models.hooked_model import HookedModel
from tqdm import tqdm


class ActivationExtractor:
    def __init__(self, hooked_model: HookedModel):
        self.hooked_model = hooked_model
        self.model = hooked_model.model
        self.tokenizer = hooked_model.tokenizer
        self.device = hooked_model.device
        self.num_layers = len(hooked_model.layers)
        self.hidden_dim = hooked_model.hidden_dim

    def format_prompts(self, prompts: list[str]) -> list[str]:
        formatted = []
        for text in prompts:
            if self.tokenizer is not None and hasattr(
                self.tokenizer, "apply_chat_template"
            ):
                chat_text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                formatted.append(chat_text)
            else:
                formatted.append(text)

        return formatted

    @torch.no_grad()
    def extract(
        self,
        prompts: list[str],
        batch_size: int = 4,
        layers: list[int] | None = None,
        token_position: int = -1,
    ) -> torch.Tensor:
        target_layers = layers if layers is not None else list(range(self.num_layers))
        formatted_prompts = self.format_prompts(prompts)
        if not formatted_prompts:
            return torch.empty((0, len(target_layers), self.hidden_dim), dtype=torch.float32)

        # Sắp xếp theo độ dài tăng dần để prompt dài ngoại lệ không ép pad cả batch, giữ nguyên thứ tự gốc lúc trả về
        order = sorted(range(len(formatted_prompts)), key=lambda idx: len(formatted_prompts[idx]))
        sorted_prompts = [formatted_prompts[idx] for idx in order]

        layer_cache: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}

        original_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        # Gọi trực tiếp backbone (bỏ lm_head 152k vocab) với use_cache=False để không tốn VRAM KV cache
        backbone = getattr(
            self.model, "model", getattr(self.model, "transformer", self.model)
        )
        final_norm = getattr(backbone, "norm", getattr(backbone, "ln_f", None))

        # Gắn hook nhẹ: chỉ copy đúng vector tại token_position sang CPU FP32 thay vì giữ cả chuỗi 28 tầng trên GPU
        temp_handles = []

        def _make_capture_hook(layer_idx: int):
            def hook_fn(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                tok_act = (
                    hidden[:, token_position, :]
                    .detach()
                    .to(torch.float32)
                    .cpu()
                )
                layer_cache[layer_idx].append(tok_act)

            return hook_fn

        for l in target_layers:
            if l == self.num_layers - 1 and final_norm is not None:
                mod = final_norm
            else:
                mod = self.hooked_model.layers[l]
            temp_handles.append(mod.register_forward_hook(_make_capture_hook(l)))

        try:
            for i in tqdm(
                range(0, len(sorted_prompts), batch_size),
                desc="Extracting activations",
            ):
                batch_text = sorted_prompts[i : i + batch_size]
                prev_lens = {l: len(layer_cache[l]) for l in target_layers}
                oom_hit = False
                inputs = None

                try:
                    inputs = self.tokenizer(
                        batch_text,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,  # Giữ nguyên 100% độ dài câu hỏi
                    ).to(self.device)

                    _ = backbone(**inputs, use_cache=False, output_hidden_states=False)
                except torch.cuda.OutOfMemoryError:
                    oom_hit = True
                    # Chỉ rollback bên trong except; việc chạy lại đặt ngoài except để giải phóng toàn bộ traceback VRAM
                    for l in target_layers:
                        layer_cache[l] = layer_cache[l][: prev_lens[l]]
                finally:
                    if inputs is not None:
                        del inputs
                        inputs = None

                if oom_hit:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    for single_text in batch_text:
                        single_inputs = self.tokenizer(
                            [single_text],
                            return_tensors="pt",
                            padding=True,
                            truncation=False,
                        ).to(self.device)
                        try:
                            _ = backbone(
                                **single_inputs,
                                use_cache=False,
                                output_hidden_states=False,
                            )
                        finally:
                            del single_inputs
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

        finally:
            for h in temp_handles:
                h.remove()
            self.tokenizer.padding_side = original_padding

        inv_order = torch.empty(len(order), dtype=torch.long)
        for sorted_pos, orig_pos in enumerate(order):
            inv_order[orig_pos] = sorted_pos

        layer_tensors = []
        for l in target_layers:
            chunks = layer_cache.pop(l)
            layer_tensors.append(torch.cat(chunks, dim=0)[inv_order])

        stacked_activations = torch.stack(
            layer_tensors, dim=1
        )  # shape: (num_prompts, num_layers, hidden_dim)
        return stacked_activations
