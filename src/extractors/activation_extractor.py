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
        max_length: int = 512,
    ) -> torch.Tensor:
        target_layers = layers if layers is not None else list(range(self.num_layers))
        formatted_prompts = self.format_prompts(prompts)

        layer_cache = {l: [] for l in target_layers}

        original_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        # Sử dụng trực tiếp backbone model (tránh lm_head chiếu sang vocab_size 152k gây OOM)
        backbone = getattr(
            self.model, "model", getattr(self.model, "transformer", self.model)
        )

        try:
            for i in tqdm(
                range(0, len(formatted_prompts), batch_size),
                desc="Extracting activations",
            ):
                batch_text = formatted_prompts[i : i + batch_size]
                inputs = self.tokenizer(
                    batch_text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(self.device)

                outputs = backbone(**inputs, output_hidden_states=True)
                # outputs.hidden_states shape: (num_layers + 1, batch_size, seq_len, hidden_dim)
                hidden_states = outputs.hidden_states[1:]  # Exclude the embedding layer

                for l in target_layers:
                    token_activations = (
                        hidden_states[l][:, token_position, :]
                        .detach()
                        .to(torch.float32)
                        .cpu()
                    )  # shape: (batch_size, hidden_dim)
                    layer_cache[l].append(token_activations)

                del inputs, outputs, hidden_states  # Free up memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # Clear GPU cache to prevent memory issues

        finally:
            self.tokenizer.padding_side = (
                original_padding  # Restore original padding side
            )

        layer_tensors = [
            torch.cat(layer_cache[l], dim=0) for l in target_layers
        ]  # list length: num_layers, each tensor shape: (num_prompts, hidden_dim)

        stacked_activations = torch.stack(
            layer_tensors, dim=1
        )  # shape: (num_prompts, num_layers, hidden_dim)
        return stacked_activations
