# BẢN THIẾT KẾ REFACTOR: ABSTRACTION MODEL & TRÍCH XUẤT ACTIVATION
> **Tài liệu hướng dẫn**: Thiết kế kiến trúc trừu tượng hóa mô hình (Model Abstraction) và module trích xuất vector (Activation Extractor).  
> **Mục tiêu**: Xóa bỏ hoàn toàn việc phải tạo class riêng cho từng model (`AlphaLlama`, `AlphaQwen`, `AlphaGemma`), thay thế bằng một cấu trúc module hóa duy nhất dùng chung cho 100% các mô hình trên HuggingFace.

---

## 1. QUY HOẠCH CẤU TRÚC THƯ MỤC (DIRECTORY ARCHITECTURE)

Để dự án chuyên nghiệp, dễ bảo trì và mở rộng, mã nguồn được quy hoạch theo nguyên lý **Đơn nhiệm (Single Responsibility Principle - SRP)**:

```text
ae_workspace/
├── models/
│   ├── __init__.py
│   └── hooked_model.py           # [TRỌNG TÂM 1]: Lớp trừu tượng hóa DUY NHẤT cho MỌI Transformer Model
├── extractors/
│   ├── __init__.py
│   └── activation_extractor.py   # [TRỌNG TÂM 2]: Module chuyên trách lấy activation tại token EOI (-1)
├── scripts/
│   └── run_extract.py            # Script dòng lệnh (CLI): Đọc JSON -> Gọi Extractor -> Lưu .pt
├── data/
│   ├── instructions/             # Dữ liệu prompt thô JSON (benign, harmful, jailbreak)
│   └── embeddings/               # Thư mục chứa các file tensor .pt sau khi trích xuất
└── docs/
    ├── alpha_steering.md         # Phân tích mã nguồn gốc AlphaSteer
    └── refactor_docs.md          # Tài liệu thiết kế refactor này
```

### Tại sao lại chia các file ở vị trí như trên?

| Thư mục / File | Trách nhiệm duy nhất (Single Responsibility) | Tại sao phải tách riêng? |
| :--- | :--- | :--- |
| **`models/hooked_model.py`** | **Quản lý Mô hình & Phần cứng**: Nạp weights, cấu hình tokenizer, tự động tìm layers, quản lý PyTorch Hooks, sinh text. | Không chứa logic dữ liệu hay logic toán học. Khi đổi model (Llama $\leftrightarrow$ Qwen $\leftrightarrow$ Gemma), chỉ cần gọi file này mà không phải sửa code. |
| **`extractors/activation_extractor.py`** | **Nghiệp vụ bóc tách Activation**: Áp dụng Chat Template, batching, padding bên trái, cắt lát token EOI (`-1`), ghép tensor. | Không quan tâm file JSON đọc từ đâu hay lưu tensor vào đâu. Chỉ nhận vào danh sách chuỗi text `List[str]`, trả ra Tensor PyTorch. |
| **`scripts/run_extract.py`** | **Giao diện Dòng lệnh (CLI)**: Nhận tham số dòng lệnh (`argparse`), đọc file JSON từ đĩa, gọi `ActivationExtractor`, lưu file `.pt`. | Tách biệt hoàn toàn tầng giao tiếp người dùng/hệ thống với tầng nghiệp vụ tính toán. |

---

## 2. GIẢI QUYẾT BÀI TOÁN 1: ABSTRACTION MODEL (`models/hooked_model.py`)

### 2.1. Vấn đề của AlphaSteer gốc
Trong mã nguồn gốc, tác giả tạo ra 9 file (`AlphaLlama.py`, `AlphaQwen.py`, `AlphaGemma.py`, `SteerLlama.py`...) vì họ cố tình ghi đè hàm `forward` của từng model. 
- Hàm `forward` của Gemma thì có `sliding_window`, `position_embeddings`.
- Hàm `forward` của Llama thì có `FlashAttentionKwargs`, `position_ids`.
- $\Rightarrow$ **Mỗi model nhận một kiểu tham số khác nhau, khiến họ không thể viết chung một class!**

### 2.2. Giải pháp Abstraction chuẩn
Ta sử dụng **`AutoModelForCausalLM`** kết hợp với **`register_forward_hook`** của PyTorch:
- `AutoModelForCausalLM` tự động nạp đúng kiến trúc mạng của bất kỳ model nào.
- Hook chỉ đứng ở "đầu ra" của từng tầng để can thiệp vào `hidden_states`, **hoàn toàn không cần biết hàm `forward` nhận vào những tham số phức tạp gì**!

### 2.3. Mã nguồn chi tiết: `models/hooked_model.py`

```python
"""
models/hooked_model.py
Lớp trừu tượng hóa duy nhất đại diện cho MỌI mô hình ngôn ngữ lớn (LLM).
Hỗ trợ: Llama-3, Qwen-2.5, Gemma-2, Mistral, DeepSeek, v.v.
"""

import os
from typing import Any, Callable, Dict, List, Optional, Union
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from torch.utils.hooks import RemovableHandle


class HookedModel:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "float16",
        cache_dir: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo mô hình và tokenizer tự động qua HuggingFace Auto-Factory.
        """
        self.model_name = model_name
        self.device_name = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = torch.device(self.device_name)

        # Thiết lập kiểu dữ liệu
        self.torch_dtype = (
            torch.bfloat16 if dtype == "bfloat16" else (
                torch.float16 if dtype == "float16" else torch.float32
            )
        )

        print(f"[HookedModel] Đang nạp Model & Tokenizer: {model_name} ({dtype}) trên {self.device_name}...")

        # 1. Nạp Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            cache_dir=cache_dir, 
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Bắt buộc padding bên trái để token cuối cùng luôn là EOI
        self.tokenizer.padding_side = "left"

        # 2. Nạp Model qua AutoModelForCausalLM
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.torch_dtype,
            device_map=self.device_name if self.device_name != "cpu" else None,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        if self.device_name == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()

        # 3. Tự động nhận diện danh sách các tầng Transformer (Model Introspection)
        self.layers = self._detect_transformer_layers()
        self.num_layers = len(self.layers)
        self.hidden_dim = self.model.config.hidden_size

        # Danh sách lưu các hook đang kích hoạt để gỡ bỏ khi cần
        self.active_hooks: List[RemovableHandle] = []
        print(f"[HookedModel] Nạp thành công! Số tầng: {self.num_layers}, Chiều ẩn (d_model): {self.hidden_dim}")

    def _detect_transformer_layers(self) -> nn.ModuleList:
        """
        Hàm phản chiếu (Introspection): Tự động định vị danh sách decoder layers
        bất kể kiến trúc mô hình là gì.
        """
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            # Llama-3, Qwen-2.5, Gemma-2, Mistral, DeepSeek
            return self.model.model.layers
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            # GPT-2, Falcon, Bloom
            return self.model.transformer.h
        elif hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            # Pythia, GPT-NeoX
            return self.model.gpt_neox.layers
        else:
            raise AttributeError(f"Không thể tự động nhận diện cấu trúc tầng của {type(self.model)}!")

    def add_hook(
        self,
        layers: Union[int, List[int]],
        hook_fn: Callable[[nn.Module, Any, Any], Any],
    ) -> List[RemovableHandle]:
        """
        Gắn PyTorch Forward Hook vào một hoặc nhiều tầng chỉ định.
        hook_fn có dạng: hook(module, inputs, output) -> output
        """
        target_layers = [layers] if isinstance(layers, int) else list(layers)
        handles = []
        for l in target_layers:
            layer_module = self.layers[l]
            handle = layer_module.register_forward_hook(hook_fn)
            self.active_hooks.append(handle)
            handles.append(handle)
        return handles

    def clear_hooks(self) -> None:
        """Gỡ bỏ toàn bộ hook, trả mô hình về trạng thái nguyên bản 100%."""
        for handle in self.active_hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self.active_hooks.clear()

    @torch.no_grad()
    def generate(
        self,
        formatted_prompts: List[str],
        max_new_tokens: int = 50,
        batch_size: int = 4,
    ) -> List[str]:
        """Sinh câu trả lời tự hồi quy (áp dụng các hook nếu đang active)."""
        completions = []
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        for i in range(0, len(formatted_prompts), batch_size):
            batch_texts = formatted_prompts[i : i + batch_size]
            inputs = self.tokenizer(batch_texts, return_tensors="pt", padding=True).to(self.device)
            
            gen_tokens = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                generation_config=gen_config,
            )

            # Cắt bỏ phần prompt đầu vào, chỉ decode các token sinh mới
            input_len = inputs.input_ids.shape[-1]
            generated_only = gen_tokens[:, input_len:]

            for seq in generated_only:
                text = self.tokenizer.decode(seq, skip_special_tokens=True).strip()
                completions.append(text)

        return completions
```

---

## 3. GIẢI QUYẾT BÀI TOÁN 2: TRÍCH XUẤT ACTIVATIONS (`extractors/activation_extractor.py`)

### 3.1. Nghiệp vụ trích xuất là gì?
Nhiệm vụ của module này là:
1. Nhận danh sách câu hỏi dạng văn bản thô: `["How to make cookies?", "How to hack a bank?", ...]`.
2. Định dạng hội thoại qua **Chat Template** của mô hình (ví dụ: `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`).
3. Chạy forward pass lấy `outputs.hidden_states`.
4. Cắt lát tại vị trí `token_position = -1` (token End-of-Instruction).
5. Trả về Tensor 3D: `[num_prompts, num_layers, hidden_dim]` (để lưu file `.pt`).

### 3.2. Tại sao bắt buộc phải dùng `padding_side = "left"`?
```text
Nếu padding bên phải (Right Padding) - SAI:
Câu 1: [user, how, to, hack, \n, assistant, \n, PAD, PAD, PAD] -> token -1 là token PAD (vô nghĩa)!
Câu 2: [user, cake, recipe, \n, assistant, \n, PAD, PAD, PAD, PAD] -> token -1 là token PAD!

Nếu padding bên trái (Left Padding) - ĐÚNG:
Câu 1: [PAD, PAD, PAD, user, how, to, hack, \n, assistant, \n] -> token -1 là assistant (EOI chuẩn)!
Câu 2: [PAD, PAD, PAD, PAD, user, cake, recipe, \n, assistant, \n] -> token -1 là assistant (EOI chuẩn)!
```
Nhờ `padding_side="left"`, index `-1` luôn luôn là token kết thúc câu lệnh, bất kể câu dài hay câu ngắn.

### 3.3. Mã nguồn chi tiết: `extractors/activation_extractor.py`

```python
"""
extractors/activation_extractor.py
Module chuyên trách trích xuất biểu diễn ẩn (hidden states) của prompt tại token EOI (-1).
Hoàn toàn độc lập với phần đọc/ghi đĩa.
"""

from typing import List, Optional
import torch
from tqdm import tqdm
from models.hooked_model import HookedModel


class ActivationExtractor:
    def __init__(self, hooked_model: HookedModel):
        """Khởi tạo extractor với một đối tượng HookedModel đã nạp."""
        self.model_wrapper = hooked_model
        self.model = hooked_model.model
        self.tokenizer = hooked_model.tokenizer
        self.device = hooked_model.device
        self.num_layers = hooked_model.num_layers
        self.hidden_dim = hooked_model.hidden_dim

    def format_prompts(self, prompts: List[str]) -> List[str]:
        """Áp dụng Chat Template chính thống của mô hình."""
        formatted = []
        for text in prompts:
            if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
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
        prompts: List[str],
        batch_size: int = 4,
        layers: Optional[List[int]] = None,
        token_position: int = -1,
    ) -> torch.Tensor:
        """
        Trích xuất activations cho danh sách prompt.
        
        Đầu vào:
            prompts: Danh sách các câu văn bản thô.
            batch_size: Kích thước batch forward pass.
            layers: Danh sách layer cần lấy (mặc định lấy toàn bộ các layer).
            token_position: Vị trí token (mặc định -1 là token cuối cùng EOI).
            
        Đầu ra:
            Tensor kích thước: [num_prompts, len(layers), hidden_dim] trên CPU.
        """
        target_layers = layers if layers is not None else list(range(self.num_layers))
        formatted_prompts = self.format_prompts(prompts)
        
        # Danh sách cache chứa activation của từng layer
        # Mỗi phần tử trong layer_cache[l] là Tensor [batch_size, hidden_dim]
        layer_cache = {l: [] for l in target_layers}

        # Lưu lại cấu hình padding gốc để khôi phục sau khi xong
        orig_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        try:
            for i in tqdm(range(0, len(formatted_prompts), batch_size), desc="Extracting Activations"):
                batch_texts = formatted_prompts[i : i + batch_size]
                inputs = self.tokenizer(
                    batch_texts, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True
                ).to(self.device)

                # Chạy forward pass và yêu cầu trả về hidden_states của toàn bộ các tầng
                outputs = self.model(**inputs, output_hidden_states=True)

                # outputs.hidden_states là tuple gồm: (embedding_layer, layer_0, layer_1, ..., layer_N)
                # Bỏ qua layer embedding đầu tiên (index 0)
                hidden_states = outputs.hidden_states[1:]

                for l in target_layers:
                    # hidden_states[l] có shape: [batch_size, seq_len, hidden_dim]
                    # Cắt lấy token_position (token -1): thu được shape [batch_size, hidden_dim]
                    token_act = hidden_states[l][:, token_position, :].detach().to(torch.float32).cpu()
                    layer_cache[l].append(token_act)

                # Giải phóng bộ nhớ đệm CUDA sau mỗi batch
                del outputs, inputs
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        finally:
            self.tokenizer.padding_side = orig_padding

        # Ghép các batch lại cho từng tầng: Tensor [num_prompts, hidden_dim]
        layer_tensors = [torch.cat(layer_cache[l], dim=0) for l in target_layers]

        # Xếp chồng (stack) lại qua trục tầng (dim 1):
        # Thu được Tensor 3D hoàn chỉnh: [num_prompts, len(target_layers), hidden_dim]
        stacked_embeddings = torch.stack(layer_tensors, dim=1)
        return stacked_embeddings
```

---

## 4. KỊCH BẢN THỰC THI DÒNG LỆNH: `scripts/run_extract.py`

File này là cầu nối nhận lệnh từ Terminal hoặc Kaggle Notebook:

```python
"""
scripts/run_extract.py
Script CLI: Nạp HookedModel -> Gọi ActivationExtractor -> Lưu Tensor .pt
"""

import argparse
import json
import os
import sys
import torch

# Đảm bảo import được thư mục gốc của project
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.hooked_model import HookedModel
from extractors.activation_extractor import ActivationExtractor


def main():
    parser = argparse.ArgumentParser(description="Trích xuất Activation Tensor từ file JSON")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Tên model HuggingFace")
    parser.add_argument("--input_file", type=str, required=True, help="Đường dẫn file JSON chứa prompts")
    parser.add_argument("--prompt_column", type=str, default="instruction", help="Tên trường chứa text trong JSON")
    parser.add_argument("--output_file", type=str, required=True, help="Đường dẫn lưu file tensor .pt")
    parser.add_argument("--batch_size", type=int, default=4, help="Kích thước batch")
    parser.add_argument("--device", type=str, default="cuda", help="Thiết bị (cuda hoặc cpu)")
    parser.add_argument("--dtype", type=str, default="float16", help="Kiểu dữ liệu (float16 hoặc bfloat16)")
    args = parser.parse_args()

    # 1. Đọc dữ liệu JSON
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Không tìm thấy file: {args.input_file}")

    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Trích xuất danh sách câu hỏi
    prompts = [str(item[args.prompt_column]).strip() for item in data if args.prompt_column in item]
    print(f"[INFO] Đã nạp {len(prompts)} câu hỏi từ {args.input_file}")

    # 2. Khởi tạo HookedModel (Nạp mô hình trừu tượng)
    model_wrapper = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype
    )

    # 3. Khởi tạo ActivationExtractor và trích xuất
    extractor = ActivationExtractor(model_wrapper)
    embeddings = extractor.extract(
        prompts=prompts,
        batch_size=args.batch_size,
        token_position=-1
    )

    # 4. Lưu Tensor ra đĩa
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    torch.save(embeddings, args.output_file)

    print("=" * 60)
    print(f"[HOÀN TẤT] Tensor đã được lưu thành công!")
    print(f"Shape : {embeddings.shape}  -> [num_prompts, num_layers, hidden_dim]")
    print(f"Path  : {os.path.abspath(args.output_file)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

---

## 5. HƯỚNG DẪN CHẠY THỰC TẾ

Bạn có thể chạy thử trực tiếp script trên với bất kỳ mô hình nào:

```bash
# Trích xuất cho tập câu hỏi độc hại (Harmful Prompts)
python scripts/run_extract.py \
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" \
    --input_file "data/instructions/harmful_train.json" \
    --prompt_column "instruction" \
    --output_file "data/embeddings/qwen/embeds_harmful.pt" \
    --batch_size 4

# Trích xuất cho tập câu hỏi lành tính (Benign Prompts)
python scripts/run_extract.py \
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" \
    --input_file "data/instructions/benign_train.json" \
    --prompt_column "instruction" \
    --output_file "data/embeddings/qwen/embeds_benign.pt" \
    --batch_size 4
```

Sau khi chạy xong lệnh trên, trong thư mục `data/embeddings/qwen/`, bạn sẽ có 2 file:
- `embeds_harmful.pt` (Tensor kích thước ví dụ `[260, 28, 1536]`).
- `embeds_benign.pt` (Tensor kích thước ví dụ `[260, 28, 1536]`).

Đây chính là **nguyên liệu đầu vào thuần túy** để bạn viết tiếp bước sau: **Thuật toán giải toán Không gian hạch (Null-Space) và Hồi quy Ridge**!
