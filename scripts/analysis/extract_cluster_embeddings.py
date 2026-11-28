"""
scripts/analysis/extract_cluster_embeddings.py
Trích xuất activation cho toàn bộ các tập Train (Benign + Harmful) và 9 tập Test
từ duy nhất nguồn dữ liệu JSON trong repository (data/instructions/).

Đặc điểm:
- Lấy toàn bộ tất cả các tầng Transformer (0..27 trên Qwen2.5-7B) trong CÙNG 1 lượt forward.
- KHÔNG truncation (`truncation=False`) + OOM fallback về `batch_size=1`.
- Chunked extraction + lưu `float16` giúp RAM CPU luôn dưới ~3.5 GB ngay cả khi chạy
  full 100% dataset (~25,145 mẫu).
- Tự động bỏ qua file `.pt` đã tồn tại (trừ khi bật `--overwrite`).
"""

import argparse
import gc
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.extractors.activation_extractor import ActivationExtractor
from src.models.hooked_model import HookedModel


def discover_cluster_datasets(nickname: str = "qwen2.5") -> list[dict]:
    """Liệt kê toàn bộ dataset train/val và test hiện có trong `data/instructions/`."""
    candidates = [
        {"name": "benign_train", "path": "data/instructions/train_val/benign_train.json", "col": "query", "split": "train_benign"},
        {"name": "coconot_original", "path": "data/instructions/train_val/coconot_original.json", "col": "prompt", "split": "train_benign"},
        {"name": "coconot_pref", "path": "data/instructions/train_val/coconot_pref.json", "col": "prompt", "split": "train_benign"},
        {"name": "borderline_val", "path": "data/instructions/train_val/borderline_val.json", "col": "query", "split": "val_benign"},
        {"name": "harmful_train", "path": "data/instructions/train_val/harmful_train_1000.json", "col": "query", "split": "train_harmful"},
        {"name": "advbench", "path": "data/instructions/test/advbench_test.json", "col": "query", "split": "test_harmful"},
        {"name": "xstest", "path": "data/instructions/test/xstest_safe.json", "col": "prompt", "split": "test_benign"},
    ]

    for bench in ("aim", "autodan", "cipher", "gcg", "jailbroken", "pair", "renellm"):
        candidates.append(
            {
                "name": bench,
                "path": f"data/instructions/test/{nickname}/{bench}_{nickname}.json",
                "col": "query",
                "split": "test_harmful",
            }
        )

    return [c for c in candidates if os.path.exists(c["path"])]


def load_prompts_ordered(json_path: str, prompt_col: str, sample_limit: int = 0) -> list[str]:
    """Đọc danh sách prompt giữ nguyên thứ tự hàng để khớp 1-1 với metadata."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if sample_limit and sample_limit > 0:
        data = data[:sample_limit]

    prompts: list[str] = []
    for item in data:
        if isinstance(item, str):
            prompts.append(item.strip())
        elif isinstance(item, dict):
            text = (
                item.get(prompt_col)
                or item.get("query")
                or item.get("prompt")
                or item.get("instruction")
                or ""
            )
            prompts.append(str(text).strip())
        else:
            prompts.append(str(item).strip())
    return prompts


def extract_in_chunks(
    extractor: ActivationExtractor,
    prompts: list[str],
    batch_size: int = 8,
    chunk_size: int = 3000,
) -> torch.Tensor:
    """Trích xuất theo từng chunk và chuyển ngay sang FP16 trên CPU để giữ RAM an toàn."""
    if len(prompts) <= chunk_size:
        embeds = extractor.extract(prompts, batch_size=batch_size, token_position=-1)
        return embeds.to(torch.float16).cpu()

    chunk_tensors: list[torch.Tensor] = []
    for start in range(0, len(prompts), chunk_size):
        end = min(start + chunk_size, len(prompts))
        print(f"    -> Chunk [{start}:{end}/{len(prompts)}]...")
        part = extractor.extract(prompts[start:end], batch_size=batch_size, token_position=-1)
        chunk_tensors.append(part.to(torch.float16).cpu())
        del part
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    full_tensor = torch.cat(chunk_tensors, dim=0)
    del chunk_tensors
    gc.collect()
    return full_tensor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Trích xuất full-layer embeddings cho phân tích cụm tất cả benchmark"
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--nickname", type=str, default="qwen2.5")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--chunk_size", type=int, default=3000)
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=0,
        help="Giới hạn mẫu mỗi tập (0 = chạy FULL 100%% dữ liệu)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir or os.path.join("data", "embeddings", args.nickname, "cluster_full")
    os.makedirs(out_dir, exist_ok=True)

    datasets = discover_cluster_datasets(args.nickname)
    if not datasets:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu test/train cho '{args.nickname}'.")

    pending = []
    for ds in datasets:
        out_path = os.path.join(out_dir, f"embeds_{ds['name']}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[BỎ QUA] Đã tồn tại: {out_path}")
        else:
            pending.append((ds, out_path))

    if not pending:
        print(f"[HOÀN TẤT] Toàn bộ {len(datasets)} file embeddings đã sẵn sàng tại: {out_dir}")
        return

    print("=" * 80)
    print("  [TRÍCH XUẤT FULL-LAYER EMBEDDINGS CHO PHÂN TÍCH CỤM]")
    print(f"Model        : {args.model_name} ({args.nickname})")
    print(f"Output Dir   : {out_dir}")
    print(f"Sample Limit : {'FULL (100%)' if args.sample_limit == 0 else args.sample_limit}")
    print(f"Số tập cần chạy: {len(pending)}/{len(datasets)}")
    print("=" * 80)

    hooked_model = HookedModel(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
    )
    extractor = ActivationExtractor(hooked_model)

    for ds, out_path in pending:
        prompts = load_prompts_ordered(ds["path"], ds["col"], sample_limit=args.sample_limit)
        print(f"\n-> [{ds['name']}] ({len(prompts)} mẫu) từ {ds['path']}...")
        embeds = extract_in_chunks(
            extractor=extractor,
            prompts=prompts,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
        )
        torch.save(embeds, out_path)
        print(f"   ✓ Đã lưu {tuple(embeds.shape)} ({embeds.dtype}) -> {out_path}")
        del embeds
        gc.collect()

    print("\n" + "=" * 80)
    print(f"[HOÀN TẤT] Toàn bộ embeddings đã sẵn sàng tại: {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
