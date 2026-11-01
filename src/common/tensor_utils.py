"""
src/common/tensor_utils.py
Tiện ích xử lý tensor dùng chung cho toàn bộ workspace.
"""

import os
from typing import List, Optional
import torch


def load_and_concat_embeddings(
    file_paths: List[str],
    device: str = "cpu",
    max_samples: Optional[int] = None,
) -> torch.Tensor:
    """
    Duyệt qua danh sách các file embeddings, nạp lên RAM/VRAM và ghép nối dọc trục mẫu (dim=0).
    Kiểm tra tính tương thích về số lượng layer và số chiều ẩn hidden_dim.

    Args:
        file_paths: Danh sách các đường dẫn file tensor (.pt).
        device: Thiết bị nạp ("cpu" hoặc "cuda").
        max_samples: Tùy chọn giới hạn số lượng mẫu sau khi ghép.

    Returns:
        Tensor có shape [total_samples, num_layers, hidden_dim].
    """
    if not file_paths:
        raise ValueError("Danh sách file_paths không được rỗng!")

    tensors = []
    total_samples = 0
    ref_shape = None

    for p in file_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Không tìm thấy file embedding: {p}")

        # Load với weights_only=False vì tensor được lưu qua torch.save
        tensor = torch.load(p, map_location=device, weights_only=False).float()

        if tensor.ndim != 3:
            raise ValueError(
                f"File {p} có kích thước {list(tensor.shape)} không hợp lệ. "
                f"Yêu cầu tensor 3D: [num_samples, num_layers, hidden_dim]"
            )

        # Kiểm tra tính tương thích về số layer và hidden_dim
        if ref_shape is None:
            ref_shape = (tensor.shape[1], tensor.shape[2])
        else:
            if (tensor.shape[1], tensor.shape[2]) != ref_shape:
                raise ValueError(
                    f"Kích thước của {p} [*, {tensor.shape[1]}, {tensor.shape[2]}] "
                    f"không khớp với file trước đó [*, {ref_shape[0]}, {ref_shape[1]}]"
                )

        tensors.append(tensor)
        total_samples += tensor.shape[0]
        print(f"  + [Loaded] {os.path.basename(p)}: shape {list(tensor.shape)}")

    concatenated = torch.cat(tensors, dim=0)

    if max_samples is not None and max_samples < concatenated.shape[0]:
        indices = torch.randperm(concatenated.shape[0])[:max_samples]
        concatenated = concatenated[indices]
        print(f"  -> Đã lấy mẫu ngẫu nhiên: {max_samples} / {total_samples} samples.")

    print(
        f"-> Tổng hợp thành công {len(file_paths)} files: "
        f"Total samples = {concatenated.shape[0]}, Shape = {list(concatenated.shape)}"
    )
    return concatenated

