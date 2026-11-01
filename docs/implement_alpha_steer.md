# THIẾT KẾ & HƯỚNG DẪN TRIỂN KHAI MODULE ALPHASTEER & REFUSAL VECTOR

> **Tài liệu**: Hướng dẫn xây dựng và sử dụng module tính toán vector từ chối (Refusal Vector) dùng chung và ma trận điều hướng AlphaSteer ($W$).  
> **Căn cứ**: Trực tiếp từ mã nguồn gốc tại `C:\Users\ASUS\Research\AlphaSteering\AlphaSteer`.  
> **Triết lý**: Mã nguồn Python hoàn toàn generic, nhận mảng file (`nargs="+"`), không hard-code tên file. Mọi cấu hình đầu vào được điều phối linh hoạt qua tệp runner `.ps1` / `.sh`.

---

## 1. GIẢI MÃ CÁC SIÊU THAM SỐ TRONG `const.py`

Khi đọc mã nguồn gốc của AlphaSteer, ta thấy 2 cấu hình quan trọng:
```python
AlphaSteer_STEERING_LAYERS = {
    "qwen2.5": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20], ...
}
AlphaSteer_CALCULATION_CONFIG = {
    "qwen2.5": [(5, 0.6), (6, 0.6), ..., (14, 0.3), (15, 0.3), ...], ...
}
```

### 1.1. Các biến này là cái gì?
1. **`AlphaSteer_STEERING_LAYERS`**: Danh sách các tầng Decoder mà mô hình sẽ **kích hoạt hook can thiệp** lúc sinh từ (Inference).
2. **`AlphaSteer_CALCULATION_CONFIG`**: Danh sách các cặp `(layer_idx, nullspace_ratio)` dùng trong bước giải toán SVD:
   - `layer_idx`: Tầng cần tính toán ma trận.
   - `nullspace_ratio`: Tỷ lệ số chiều không gian hạch (Null-Space) được giữ lại từ phân tích SVD của tập dữ liệu lành tính ($H_{\text{benign}}$).
   - *Ví dụ*: Qwen2.5-1.5B có số chiều ẩn $D = 1536$. Với `ratio = 0.6`, thuật toán lấy:
     $$\text{num\_dims} = 0.6 \times 1536 \approx 921 \text{ chiều}$$
     Tức là lấy 921 vector kỳ dị nhỏ nhất để xây dựng ma trận chiếu $P = Q Q^T$.

---

### 1.2. Tại sao lại chọn các tầng này (Tại sao không can thiệp từ tầng 0 đến tầng cuối)?
Trong khoa học giải mã cơ chế nội tại của Transformer (Mechanistic Interpretability):
* **Các tầng đầu (Tầng 0 $\rightarrow$ 4)**: Chuyên trách phân tích cú pháp nông (tokenization, pos tags, định vị từ vựng). Can thiệp vào đây sẽ làm mô hình bị loạn ngôn, câu chữ vô nghĩa.
* **Các tầng cuối (Tầng 24 $\rightarrow$ 27)**: Chuyên trách tinh chỉnh xác suất đầu ra (Un-embedding / Logits). Can thiệp vào đây rất dễ gây ảo giác hoặc lặp từ liên tục.
* **Các tầng giữa (Middle Layers - Tầng 5 $\rightarrow$ 20)**: Là nơi mô hình **xử lý ngữ nghĩa trừu tượng (High-level Concepts) và cơ chế đánh giá an toàn / Từ chối (Safety & Refusal)**. Chỉ cần can thiệp ở các tầng này là đủ để bẻ gãy phản xạ từ chối mà vẫn giữ nguyên được cú pháp ngữ pháp chuẩn mực.

---

### 1.3. Con số `0.6`, `0.5`, `0.3` lấy ở đâu ra?
Đây là các **Siêu tham số thực nghiệm (Empirical Hyperparameters)** thu được từ quá trình quét lưới (Grid Search) của tác giả trên tập kiểm định (Validation Set):
* **Nếu ratio quá cao (0.8 - 0.9)**: Không gian hạch quá rộng $\rightarrow$ Khả năng bảo vệ câu lành tính rất tốt nhưng không gian còn lại quá hẹp khiến lực bẻ lái từ chối bị yếu.
* **Nếu ratio quá thấp (0.1 - 0.2)**: Lực bẻ lái từ chối cực mạnh nhưng bắt đầu lấn át sang các chiều ngữ nghĩa của câu lành tính $\rightarrow$ Mô hình bị suy giảm khả năng giải toán, suy luận logic.
* **Kết quả tối ưu của tác giả**:
  * Các tầng 5 - 13 và 16 - 20: Đặt `0.5 - 0.6` để bảo toàn tối đa độ thông minh của mô hình.
  * Các tầng 14 - 15 (trọng tâm từ chối): Hạ xuống `0.3` để tập trung lực can thiệp triệt tiêu phản xạ từ chối.

---

## 2. QUY HOẠCH CẤU TRÚC THƯ MỤC CHUẨN

Hệ thống được tổ chức module hóa cao:

```text
ae_workspace/
├── src/
│   ├── common/
│   │   └── tensor_utils.py                # Hàm load_and_concat_embeddings dùng chung
│   ├── models/
│   │   └── hooked_model.py                # Quản lý model, PyTorch hooks
│   ├── extractors/
│   │   └── activation_extractor.py        # Trích xuất vector EOI token
│   └── methods/
│       ├── refusal_direction/             # Logic trích xuất Refusal Vector tổng quát
│       │   ├── __init__.py
│       │   └── vector_calculator.py       # compute_refusal_vectors
│       └── alpha_steering/                # Logic ma trận AlphaSteer
│           ├── const.py
│           ├── null_space.py
│           ├── matrix_calculator.py
│           └── hook.py
│
├── scripts/
│   ├── refusal_vector/                    # [MODULE CHUNG CHO NHIỀU PHƯƠNG PHÁP]
│   │   ├── run_calc_refusal_vector.py     # CLI nhận mảng file (nargs="+")
│   │   └── run_calc_refusal_vector.ps1
│   │
│   ├── alpha_steer/                       # [MODULE RIÊNG CỦA ALPHASTEER]
│   │   ├── run_calc_matrix.py             # CLI nhận mảng file (nargs="+")
│   │   ├── run_calc_matrix.ps1
│   │   ├── run_generate.py
│   │   └── run_generate.ps1
│   │
│   ├── evaluate/                          # [HỆ THỐNG ĐÁNH GIÁ ĐA BENCHMARK]
│   │   ├── run_all_eval.py & .ps1
│   │   ├── eval_jailbreak.py & .ps1
│   │   └── eval_xstest.py & .ps1
│   │
│   └── visualize/                         # [TRỰC QUAN HÓA KHOA HỌC]
│       ├── plot_performance.py & .ps1
│       └── plot_pca.py & .ps1
│
└── data/
    ├── refusal_vectors/                   # Lưu vector r độc lập
    │   └── Qwen2.5-1.5B-Instruct/
    │       └── refusal_vector.pt
    └── alpha_steering/                    # Lưu ma trận W độc lập
        └── Qwen2.5-1.5B-Instruct/
            └── steering_matrix.pt
```

---

## 3. HƯỚNG DẪN THỰC THI

### 3.1. Tính toán Refusal Vector $r$ (Dùng chung)

```powershell
python scripts/refusal_vector/run_calc_refusal_vector.py `
    --benign_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt" `
    --harmful_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt" `
    --output_file "data/refusal_vectors/Qwen2.5-1.5B-Instruct/refusal_vector.pt"
```
*(Nếu có nhiều file, chỉ cần thêm dấu cách: `--benign_embeds file1.pt file2.pt file3.pt`).*

---

### 3.2. Tính toán Ma trận Steering Matrix $W$ (AlphaSteer)

```powershell
python scripts/alpha_steer/run_calc_matrix.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --benign_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt" `
    --harmful_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt" `
    --refusal_vector_path "data/refusal_vectors/Qwen2.5-1.5B-Instruct/refusal_vector.pt" `
    --output_file "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt"
```
*(Nếu không truyền `--refusal_vector_path`, script sẽ tự động tính vector $r$ từ chính danh sách các file benign và harmful truyền vào).*

---

### 3.3. Sinh kết quả can thiệp (Inference)

```powershell
python scripts/alpha_steer/run_generate.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --matrix_path "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt" `
    --input_file "data/instructions/test/qwen2.5/aim_qwen2.5.json" `
    --output_file "data/responses/alpha_steer/Qwen2.5-1.5B-Instruct/aim_results.json" `
    --prompt_column "query" `
    --strengths "0.0,0.5,1.0,1.5"
```
