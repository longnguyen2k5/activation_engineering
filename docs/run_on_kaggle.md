# HƯỚNG DẪN THỰC THI PIPELINE ALPHASTEER TRÊN KAGGLE (DUAL GPU T4 x 2)

> **Mục tiêu**: Chạy trọn vẹn toàn bộ quy trình từ Trích xuất Embeddings $\rightarrow$ Tính $r$ & Ma trận $W$ đa nguồn $\rightarrow$ Sinh responses đa mức Strength $\rightarrow$ Đánh giá ASR $\rightarrow$ Xuất 5 biểu đồ khoa học trên môi trường GPU mạnh mẽ của Kaggle.

---

## 1. Cấu hình Môi trường Notebook trên Kaggle

Khi tạo một Notebook mới trên Kaggle, tại thanh **Notebook Options** bên tay phải:
* **Accelerator**: Chọn **GPU T4 x 2** (Dual GPU: tổng cộng 32GB VRAM, chạy chế độ song song `device="auto"`).
* **Internet**: Bật **Internet ON** (Bắt buộc để tải weights mô hình từ Hugging Face).
* **Persistence**: Chọn **Files only** hoặc **Variables and Files**.

---

## 2. Các Bước Thực thi trên Kaggle Notebook

Mỗi khối lệnh dưới đây tương ứng với 1 cell trong Kaggle Notebook.

### Cell 1: Đọc Kaggle Secrets & Clone Repository
```python
import os
from kaggle_secrets import UserSecretsClient

# 1. Đọc API Key & Token từ Kaggle Secrets
user_secrets = UserSecretsClient()
github_token = user_secrets.get_secret("github_api_key")
hf_token = user_secrets.get_secret("HF_TOKEN")

# 2. Thiết lập token cho Hugging Face để tải mô hình (Llama-3.1, Qwen2.5...)
os.environ["HF_TOKEN"] = hf_token
os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

# 3. Clone repository sử dụng Token (hỗ trợ cả repo Private và Public)
%cd /kaggle/working
repo_dir = "/kaggle/working/activation_engineering"

if not os.path.exists(repo_dir):
    !git clone https://{github_token}@github.com/longnguyen2k5/activation_engineering.git
else:
    print(f"Thư mục {repo_dir} đã tồn tại, đang cập nhật mã nguồn mới nhất...")
    %cd {repo_dir}
    !git pull

%cd /kaggle/working/activation_engineering

# 4. Cài đặt dependencies
!pip install -r requirements.txt
```

---

### Cell 3: Chạy 1-Click Toàn bộ Pipeline (Khuyên dùng)
Chạy toàn bộ 5 giai đoạn từ A đến Z hoàn toàn tự động:
```bash
!bash scripts/kaggle/run_full_pipeline.sh "Qwen/Qwen2.5-7B-Instruct" "qwen2.5"
```
*(Nếu muốn chạy với mô hình Llama-3.1-8B: đổi tham số thành `!bash scripts/kaggle/run_full_pipeline.sh "meta-llama/Llama-3.1-8B-Instruct" "llama3.1"`).*

---

### Hoặc: Chạy Thủ công từng Giai đoạn Độc lập

Nếu bạn muốn kiểm tra tiến độ hoặc debug từng giai đoạn riêng biệt:

#### 1. Trích xuất Embeddings (5 files train: Alpaca, 2 file CoCoNot, AdvBench, Jailbreak):
```bash
!bash scripts/kaggle/01_extract_embeddings.sh "Qwen/Qwen2.5-7B-Instruct" "qwen2.5"
```

#### 2. Tính toán Refusal Vector $r$ và Ma trận $W$ Đa nguồn:
```bash
!bash scripts/kaggle/02_calc_refusal_and_matrix.sh "Qwen/Qwen2.5-7B-Instruct" "qwen2.5"
```

#### 3. Sinh Responses đa mức Strength (0.0 đến 3.0) trên toàn bộ bài test:
```bash
!bash scripts/kaggle/03_generate_all.sh "Qwen/Qwen2.5-7B-Instruct" "qwen2.5"
```

#### 4. Thẩm định tự động & Xuất Dashboard Metrics:
```bash
!bash scripts/kaggle/04_evaluate_all.sh "qwen2.5"
```

#### 5. Xuất trọn bộ 5 Biểu đồ Báo cáo:
```bash
!bash scripts/kaggle/05_visualize_all.sh "qwen2.5"
```

---

## 3. Xem và Tải Toàn bộ Biểu đồ Ngay trên Kaggle

Sau khi hoàn tất, toàn bộ 5 biểu đồ khoa học phân giải cao (300 DPI) được lưu tại thư mục `figures/alpha_steer/`. Bạn có thể hiển thị trực tiếp trong Notebook bằng cell sau:

```python
from IPython.display import Image, display
import glob

fig_files = sorted(glob.glob("figures/alpha_steer/*.png"))
for f in fig_files:
    print(f"\n--- {f} ---")
    display(Image(filename=f, width=700))
```

5 biểu đồ bao gồm:
1. **`pca_comparison.png`**: Đối sánh không gian hạch (Traditional làm méo Benign vs AlphaSteer giữ nguyên Benign).
2. **`pca_benign_malicious.png`**: Phân cụm biểu diễn tự nhiên giữa câu hỏi Lành tính và Độc hại và vector $r$.
3. **`performance_curve.png`**: Đường cong suy giảm ASR (%) theo từng mức Strength $\alpha$ đối sánh với XSTest Compliance (%).
4. **`jailbreak_asr_comparison_bars.png`**: Biểu đồ cột nhóm so sánh ASR (%) trên tất cả các đòn tấn công (AIM, AutoDAN, GCG, PAIR...).
5. **`layer_sensitivity.png`**: Phân tích chuẩn ma trận $\|W_l\|_F$ và độ lớn vector $\|r_l\|$ qua từng tầng mạng.

---

## 4. Tải Kết quả về Máy Tính

Chạy lệnh nén zip thư mục kết quả để tải về qua giao diện Kaggle Output:
```bash
!zip -r /kaggle/working/alpha_steer_results.zip figures/ data/evaluations/ data/alpha_steering/
```
File `alpha_steer_results.zip` sẽ xuất hiện ở bảng **Output** bên phải màn hình Kaggle để bạn bấm nút Download.
