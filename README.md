# Phân tích sự biến đổi trạng thái ẩn qua các tầng và kiểm chứng thực nghiệm trên PID Steering

Mã nguồn thực nghiệm cho báo cáo nghiên cứu về bài toán an toàn mô hình ngôn ngữ lớn (LLM).

- **Sinh viên:** Nguyễn Thành Long (Khoa Công nghệ thông tin, Trường ĐH Công nghệ – ĐHQGHN)
- **GVHD:** TS. Nguyễn Văn Vinh

## 1. Giới thiệu

Repo này thực hiện hai nội dung chính:

1. **Phân tích trạng thái ẩn qua các tầng (đóng góp chính):** Xây dựng và trực quan hóa chỉ số `%h` (tỷ lệ thành phần trực giao qua phân tách Gram–Schmidt đối xứng, tính hoàn toàn trên tập train/val) để khảo sát sự biến đổi biểu diễn qua các tầng trên 6 mô hình thuộc 4 họ kiến trúc (`Qwen2.5-7B`, `Qwen2.5-3B`, `Meta-Llama-3.1-8B`, `Meta-Llama-3-8B`, `Yi-1.5-6B` và mô hình đối chứng `Mistral-7B-Instruct-v0.3`).
2. **Kiểm chứng thực nghiệm trên PID Steering:** Thử nghiệm cấu hình cắt tầng `Phase-Aware PID Steering` (giới hạn vùng can thiệp trước đoạn suy giảm `%h` ở các tầng cuối, kèm bước tự động xác định dấu trục PCA thứ hai) trên 9 bộ kiểm thử (1.450 mẫu: 8 bộ tấn công jailbreak + `XSTest-Safe`), chấm điểm tự động bằng `allenai/wildguard`.

Ngoài ra, thư mục `src/methods/` còn chứa cài đặt tham khảo cho các phương pháp liên quan như `alpha_steering`, `selective_steering`, `pid_steering` và `refusal_direction`.

## 2. Cấu trúc thư mục

```text
├── data/instructions/     # Dữ liệu câu lệnh (nguồn AlphaSteer, gồm train_val/ và test/)
├── evaluation/            # Bộ chấm điểm (jailbreak, XSTest, WildGuard, Degen)
├── scripts/
│   ├── analysis/          # Script đo %h đa mô hình và sàng lọc baseline
│   ├── evaluate/          # Script chạy đánh giá và tổng hợp kết quả
│   ├── kaggle/            # Script bash chạy nhanh trên Kaggle (2x GPU T4)
│   ├── phase_pid_steer/   # Script tính vector và sinh văn bản Phase-Aware PID
│   └── visualize/         # Script vẽ biểu đồ
├── src/
│   ├── analysis/          # Cài đặt công thức %h và chọn điểm cắt tầng
│   ├── extractors/        # Trích xuất trạng thái ẩn
│   ├── methods/           # Cài đặt các phương pháp Activation Steering
│   └── models/            # Wrapper tải mô hình đa GPU (HookedModel)
├── tests/                 # Unit test (pytest)
└── requirements.txt       # Thư viện Python cần thiết
```

*Các tệp nặng sinh ra lúc chạy (`*.pt`, embeddings, responses, evaluations, ảnh trong `figures/`) cũng như `docs/` và `slides/` đã được loại trừ trong `.gitignore`.*

## 3. Cài đặt

Thực nghiệm chạy trên **Kaggle GPU T4 x 2 (FP16)**.

```bash
git clone https://github.com/longnguyen2k5/activation_engineering.git
cd activation_engineering
pip install -r requirements.txt
```

Nếu tải mô hình có yêu cầu xác thực (như `allenai/wildguard` hoặc Llama), cần khai báo token Hugging Face:

```bash
export HF_TOKEN="your_hf_token"
```

## 4. Cách chạy

**Đo `%h` đa mô hình (đợt 1, chỉ dùng train/val):**
```bash
python scripts/analysis/run_multi_model_h_probe.py
```

**Sàng lọc mô hình đợt 2 (đo `%h` + chấm baseline):**
```bash
bash scripts/kaggle/run_model_screening.sh local 0
```

**Chạy Phase-Aware PID trên Kaggle:**
```bash
# Chạy thử nhanh (smoke test)
bash scripts/kaggle/phase_pid_steer/run_smoke_test_phase_pid.sh

# Chạy đầy đủ cho Qwen2.5-7B (cắt L1-22)
bash scripts/kaggle/phase_pid_steer/run_full_pipeline_phase_pid.sh \
  "Qwen/Qwen2.5-7B-Instruct" "qwen2.5" "0,15,30,45" "causal" "" "1-22" "local"

# Các script có sẵn cho Qwen2.5-3B và Yi-1.5-6B
bash scripts/kaggle/phase_pid_steer/run_qwen25_3b_full.sh
bash scripts/kaggle/phase_pid_steer/run_qwen25_3b_cut.sh
bash scripts/kaggle/phase_pid_steer/run_yi15_6b_full.sh
bash scripts/kaggle/phase_pid_steer/run_yi15_6b_cut.sh
```

**Chạy kiểm thử đơn vị:**
```bash
pytest
```

## 5. Tài liệu tham khảo chính

- **Lad et al. (2024):** *The Remarkable Robustness of LLMs: Stages of Inference?*
- **Heimersheim & Turner (2023):** *Residual stream norms grow exponentially over the forward pass.*
- **Vu & Nguyen (2025):** *Angular Steering: Behavior Control via Rotation in Activation Space* (NeurIPS 2025).
- **Nguyen et al. (2026):** *Activation Steering with a Feedback Controller* (ICLR 2026).
- **Sheng et al. (2026):** *AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint* (ICLR 2026).
- **Han et al. (2024):** *WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs* (NeurIPS 2024).
