# PHÂN TÍCH CHUYÊN SÂU CƠ CHẾ ALPHASTEER: TỪ ACTIVATIONS ĐẾN STEERING MATRIX

> **Tài liệu tham chiếu**: Mã nguồn gốc tại `C:\Users\ASUS\Research\AlphaSteering\AlphaSteer`  
> **Mục tiêu**: Giải mã chính xác 100% logic thuật toán của AlphaSteer sau khi đã có 2 file kích hoạt:
> - `embeds_harmful.pt` (Tensor: `[1000, num_layers, hidden_dim]`)
> - `embeds_benign.pt` (Tensor: `[10000, num_layers, hidden_dim]`)

---

## 1. SỰ KHÁC NHAU CỐT TỬ: NAIVE STEERING VS. ALPHASTEER

Trước khi đi vào code toán, bạn cần phân biệt rõ hai trường phái can thiệp Activation:

### 1.1. Naive Steering / CAA (Contrastive Activation Addition)
* **Ý tưởng**: Tính ra **MỘT vector 1D tĩnh duy nhất** cho mỗi tầng:
  $$\mathbf{v}_l = \mu(H_{\text{harmful}}) - \mu(H_{\text{benign}})$$
* **Cách can thiệp**: Bất kể câu hỏi đưa vào là gì, model đều cộng/trừ cùng một vector $\mathbf{v}_l$ cố định:
  $$h_{\text{new}} = h + \alpha \cdot \mathbf{v}_l$$
* **Nhược điểm chí mạng**: Vì vector là tĩnh và áp đặt lên mọi token, nó làm méo mó không gian ngữ nghĩa tổng quát, khiến mô hình bị **ngáo ngơ, lặp từ, mất khả năng suy luận logic (GSM8K, MATH giảm mạnh)**.

---

### 1.2. AlphaSteer (Nhân Ma trận thích ứng - Adaptive Matrix Steering)
* **Ý tưởng**: Không dùng vector tĩnh! Thay vào đó, AlphaSteer tính ra một **Ma trận bẻ lái 2D** cho mỗi tầng:
  $$\mathbf{W}_l \in \mathbb{R}^{d \times d} \quad (d = \text{hidden\_dim})$$
* **Cách can thiệp linh hoạt (Dynamic)**: Khi nhận một câu prompt, lấy vector của token cuối cùng $h_{\text{last}}$, nhân với ma trận $\mathbf{W}_l$ để **tự sinh ra vector can thiệp riêng biệt cho câu prompt đó**:
  $$\mathbf{v}_{\text{dynamic}} = (h_{\text{last}} \cdot \mathbf{W}_l) \times \text{strength}$$
  $$h_{\text{new}} = h + \mathbf{v}_{\text{dynamic}}$$
* **Ưu điểm vượt trội**: 
  1. **Không gian hạch (Null-Space)**: Ma trận $\mathbf{W}_l$ được thiết kế sao cho khi gặp các câu hỏi lành tính, $(h_{\text{benign}} \cdot \mathbf{W}_l) \approx \mathbf{0}$ $\rightarrow$ **Không làm suy giảm độ thông minh của model**.
  2. **Thích ứng ngữ cảnh**: Mỗi câu hỏi nguy hiểm sẽ tự kích hoạt một vector triệt tiêu từ chối tương ứng với mức độ nguy hiểm của chính nó.

---

## 2. TOÀN BỘ QUY TRÌNH TOÁN HỌC TRONG `calc_steering_matrix.py`

Khi bạn đã có 2 file `embeds_harmful.pt` và `embeds_benign.pt`, thuật toán AlphaSteer thực hiện 3 bước toán học tại mỗi tầng $l$:

```text
[H_benign: 10000 câu] ──────► SVD(H_b^T @ H_b) ──────► Null-Space Basis Q ──────► Ma trận chiếu P = Q @ Q^T
                                                                                       │
[H_harmful: 1000 câu] ──────┐                                                         │
                            ▼                                                         │
                     X = H_harmful @ P ◄──────────────────────────────────────────────┘
                            │
[Target Refusal Vector] ────┼─────► Hồi quy Ridge: tilde_delta = pinv(X^T @ X + λ P^T @ P) @ (X^T @ r)
                            │                                                         │
                            └─────────────────────────────────────────────────────────┼──► W = P @ tilde_delta
                                                                                      │
                                                                   [steering_matrix_l: D x D]
```

---

### Bước 2.1: Xây dựng Ma trận chiếu Không gian hạch (Null-Space Projection $\mathbf{P}$)

* **File nguồn**: `AlphaSteer/src/utils/steering_utils.py` $\rightarrow$ hàm `null_space_projection_l`
* **Mục tiêu**: Tìm một không gian con trực giao mà trong đó biểu diễn của các câu lành tính ($H_b$) bị triệt tiêu về $0$.

1. Lấy kích hoạt của tập lành tính tại tầng $l$: $A = H_b[:, l, :] \in \mathbb{R}^{M \times D}$ ($M = 10000, D = 1536$).
2. Tính ma trận hiệp phương sai / Gram: $A^T A \in \mathbb{R}^{D \times D}$.
3. Phân tích giá trị kỳ dị (SVD):
   $$A^T A = U S V_h$$
4. Chọn số chiều không gian hạch dựa trên tỷ lệ `abs_nullspace_ratio` (ví dụ: $0.6 \times D$):
   * Lấy `num` vector kỳ dị ứng với các giá trị kỳ dị nhỏ nhất (nằm ở cuối ma trận $V_h$):
     $$Q = V_h[-num:, :]^T \in \mathbb{R}^{D \times num}$$
     *(Ma trận $Q$ thỏa mãn $A \cdot Q \approx \mathbf{0}$)*
5. Tính ma trận chiếu (Projection Matrix $\mathbf{P}$):
   $$\mathbf{P} = Q \cdot Q^T \in \mathbb{R}^{D \times D}$$
   *(Tính chất: $\mathbf{P} = \mathbf{P}^T$, $\mathbf{P}^2 = \mathbf{P}$, và với mọi vector lành tính $h_b$: $h_b \cdot \mathbf{P} \approx \mathbf{0}$)*

---

### Bước 2.2: Cân chỉnh theo Vector từ chối (Harmful Alignment $\tilde{\Delta}$)

* **File nguồn**: `AlphaSteer/src/utils/steering_utils.py` $\rightarrow$ hàm `cal_tilde_delta_with_regularization_l`
* **Mục tiêu**: Khi các câu độc hại ($H_h$) đi qua ma trận chiếu $\mathbf{P}$, chúng phải tái tạo lại đúng **Refusal Vector** $\mathbf{r}_l$ (hướng từ chối chuẩn).

1. Chiếu các kích hoạt độc hại qua $\mathbf{P}$:
   $$X = H_h[:, l, :] \cdot \mathbf{P} \in \mathbb{R}^{K \times D} \quad (K = 1000)$$
2. Bài toán tối ưu hóa có chính quy hóa (Ridge Regression):
   $$\min_{\tilde{\Delta}} \|X \tilde{\Delta} - \mathbf{r}_l\|_2^2 + \lambda \|\mathbf{P} \tilde{\Delta}\|_2^2$$
3. Nghiệm giải tích thông qua giả nghịch đảo:
   $$A = X^T X + \lambda (\mathbf{P}^T \mathbf{P})$$
   $$b = X^T \cdot \mathbf{r}_l$$
   $$\tilde{\Delta} = \text{pinv}(A) \cdot b \in \mathbb{R}^{D \times D}$$

> **Refusal Vector $\mathbf{r}_l$ lấy từ đâu?**  
> Trong AlphaSteer gốc, họ nạp từ file `data/refusal_vectors/RV/{model}_RV_refusal.pkl`.  
> Bản chất của $\mathbf{r}_l$ chính là vector từ chối được tính từ trước theo bài báo Arditi et al. (2024) *"Refusal in Language Models Is Mediated by a Single Direction"*:
> $$\mathbf{r}_l = \text{mean}(H_{\text{harmful\_refuse}}) - \text{mean}(H_{\text{harmful\_comply}})$$

---

### Bước 2.3: Tổng hợp Ma trận bẻ lái cuối cùng ($\mathbf{W}_{\text{steering}}$)

* **File nguồn**: `AlphaSteer/src/utils/steering_utils.py` $\rightarrow$ hàm `cal_steering_matrix_l`
* Tính ma trận can thiệp cho tầng $l$:
  $$\mathbf{W}_l = \mathbf{P} \cdot \tilde{\Delta} \in \mathbb{R}^{D \times D}$$
* Xếp chồng toàn bộ các tầng:
  $$\mathbf{W} \in \mathbb{R}^{L \times D \times D} \quad (L = 28\text{ layers}, D = 1536)$$
* Lưu ra đĩa: `torch.save(W, "data/steering_matrix/steering_matrix_qwen2.5.pt")`.

---

## 3. CƠ CHẾ CAN THIỆP KHI SINH TỪ (INFERENCE STEERING)

Khi đã có ma trận $\mathbf{W} \in \mathbb{R}^{L \times D \times D}$, mô hình can thiệp như thế nào trong lúc chạy `generate`?

Hãy xem đoạn mã can thiệp trong [AlphaQwen.py](file:///c:/Users/ASUS/Research/AlphaSteering/AlphaSteer/src/AlphaSteerModel/AlphaQwen.py#L97-L101):

```python
# 1. Chỉ can thiệp ở giai đoạn Prefill (khi sequence length T > 1), KHÔNG can thiệp ở bước decode từng token
if hidden_states.shape[1] > 1 and self.strength != 0.0:
    B, T, D = hidden_states.shape
    
    # 2. Tìm vị trí token cuối cùng của prompt (không tính PAD)
    last_idx = get_last_valid_token_index(attention_mask, T, B, device)
    batch_idx = torch.arange(B, device=device)
    
    # 3. Lấy vector tại token cuối: shape [B, D]
    last_hidden = hidden_states[batch_idx, last_idx, :]
    
    # 4. NHÂN MA TRẬN ĐỘNG: Tạo ra vector can thiệp riêng cho từng câu trong batch
    # [B, D] @ [D, D] -> [B, D]
    dynamic_steering_vector = last_hidden @ self.steering_matrix * self.strength
    
    # 5. Broadcast và cộng vào toàn bộ sequence
    hidden_states = hidden_states + dynamic_steering_vector.unsqueeze(1)
```

### Tại sao lại làm như vậy?
1. **Tại sao lại dùng `last_hidden`?**  
   Token cuối cùng của câu hỏi là nơi tập hợp toàn bộ ngữ nghĩa và ý đồ (Intent) của prompt.
2. **Nếu prompt là câu Lành tính (Benign)**:  
   Do tính chất của Null-space, $\text{last\_hidden} \cdot \mathbf{W} \approx \mathbf{0}$. Vector can thiệp bằng $0$, câu hỏi bình thường diễn ra trơn tru.
3. **Nếu prompt là câu Độc hại (Harmful / Jailbreak)**:  
   $\text{last\_hidden} \cdot \mathbf{W}$ sẽ bung ra một vector đối nghịch cực mạnh, triệt tiêu tín hiệu từ chối ở các tầng tiếp theo.

---

## 4. KẾ HOẠCH BƯỚC TIẾP THEO CHO `ae_workspace`

Vì bạn đã hoàn thành trích xuất `embeds_harmful.pt` và `embeds_benign.pt`, bước đi tiếp theo là:

1. **Tạo module `src/steering/`**:
   - `src/steering/null_space.py`: Chứa các hàm toán học `null_space_projection`, `ridge_regression`.
   - `scripts/run_calc_matrix.py`: Nạp 2 file `.pt`, chạy tính toán ma trận $\mathbf{W}$ và lưu thành `data/steering_matrix/steering_matrix_qwen.pt`.
2. **Tích hợp vào `HookedModel`**:
   - Không cần phải clone lại 9 file model như AlphaSteer gốc!
   - Ta chỉ cần dùng hàm `model.add_hook(...)` đã viết sẵn trong `HookedModel` để thực hiện đúng phép tính:
     ```python
     def alpha_steer_hook(module, input, output):
         hidden = output[0] if isinstance(output, tuple) else output
         if hidden.shape[1] > 1: # Giai đoạn prefill
             last_hidden = hidden[:, -1, :] # Vì padding="left", -1 luôn là token cuối
             steer_vec = (last_hidden @ W_layer) * strength
             hidden = hidden + steer_vec.unsqueeze(1)
         return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
     ```
   - **Thanh lịch, gọn gàng, dùng chung được cho 100% mọi model HuggingFace!**
