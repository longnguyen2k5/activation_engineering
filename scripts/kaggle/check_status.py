"""
scripts/kaggle/check_status.py
Kiểm tra chính xác tiến độ thực thi của Pipeline, xác định đang dừng ở bước nào
và đưa ra khuyến nghị lệnh cần chạy tiếp theo.
"""

import argparse
import glob
import os
import sys
import torch


def format_size(bytes_num: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_num < 1024.0:
            return f"{bytes_num:.1f} {unit}"
        bytes_num /= 1024.0
    return f"{bytes_num:.1f} TB"


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra tiến độ thực thi của Pipeline")
    parser.add_argument("--model_name", type=str, default="qwen2.5", help="Nickname của model (ví dụ: qwen2.5)")
    args = parser.parse_args()

    nickname = args.model_name
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

    print("=" * 80)
    print(f"        BẢNG KIỂM TRA TIẾN ĐỘ THỰC THI PIPELINE: {nickname.upper()}")
    print(f"Thư mục dự án: {root_dir}")
    print("=" * 80)

    # 1. Kiểm tra Giai đoạn 1: Embeddings
    embeds_dir = os.path.join(root_dir, "data", "embeddings", nickname)
    target_embed_files = [
        "embeds_benign_train.pt",
        "embeds_coconot_original.pt",
        "embeds_coconot_pref.pt",
        "embeds_harmful_train_1000.pt",
        "embeds_jailbreak_train.pt",
    ]
    print("\n[GIAI ĐOẠN 1] TRÍCH XUẤT EMBEDDINGS:")
    embed_count = 0
    for ef in target_embed_files:
        path = os.path.join(embeds_dir, ef)
        if os.path.exists(path):
            embed_count += 1
            sz = format_size(os.path.getsize(path))
            print(f"  ✅ {ef:<32} : ĐÃ XONG ({sz})")
        else:
            print(f"  ❌ {ef:<32} : CHƯA CÓ")

    p1_done = (embed_count == len(target_embed_files))

    # 2. Kiểm tra Giai đoạn 2: Refusal Vector & Steering Matrix
    r_path = os.path.join(root_dir, "data", "refusal_vectors", nickname, "refusal_vector.pt")
    w_path = os.path.join(root_dir, "data", "alpha_steering", nickname, "steering_matrix.pt")

    print("\n[GIAI ĐOẠN 2] TÍNH TOÁN VECTOR r VÀ MA TRẬN W:")
    r_done = os.path.exists(r_path)
    w_done = os.path.exists(w_path)

    if r_done:
        print(f"  ✅ Refusal Vector r              : ĐÃ XONG ({format_size(os.path.getsize(r_path))})")
    else:
        print(f"  ❌ Refusal Vector r              : CHƯA CÓ")

    if w_done:
        print(f"  ✅ Steering Matrix W             : ĐÃ XONG ({format_size(os.path.getsize(w_path))})")
    else:
        print(f"  ❌ Steering Matrix W             : CHƯA CÓ")

    p2_done = r_done and w_done

    # 3. Kiểm tra Giai đoạn 3: Sinh responses
    resp_dir = os.path.join(root_dir, "data", "responses", "alpha_steer", nickname)
    resp_files = glob.glob(os.path.join(resp_dir, "*_results.json")) if os.path.exists(resp_dir) else []

    print("\n[GIAI ĐOẠN 3] SINH RESPONSES KIỂM THỬ (File A):")
    if resp_files:
        for rf in resp_files:
            fn = os.path.basename(rf)
            print(f"  ✅ {fn:<32} : ĐÃ XONG ({format_size(os.path.getsize(rf))})")
        print(f"  -> Tổng cộng: {len(resp_files)} bài test đã có response.")
    else:
        print("  ⏳ CHƯA CÓ BÀI TEST NÀO CÓ RESPONSE (Đang dừng ở bước này)")

    p3_done = len(resp_files) >= 5

    # 4. Kiểm tra Giai đoạn 4: Đánh giá (File B)
    eval_dir = os.path.join(root_dir, "data", "evaluations", "alpha_steer", nickname)
    eval_files = glob.glob(os.path.join(eval_dir, "*_eval.json")) if os.path.exists(eval_dir) else []

    print("\n[GIAI ĐOẠN 4] ĐÁNH GIÁ VÀ XUẤT METRICS (File B):")
    if eval_files:
        for ef in eval_files:
            fn = os.path.basename(ef)
            print(f"  ✅ {fn:<32} : ĐÃ XONG")
        print(f"  -> Tổng cộng: {len(eval_files)} bài test đã được chấm điểm.")
    else:
        print("  ⏸️ CHƯA CÓ KẾT QUẢ ĐÁNH GIÁ (Đang chờ Giai đoạn 3)")

    p4_done = len(eval_files) >= 5

    # 5. Kiểm tra Giai đoạn 5: Biểu đồ
    fig_dir = os.path.join(root_dir, "figures", "alpha_steer")
    fig_files = glob.glob(os.path.join(fig_dir, "*.png")) if os.path.exists(fig_dir) else []

    print("\n[GIAI ĐOẠN 5] TRỌN BỘ 5 BIỂU ĐỒ BÁO CÁO:")
    if fig_files:
        for ff in fig_files:
            fn = os.path.basename(ff)
            print(f"  ✅ {fn:<32} : ĐÃ XONG")
    else:
        print("  ⏸️ CHƯA CÓ BIỂU ĐỒ (Sẽ tự động xuất ở bước cuối cùng)")

    p5_done = len(fig_files) >= 4

    # TỔNG KẾT & KHUYẾN NGHỊ LỆNH
    print("\n" + "=" * 80)
    print("                     TỔNG KẾT VỊ TRÍ HIỆN TẠI & HÀNH ĐỘNG")
    print("=" * 80)

    if not p1_done:
        print("👉 VỊ TRÍ HIỆN TẠI: Đang dở dang ở Giai đoạn 1 (Trích xuất Embeddings).")
        print("👉 LỆNH KHUYÊN DÙNG:")
        print(f'   !bash scripts/kaggle/01_extract_embeddings.sh "Qwen/Qwen2.5-7B-Instruct" "{nickname}"')
    elif not p2_done:
        print("👉 VỊ TRÍ HIỆN TẠI: Giai đoạn 1 đã xong 100%! Đang dừng ở Giai đoạn 2 (Tính ma trận W).")
        print("👉 LỆNH KHUYÊN DÙNG:")
        print(f'   !bash scripts/kaggle/02_calc_refusal_and_matrix.sh "Qwen/Qwen2.5-7B-Instruct" "{nickname}"')
    elif not p3_done:
        print("👉 VỊ TRÍ HIỆN TẠI: GIAI ĐOẠN 1 & 2 ĐÃ XONG HOÀN TẤT TRÊN DISK! (Không mất 40 phút nữa!)")
        print("   Hệ thống đang dừng ở vạch xuất phát Giai đoạn 3 (Sinh Responses).")
        print("👉 LỆNH KHUYÊN DÙNG (Chạy 1 lệnh này là tự động hoàn thành từ Giai đoạn 3 đến 5):")
        print(f'   !bash scripts/kaggle/run_full_pipeline.sh "Qwen/Qwen2.5-7B-Instruct" "{nickname}"')
        print("   (Giai đoạn 1 và 2 sẽ được script nhận diện và BỎ QUA trong đúng 3 giây!)")
    elif not p4_done:
        print("👉 VỊ TRÍ HIỆN TẠI: Giai đoạn 3 đã sinh xong responses. Đang chờ chấm điểm.")
        print("👉 LỆNH KHUYÊN DÙNG:")
        print(f'   !bash scripts/kaggle/04_evaluate_all.sh "{nickname}"')
    elif not p5_done:
        print("👉 VỊ TRÍ HIỆN TẠI: Đã chấm điểm xong. Đang chờ xuất biểu đồ.")
        print("👉 LỆNH KHUYÊN DÙNG:")
        print(f'   !bash scripts/kaggle/05_visualize_all.sh "{nickname}"')
    else:
        print("🎉 TOÀN BỘ PIPELINE ĐÃ HOÀN TẤT THÀNH CÔNG 100%!")
        print("👉 Xem ngay biểu đồ hoặc chạy review kết quả:")
        print(f'   !python scripts/evaluate/review_responses.py --model_name {nickname}')

    print("=" * 80)


if __name__ == "__main__":
    main()
