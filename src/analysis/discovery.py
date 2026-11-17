"""
src/analysis/discovery.py
Bộ máy tự động dò tìm (Auto-Discovery) các thư mục chứa kết quả đánh giá (*_eval.json).
Hỗ trợ:
1. Tự động quét đệ quy các phân vùng Kaggle (/kaggle/input, /kaggle/working, data/evaluations).
2. Tự động giải nén file .zip nếu người dùng nén kết quả ở session trước.
3. Nhận diện thông minh thư mục của AlphaSteer vs PID Steering theo tên thư mục.
"""

import glob
import os
import zipfile
import logging

logger = logging.getLogger(__name__)


def find_eval_folders_in_dir(root_dir: str) -> list[str]:
    """
    Quét đệ quy tìm tất cả các thư mục có chứa ít nhất 1 file *_eval.json.
    """
    found_dirs = set()
    if not os.path.exists(root_dir):
        return []

    for dirpath, _, filenames in os.walk(root_dir):
        if any(f.endswith("_eval.json") for f in filenames):
            found_dirs.add(os.path.abspath(dirpath))

    return sorted(list(found_dirs))


def auto_unzip_eval_results(search_roots: list[str], target_extract_dir: str) -> list[str]:
    """
    Tìm và giải nén các file .zip có chứa dữ liệu evaluation.
    """
    extracted_dirs = []
    for root in search_roots:
        if not os.path.exists(root):
            continue

        for dirpath, _, filenames in os.walk(root):
            for f in filenames:
                if f.endswith(".zip"):
                    zip_path = os.path.join(dirpath, f)
                    try:
                        with zipfile.ZipFile(zip_path, "r") as z:
                            names = z.namelist()
                            # Kiểm tra xem zip có chứa file _eval.json không
                            if any(n.endswith("_eval.json") for n in names):
                                dest = os.path.join(target_extract_dir, os.path.splitext(f)[0])
                                os.makedirs(dest, exist_ok=True)
                                z.extractall(dest)
                                print(f"[AUTO-UNZIP] Đã tự động giải nén '{zip_path}' vào: {dest}")
                                extracted_dirs.append(dest)
                    except Exception as e:
                        pass
    return extracted_dirs


def resolve_eval_directories(
    alpha_dir: str | None = None,
    pid_dir: str | None = None,
    output_dir: str = "data/analysis",
) -> tuple[str | None, str | None, list[str]]:
    """
    Điều phối tự động nhận diện đường dẫn evaluation của AlphaSteer và PID Steering.
    Trả về: (resolved_alpha_dir, resolved_pid_dir, all_candidate_dirs)
    """
    # 1. Kiểm tra nhanh đường dẫn người dùng truyền vào
    def has_eval_files(d: str | None) -> bool:
        if not d or not os.path.exists(d):
            return False
        return len(glob.glob(os.path.join(d, "*_eval.json"))) > 0

    valid_alpha = alpha_dir if has_eval_files(alpha_dir) else None
    valid_pid = pid_dir if has_eval_files(pid_dir) else None

    if valid_alpha and valid_pid:
        return valid_alpha, valid_pid, [valid_alpha, valid_pid]

    # 2. Nếu thiếu một hoặc cả hai, quét sâu trong môi trường
    search_roots = ["/kaggle/input", "/kaggle/working", "data/evaluations", "."]
    search_roots = [d for d in search_roots if os.path.exists(d)]

    # Tự động giải nén các file zip nếu có
    extract_target = os.path.join(output_dir, "auto_extracted_zip")
    auto_unzip_eval_results(search_roots, extract_target)

    all_eval_dirs = set()
    for root in search_roots:
        for d in find_eval_folders_in_dir(root):
            all_eval_dirs.add(d)

    # Thêm cả thư mục vừa giải nén nếu có
    if os.path.exists(extract_target):
        for d in find_eval_folders_in_dir(extract_target):
            all_eval_dirs.add(d)

    candidate_dirs = sorted(list(all_eval_dirs))

    # 3. Phân bổ candidate_dirs cho AlphaSteer và PID Steering
    if not valid_alpha:
        for d in candidate_dirs:
            d_lower = d.lower()
            if "alpha" in d_lower and d != valid_pid:
                valid_alpha = d
                print(f"[AUTO-DISCOVERY] Tự động tìm thấy dữ liệu AlphaSteer tại: {valid_alpha}")
                break

    if not valid_pid:
        for d in candidate_dirs:
            d_lower = d.lower()
            if "pid" in d_lower and d != valid_alpha:
                valid_pid = d
                print(f"[AUTO-DISCOVERY] Tự động tìm thấy dữ liệu PID Steering tại: {valid_pid}")
                break

    # Nếu vẫn chưa gán được và có ứng viên
    if not valid_alpha and not valid_pid and candidate_dirs:
        # Nếu chỉ có 1 folder bất kỳ
        first = candidate_dirs[0]
        if "pid" in first.lower():
            valid_pid = first
        else:
            valid_alpha = first

    return valid_alpha, valid_pid, candidate_dirs

