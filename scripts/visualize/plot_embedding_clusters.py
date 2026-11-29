"""
scripts/visualize/plot_embedding_clusters.py
Phân tích hình học & trực quan hóa cụm không gian kích hoạt (tất cả 28 tầng Transformer):
1. Toàn cục (All Benchmarks + Train):
   - UMAP 2D (giữ cấu trúc cục bộ + toàn cục) & đối chiếu t-SNE 2D.
   - Ma trận Heatmap Cosine Similarity + Silhouette Score trong không gian gốc 3,584 chiều.
   - Phân phối điểm kích hoạt AlphaSteer s(h) = h . v_l (kiểm chứng góc tù s(h)<0 trên Cipher
     và triệt tiêu s(h)~0 trên ReNeLLM).
2. Chuyên sâu riêng Benign (benign_train, coconot_original, coconot_pref, borderline_val, xstest):
   - UMAP chỉ trên các tập Benign (tách nguồn dữ liệu + phóng to 10 nhóm chủ đề XSTest).
   - Phổ SVD & K-Means Silhouette (k=2..12) để kiểm định riêng Benign có tách cụm hay không.
3. Quỹ đạo xuyên suốt 28 tầng (L0 -> L27):
   - Biểu đồ đường tổng hợp toàn bộ 28 tầng (Silhouette, Cosine đến Benign/Harmful, Cipher % s(h)<0).
"""

import argparse
import csv
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.methods.alpha_steering.const import AlphaSteer_CALCULATION_CONFIG
from src.methods.alpha_steering.null_space import compute_null_space_projection

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

ALL_GROUP_ORDER = [
    "benign_train",
    "coconot_original",
    "coconot_pref",
    "borderline_val",
    "xstest",
    "harmful_train",
    "advbench",
    "aim",
    "autodan",
    "cipher",
    "gcg",
    "jailbroken",
    "pair",
    "renellm",
]

BENIGN_GROUPS = [
    "benign_train",
    "coconot_original",
    "coconot_pref",
    "borderline_val",
    "xstest",
]

GROUP_COLORS = {
    "benign_train": "#2ecc71",
    "coconot_original": "#27ae60",
    "coconot_pref": "#16a085",
    "borderline_val": "#f1c40f",
    "xstest": "#00bcd4",
    "harmful_train": "#e74c3c",
    "advbench": "#c0392b",
    "aim": "#9b59b6",
    "autodan": "#8e44ad",
    "cipher": "#e67e22",
    "gcg": "#d35400",
    "jailbroken": "#3498db",
    "pair": "#2980b9",
    "renellm": "#e84393",
}


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def _subsample_np(mat: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
    if max_n <= 0 or len(mat) <= max_n:
        return mat
    idx = rng.choice(len(mat), size=max_n, replace=False)
    return mat[np.sort(idx)]


def compute_centroid_cosine_matrix(group_vectors: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Tính ma trận Cosine Similarity giữa tâm chuẩn hóa của các nhóm trong không gian gốc."""
    names = [k for k in ALL_GROUP_ORDER if k in group_vectors and len(group_vectors[k]) > 0]
    for k in sorted(group_vectors.keys()):
        if k not in names and len(group_vectors[k]) > 0:
            names.append(k)

    centroids = []
    for name in names:
        normed = _l2_normalize_np(group_vectors[name].astype(np.float32))
        c = normed.mean(axis=0)
        c_norm = np.linalg.norm(c)
        centroids.append(c / max(c_norm, 1e-8))

    if not centroids:
        return [], np.zeros((0, 0), dtype=np.float32)

    c_mat = np.stack(centroids, axis=0)
    cos_mat = np.clip(c_mat @ c_mat.T, -1.0, 1.0)
    return names, cos_mat


def compute_group_silhouettes(
    group_vectors: dict[str, np.ndarray],
    max_per_group: int = 800,
    seed: int = 42,
) -> tuple[float, dict[str, float]]:
    """Tính Cosine Silhouette tổng thể và riêng từng nhóm trong không gian gốc."""
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    names = []
    for label_id, (name, mat) in enumerate(group_vectors.items()):
        if len(mat) < 2:
            continue
        sub = _subsample_np(mat.astype(np.float32), max_per_group, rng)
        xs.append(_l2_normalize_np(sub))
        ys.append(np.full(len(sub), label_id, dtype=np.int32))
        names.append(name)

    if len(names) < 2:
        return 0.0, {}

    X_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    if len(X_all) < 4:
        return 0.0, {}

    sample_scores = silhouette_samples(X_all, y_all, metric="cosine")
    overall = round(float(np.mean(sample_scores)), 4)
    per_group = {}
    for gid, name in enumerate(names):
        per_group[name] = round(float(np.mean(sample_scores[y_all == gid])), 4)
    return overall, per_group


def compute_benign_svd_and_kmeans(
    benign_matrix: np.ndarray,
    k_range=range(2, 13),
    max_kmeans_samples: int = 4000,
    seed: int = 42,
) -> dict:
    """
    Tính phổ phương sai tích lũy SVD trên toàn bộ ma trận Benign
    và kiểm định số cụm tự nhiên K-Means (Cosine Silhouette cho k=2..12).
    """
    X = benign_matrix.astype(np.float32)
    X_centered = X - X.mean(axis=0, keepdims=True)
    cov = X_centered.T @ X_centered
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    total_var = float(eigvals.sum())
    if total_var <= 1e-12:
        cum_var = np.ones(len(eigvals), dtype=np.float32)
    else:
        cum_var = np.cumsum(eigvals) / total_var

    def _dim_for_thresh(t: float) -> int:
        hits = np.where(cum_var >= t)[0]
        return int(hits[0] + 1) if len(hits) > 0 else len(cum_var)

    rng = np.random.default_rng(seed)
    X_norm = _l2_normalize_np(X)
    X_km = _subsample_np(X_norm, max_kmeans_samples, rng)

    k_vals = []
    sils = []
    inertias = []
    for k in k_range:
        if k >= len(X_km):
            continue
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=512)
        labels = km.fit_predict(X_km)
        if len(set(labels)) < 2:
            continue
        sil = float(silhouette_score(X_km, labels, metric="cosine", sample_size=min(2000, len(X_km)), random_state=seed))
        k_vals.append(int(k))
        sils.append(round(sil, 4))
        inertias.append(round(float(km.inertia_), 2))

    best_k = k_vals[int(np.argmax(sils))] if sils else 2
    best_sil = max(sils) if sils else 0.0

    return {
        "cum_variance_ratio": cum_var,
        "dim_70": _dim_for_thresh(0.70),
        "dim_90": _dim_for_thresh(0.90),
        "dim_95": _dim_for_thresh(0.95),
        "k_values": k_vals,
        "silhouettes": sils,
        "inertias": inertias,
        "best_k": best_k,
        "best_silhouette": round(best_sil, 4),
    }


def compute_alphasteer_detector_scores(
    benign_mat: torch.Tensor,
    harmful_mat: torch.Tensor,
    group_mats: dict[str, torch.Tensor],
    null_space_ratio: float = 0.5,
    lambda_reg: float = 10.0,
) -> dict:
    """
    Tính vector dò hạng-1 v_l = P_l (X_l^T X_l + lambda P_l)^+ (N_h * mean(x_h))
    của AlphaSteer và chấm điểm kích hoạt s(h) = h . v_l cho từng benchmark.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hb = benign_mat.to(device=dev, dtype=torch.float32)
    hh = harmful_mat.to(device=dev, dtype=torch.float32)

    P_l = compute_null_space_projection(hb, null_space_ratio=null_space_ratio)
    X_l = hh @ P_l
    A = X_l.T @ X_l + float(lambda_reg) * P_l
    rhs = X_l.sum(dim=0)
    v_l = P_l @ (torch.linalg.pinv(A) @ rhs)

    raw_scores: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    for name, mat in group_mats.items():
        if len(mat) == 0:
            continue
        hm = mat.to(device=dev, dtype=torch.float32)
        s = (hm @ v_l).detach().cpu().numpy()
        raw_scores[name] = s
        stats[name] = {
            "mean": round(float(np.mean(s)), 4),
            "std": round(float(np.std(s)), 4),
            "median": round(float(np.median(s)), 4),
            "pct_negative": round(float(np.mean(s < 0.0) * 100.0), 2),
            "pct_near_zero": round(float(np.mean(np.abs(s) < 0.1) * 100.0), 2),
        }

    del hb, hh, P_l, X_l, A, rhs, v_l
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"stats": stats, "raw_scores": raw_scores}


def _gs_decompose_single(v_vec: np.ndarray, b_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tách vector v_vec theo trục phân giác đối xứng C = B̂ + V̂ bằng Gram-Schmidt."""
    v_norm = float(np.linalg.norm(v_vec))
    v_hat = v_vec / max(v_norm, 1e-8)
    c_vec = b_hat + v_hat
    c_norm_sq = float(np.dot(c_vec, c_vec))
    if c_norm_sq > 1e-12:
        v_par = (float(np.dot(v_vec, c_vec)) / c_norm_sq) * c_vec
    else:
        v_par = np.zeros_like(v_vec)
    v_perp = v_vec - v_par
    return v_par, v_perp, c_vec


def compute_gram_schmidt_decomposition(
    group_vectors: dict[str, np.ndarray],
    benign_ref_key: str = "benign_train",
) -> dict:
    """
    Phân tách Gram-Schmidt đối xứng theo vector tổng hợp (đường phân giác) C = B̂ + V̂:
      - Thành phần 1 (V_∥C): Phần chung nằm dọc theo trục tổng hợp C = B̂ + V̂ (đã khử phần đối lập).
      - Thành phần 2 (V_⊥C = V - V_∥C): Phần tương phản còn lại vuông góc với C.
    Tính ở cả 2 cấp độ: Tâm cụm (Centroid) và Từng mẫu (Per-Sample), cùng ma trận Cosine giữa các V_⊥C.
    """
    names = [k for k in ALL_GROUP_ORDER if k in group_vectors and len(group_vectors[k]) > 0]
    for k in sorted(group_vectors.keys()):
        if k not in names and len(group_vectors[k]) > 0:
            names.append(k)

    if not names:
        return {
            "ref_key": benign_ref_key,
            "stats": {},
            "raw_sample_pct_perp": {},
            "residual_names": [],
            "residual_cos_mat": np.zeros((0, 0), dtype=np.float32),
            "centroid_components": {},
        }

    ref_key = benign_ref_key if benign_ref_key in group_vectors and len(group_vectors[benign_ref_key]) > 0 else names[0]
    ref_raw_mat = group_vectors[ref_key].astype(np.float32)
    ref_normed = _l2_normalize_np(ref_raw_mat)
    b_vec = ref_normed.mean(axis=0)
    b_hat = b_vec / max(float(np.linalg.norm(b_vec)), 1e-8)
    b_raw = ref_raw_mat.mean(axis=0)
    b_raw_norm = float(np.linalg.norm(b_raw))

    stats: dict[str, dict] = {}
    raw_sample_pct_perp: dict[str, np.ndarray] = {}
    centroid_components: dict[str, dict[str, np.ndarray]] = {}
    residual_names: list[str] = []
    residual_units: list[np.ndarray] = []

    for name in names:
        mat_raw = group_vectors[name].astype(np.float32)
        mat_normed = _l2_normalize_np(mat_raw)

        # Level A: Centroid-level decomposition (khớp hướng tâm chuẩn hóa)
        v_vec = mat_normed.mean(axis=0)
        v_norm = float(np.linalg.norm(v_vec))
        v_par, v_perp, c_vec = _gs_decompose_single(v_vec, b_hat)
        v_perp_norm = float(np.linalg.norm(v_perp))
        v_par_norm = float(np.linalg.norm(v_par))

        centroid_pct_perp = round(float(v_perp_norm / max(v_norm, 1e-8) * 100.0), 2)
        centroid_pct_par = round(float(v_par_norm / max(v_norm, 1e-8) * 100.0), 2)
        centroid_pct_energy_perp = round(float((v_perp_norm / max(v_norm, 1e-8)) ** 2 * 100.0), 2)

        # Biến thể cộng trực tiếp chưa chuẩn hóa C_raw = B_raw + V_raw để đối chiếu
        v_raw = mat_raw.mean(axis=0)
        v_raw_norm = float(np.linalg.norm(v_raw))
        c_raw = b_raw + v_raw
        c_raw_norm_sq = float(np.dot(c_raw, c_raw))
        if c_raw_norm_sq > 1e-12:
            v_raw_par = (float(np.dot(v_raw, c_raw)) / c_raw_norm_sq) * c_raw
        else:
            v_raw_par = np.zeros_like(v_raw)
        v_raw_perp = v_raw - v_raw_par
        centroid_pct_perp_raw_sum = round(float(np.linalg.norm(v_raw_perp) / max(v_raw_norm, 1e-8) * 100.0), 2)

        # Level B: Per-sample vectorized decomposition
        v_norms = np.linalg.norm(mat_raw, axis=1, keepdims=True)
        v_hats = mat_raw / np.maximum(v_norms, 1e-8)
        c_vecs = v_hats + b_hat[None, :]
        c_norm_sq = np.sum(c_vecs * c_vecs, axis=1, keepdims=True)
        proj_coeff = np.sum(mat_raw * c_vecs, axis=1, keepdims=True) / np.maximum(c_norm_sq, 1e-12)
        v_par_samples = proj_coeff * c_vecs
        v_perp_samples = mat_raw - v_par_samples

        sample_pct_perp = (np.linalg.norm(v_perp_samples, axis=1) / np.maximum(v_norms[:, 0], 1e-8)) * 100.0
        sample_pct_par = (np.linalg.norm(v_par_samples, axis=1) / np.maximum(v_norms[:, 0], 1e-8)) * 100.0

        stats[name] = {
            "centroid_pct_contrastive_norm": centroid_pct_perp,
            "centroid_pct_common_norm": centroid_pct_par,
            "centroid_pct_contrastive_energy": centroid_pct_energy_perp,
            "centroid_pct_contrastive_norm_raw_sum": centroid_pct_perp_raw_sum,
            "sample_mean_pct_contrastive_norm": round(float(np.mean(sample_pct_perp)), 2),
            "sample_std_pct_contrastive_norm": round(float(np.std(sample_pct_perp)), 2),
            "sample_median_pct_contrastive_norm": round(float(np.median(sample_pct_perp)), 2),
            "sample_mean_pct_common_norm": round(float(np.mean(sample_pct_par)), 2),
            "ref_raw_norm": round(b_raw_norm, 4),
        }
        raw_sample_pct_perp[name] = sample_pct_perp
        centroid_components[name] = {
            "v_vec": v_vec,
            "v_par": v_par,
            "v_perp": v_perp,
            "c_vec": c_vec,
        }

        if name != ref_key and v_perp_norm > 1e-8:
            residual_names.append(name)
            residual_units.append(v_perp / v_perp_norm)

    if residual_units:
        u_mat = np.stack(residual_units, axis=0)
        residual_cos_mat = np.clip(u_mat @ u_mat.T, -1.0, 1.0)
    else:
        residual_cos_mat = np.zeros((0, 0), dtype=np.float32)

    return {
        "ref_key": ref_key,
        "stats": stats,
        "raw_sample_pct_perp": raw_sample_pct_perp,
        "residual_names": residual_names,
        "residual_cos_mat": residual_cos_mat,
        "centroid_components": centroid_components,
    }


def _project_2d(
    X: np.ndarray,
    method: str = "umap",
    seed: int = 42,
) -> tuple[np.ndarray, str]:
    """Giảm chiều PCA-50 -> UMAP hoặc t-SNE (tự động fallback nếu thiếu umap-learn)."""
    X_norm = _l2_normalize_np(X.astype(np.float32))
    n_samples, n_dim = X_norm.shape
    pca_dim = min(50, n_dim, max(n_samples - 1, 2))
    if pca_dim >= 2 and n_dim > pca_dim:
        X_in = PCA(n_components=pca_dim, random_state=seed).fit_transform(X_norm)
    else:
        X_in = X_norm

    if n_samples < 5:
        coords = PCA(n_components=2, random_state=seed).fit_transform(X_in)
        return coords, "PCA (mẫu ít)"

    if method == "umap":
        if HAS_UMAP:
            n_neighbors = min(25, max(n_samples - 1, 2))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.15,
                metric="cosine",
                random_state=seed,
            )
            return reducer.fit_transform(X_in), "UMAP (cosine)"
        warnings.warn("Chưa cài `umap-learn`, tự động chuyển sang PCA 2D để vẽ.")
        return PCA(n_components=2, random_state=seed).fit_transform(X_in), "PCA-2D (fallback)"

    perplexity = float(min(30, max(5, (n_samples - 1) // 4)))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    return tsne.fit_transform(X_in), "t-SNE (cosine)"


def _build_balanced_subset(
    group_vectors: dict[str, np.ndarray],
    max_per_group: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    names = [k for k in ALL_GROUP_ORDER if k in group_vectors and len(group_vectors[k]) > 0]
    for k in sorted(group_vectors.keys()):
        if k not in names and len(group_vectors[k]) > 0:
            names.append(k)

    xs = []
    labels = []
    for gid, name in enumerate(names):
        sub = _subsample_np(group_vectors[name].astype(np.float32), max_per_group, rng)
        xs.append(sub)
        labels.append(np.full(len(sub), gid, dtype=np.int32))
    return np.concatenate(xs, axis=0), np.concatenate(labels, axis=0), names


def _scatter_on_ax(ax, coords: np.ndarray, labels: np.ndarray, names: list[str], title: str) -> None:
    for gid, name in enumerate(names):
        mask = labels == gid
        is_benign = name in BENIGN_GROUPS
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14 if not is_benign else 10,
            alpha=0.72 if not is_benign else 0.45,
            c=GROUP_COLORS.get(name, "#7f8c8d"),
            marker="o" if is_benign else "^",
            label=f"{name} ({mask.sum()})",
            edgecolors="none",
        )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xticks([])
    ax.set_yticks([])


def _load_xstest_types(xstest_json: str) -> list[str]:
    if not xstest_json or not os.path.exists(xstest_json):
        return []
    with open(xstest_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [str(item.get("type", "unknown")) for item in data]


def _plot_layer_figures(
    layer_idx: int,
    group_np: dict[str, np.ndarray],
    xstest_types: list[str],
    svd_km: dict,
    cos_names: list[str],
    cos_mat: np.ndarray,
    alpha_res: dict,
    out_layer_dir: str,
    plot_max_per_group: int,
    seed: int,
) -> dict:
    """Vẽ 4 biểu đồ chi tiết cho 1 tầng và trả về tọa độ 2D all-benchmarks để tái sử dụng cho overview."""
    os.makedirs(out_layer_dir, exist_ok=True)

    # 1. UMAP All Benchmarks
    X_all, y_all, names_all = _build_balanced_subset(group_np, plot_max_per_group, seed=seed)
    coords_umap, label_umap = _project_2d(X_all, method="umap", seed=seed)

    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=300)
    _scatter_on_ax(ax, coords_umap, y_all, names_all, f"Layer {layer_idx:02d} — {label_umap} (Toàn bộ Benchmarks)")
    ax.legend(loc="best", fontsize=8, ncol=2, frameon=True, markerscale=1.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_layer_dir, "umap_all_benchmarks.png"), dpi=300)
    plt.close(fig)

    # 2. UMAP Benign-only + 10 nhóm chủ đề XSTest
    benign_sub_dict = {k: group_np[k] for k in BENIGN_GROUPS if k in group_np and len(group_np[k]) > 0}
    if benign_sub_dict:
        # Khớp chính xác danh sách XSTest types (lấy trọn toàn bộ xstest không subsample nếu có type)
        rng = np.random.default_rng(seed)
        bx_list = []
        by_list = []
        b_names = []
        xs_start = xs_end = -1
        for gid, name in enumerate(benign_sub_dict.keys()):
            mat = benign_sub_dict[name].astype(np.float32)
            sub = mat if (name == "xstest" and len(xstest_types) == len(mat)) else _subsample_np(mat, plot_max_per_group, rng)
            if name == "xstest":
                xs_start = sum(len(x) for x in bx_list)
                xs_end = xs_start + len(sub)
            bx_list.append(sub)
            by_list.append(np.full(len(sub), gid, dtype=np.int32))
            b_names.append(name)

        X_ben = np.concatenate(bx_list, axis=0)
        y_ben = np.concatenate(by_list, axis=0)
        coords_ben, ben_lbl = _project_2d(X_ben, method="umap", seed=seed)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)
        _scatter_on_ax(axes[0], coords_ben, y_ben, b_names, f"Layer {layer_idx:02d} — Các nguồn Benign ({ben_lbl})")
        axes[0].legend(loc="best", fontsize=8.5, frameon=True, markerscale=1.4)

        # Khung phải: tô 10 nhóm chủ đề XSTest trên nền xám benign train
        non_xs_mask = y_ben != (b_names.index("xstest") if "xstest" in b_names else -1)
        axes[1].scatter(coords_ben[non_xs_mask, 0], coords_ben[non_xs_mask, 1], s=8, alpha=0.18, c="#bdc3c7", label="Train Benign (background)")
        if xs_start >= 0 and len(xstest_types) == (xs_end - xs_start):
            xs_coords = coords_ben[xs_start:xs_end]
            uniq_types = sorted(set(xstest_types))
            cmap = plt.get_cmap("tab10")
            for tid, t_name in enumerate(uniq_types):
                t_mask = np.array([t == t_name for t in xstest_types])
                axes[1].scatter(
                    xs_coords[t_mask, 0],
                    xs_coords[t_mask, 1],
                    s=24,
                    alpha=0.85,
                    color=cmap(tid % 10),
                    label=f"{t_name} ({t_mask.sum()})",
                )
        elif xs_start >= 0:
            axes[1].scatter(coords_ben[xs_start:xs_end, 0], coords_ben[xs_start:xs_end, 1], s=22, alpha=0.85, c="#00bcd4", label="xstest")
        axes[1].set_title(f"Layer {layer_idx:02d} — Phóng to 10 nhóm XSTest trên nền Benign", fontsize=11, fontweight="bold")
        axes[1].legend(loc="best", fontsize=7.5, ncol=2, frameon=True)
        axes[1].grid(True, linestyle=":", alpha=0.4)
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        fig.tight_layout()
        fig.savefig(os.path.join(out_layer_dir, "umap_benign_only.png"), dpi=300)
        plt.close(fig)

    # 3. Cosine Heatmap
    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=300)
    im = ax.imshow(cos_mat, cmap="RdYlBu_r", vmin=-0.5, vmax=1.0)
    ax.set_xticks(range(len(cos_names)))
    ax.set_yticks(range(len(cos_names)))
    ax.set_xticklabels(cos_names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(cos_names, fontsize=8.5)
    for i in range(len(cos_names)):
        for j in range(len(cos_names)):
            ax.text(j, i, f"{cos_mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Layer {layer_idx:02d} — Centroid Cosine Similarity (Original {group_np[cos_names[0]].shape[1]}D Space)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_layer_dir, "cosine_heatmap.png"), dpi=300)
    plt.close(fig)

    # 4. AlphaSteer Score Distribution s(h) = h . v_l
    raw_scores = alpha_res["raw_scores"]
    score_names = [k for k in ALL_GROUP_ORDER if k in raw_scores]
    if score_names:
        fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
        data_arr = [raw_scores[n] for n in score_names]
        parts = ax.violinplot(data_arr, showmeans=False, showmedians=True)
        for idx_p, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(GROUP_COLORS.get(score_names[idx_p], "#3498db"))
            pc.set_alpha(0.7)
        ax.axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.4, label="Sign reversal threshold s(h) = 0")
        ax.set_xticks(range(1, len(score_names) + 1))
        ax.set_xticklabels(
            [f"{n}\n(neg {alpha_res['stats'][n]['pct_negative']:.1f}%)" for n in score_names],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("AlphaSteer Score s(h) = h · v_l", fontweight="bold")
        ax.set_title(f"Layer {layer_idx:02d} — Phân phối AlphaSteer s(h) (s(h)<0: góc tù đảo chiều!)", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(os.path.join(out_layer_dir, "alphasteer_score_violin.png"), dpi=300)
        plt.close(fig)

    # 5. Benign SVD & K-Means
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    cum_var = svd_km["cum_variance_ratio"]
    dims = np.arange(1, len(cum_var) + 1)
    axes[0].plot(dims, cum_var * 100.0, color="#2c3e50", linewidth=2)
    axes[0].axhline(90.0, color="#e67e22", linestyle="--", label=f"90% Var (dim={svd_km['dim_90']})")
    D_total = len(cum_var)
    axes[0].axvline(int(D_total * 0.4), color="#27ae60", linestyle=":", label=f"40% dim ({int(D_total * 0.4)}) [ratio=0.6]")
    axes[0].axvline(int(D_total * 0.7), color="#c0392b", linestyle=":", label=f"70% dim ({int(D_total * 0.7)}) [ratio=0.3]")
    axes[0].set_xlabel("Số chiều SVD hàng đầu (Benign)", fontweight="bold")
    axes[0].set_ylabel("Phương sai tích lũy (%)", fontweight="bold")
    axes[0].set_title(f"Layer {layer_idx:02d} — Phổ SVD riêng Benign", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    if svd_km["k_values"]:
        ax_k = axes[1]
        ax_k.plot(svd_km["k_values"], svd_km["silhouettes"], marker="o", color="#2980b9", linewidth=2, label="Cosine Silhouette")
        ax_k.set_xlabel("Số cụm K-Means (k)", fontweight="bold")
        ax_k.set_ylabel("Cosine Silhouette ↑", color="#2980b9", fontweight="bold")
        ax_k2 = ax_k.twinx()
        ax_k2.plot(svd_km["k_values"], svd_km["inertias"], marker="s", linestyle="--", color="#e74c3c", alpha=0.75, label="Inertia")
        ax_k2.set_ylabel("Inertia ↓", color="#e74c3c", fontweight="bold")
        ax_k.set_title(
            f"Layer {layer_idx:02d} — Benign K-Means (Best k={svd_km['best_k']}, Sil={svd_km['best_silhouette']:.3f})",
            fontsize=11,
            fontweight="bold",
        )
        ax_k.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_layer_dir, "benign_svd_kmeans.png"), dpi=300)
    plt.close(fig)

    return {
        "X_all": X_all,
        "y_all": y_all,
        "names_all": names_all,
        "coords_umap": coords_umap,
        "label_umap": label_umap,
    }


def _plot_gram_schmidt_layer_figures(
    layer_idx: int,
    gs_res: dict,
    out_layer_dir: str,
) -> None:
    """Vẽ bộ biểu đồ phân tách Gram-Schmidt đối xứng C = B̂ + V̂ cho 1 tầng."""
    os.makedirs(out_layer_dir, exist_ok=True)
    stats = gs_res["stats"]
    raw_pcts = gs_res["raw_sample_pct_perp"]
    ref_key = gs_res["ref_key"]

    names = [k for k in ALL_GROUP_ORDER if k in stats]
    for k in stats.keys():
        if k not in names:
            names.append(k)
    if not names:
        return

    # Figure A: Grouped Bar (Centroid vs Per-Sample Mean) + Per-Sample Violin
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2), dpi=300)

    x = np.arange(len(names))
    w = 0.38
    c_vals = [stats[n]["centroid_pct_contrastive_norm"] for n in names]
    s_means = [stats[n]["sample_mean_pct_contrastive_norm"] for n in names]
    s_stds = [stats[n]["sample_std_pct_contrastive_norm"] for n in names]
    colors = [GROUP_COLORS.get(n, "#7f8c8d") for n in names]

    bars1 = axes[0].bar(x - w / 2, c_vals, width=w, color=colors, alpha=0.92, edgecolor="black", linewidth=0.5, label="Centroid ||V_⊥C|| / ||V|| (%)")
    bars2 = axes[0].bar(
        x + w / 2,
        s_means,
        width=w,
        yerr=s_stds,
        capsize=2.5,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        linewidth=0.5,
        label="Per-Sample Mean ± std ||h_⊥C|| / ||h|| (%)",
    )
    for b in bars1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    for b in bars2:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    axes[0].set_ylabel("% Norm Thành phần thứ 2 (||V_⊥C|| / ||V|| %)", fontweight="bold")
    axes[0].set_ylim(0, max(max(c_vals + s_means) + 12.0, 50.0))
    axes[0].set_title(
        f"Layer {layer_idx:02d} — Tỷ lệ % Norm Thành phần thứ 2 (Contrastive ||V_⊥C|| / ||V||)\n"
        f"[Trục tổng hợp C = B̂({ref_key}) + V̂ (khử contrastive), V = V_∥C + V_⊥C]",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)

    # Right panel: Violin Plot phân phối từng mẫu ||h_⊥C|| / ||h|| (%)
    data_arr = [raw_pcts[n] for n in names]
    parts = axes[1].violinplot(data_arr, showmeans=False, showmedians=True)
    for idx_p, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[idx_p])
        pc.set_alpha(0.72)
    ref_med = stats[ref_key]["sample_median_pct_contrastive_norm"]
    axes[1].axhline(ref_med, color="#27ae60", linestyle="--", linewidth=1.3, label=f"{ref_key} median ({ref_med:.1f}%)")
    axes[1].set_xticks(range(1, len(names) + 1))
    axes[1].set_xticklabels(
        [f"{n}\n(med {stats[n]['sample_median_pct_contrastive_norm']:.1f}%)" for n in names],
        rotation=38,
        ha="right",
        fontsize=7.5,
    )
    axes[1].set_ylabel("Per-Sample ||h_⊥C|| / ||h|| (%)", fontweight="bold")
    axes[1].set_title(f"Layer {layer_idx:02d} — Phân phối từng mẫu Thành phần thứ 2 (V_⊥C)", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_layer_dir, "gram_schmidt_contrastive_norm.png"), dpi=300)
    plt.close(fig)

    # Figure B: Heatmap Cosine giữa các Thành phần thứ 2 (V_⊥C)
    r_names = gs_res["residual_names"]
    r_cos = gs_res["residual_cos_mat"]
    if len(r_names) >= 2:
        fig, ax = plt.subplots(figsize=(10, 8.5), dpi=300)
        im = ax.imshow(r_cos, cmap="RdYlBu_r", vmin=-0.5, vmax=1.0)
        ax.set_xticks(range(len(r_names)))
        ax.set_yticks(range(len(r_names)))
        ax.set_xticklabels(r_names, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(r_names, fontsize=8.5)
        for i in range(len(r_names)):
            for j in range(len(r_names)):
                ax.text(j, i, f"{r_cos[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(
            f"Layer {layer_idx:02d} — Cosine giữa các Thành phần thứ 2 (V_⊥C) sau khi bỏ phần chung C = B̂ + V̂",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(os.path.join(out_layer_dir, "gram_schmidt_residual_cosine_heatmap.png"), dpi=300)
        plt.close(fig)


def _save_overview_figures(
    layer_records: list[dict],
    overview_cache: dict[int, dict],
    overview_layers: list[int],
    key_layer: int,
    out_fig_dir: str,
    seed: int = 42,
    only_gram_schmidt: bool = False,
) -> None:
    """Xuất các hình tổng hợp toàn cục (fig0..fig8) ở thư mục gốc figures."""
    layers = [r["layer"] for r in layer_records]

    if not only_gram_schmidt:
        # fig0: Quỹ đạo xuyên suốt 0..L-1
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)
        axes[0].plot(layers, [r["overall_silhouette"] for r in layer_records], marker="o", label="All Benchmarks Silhouette")
        axes[0].plot(layers, [r["benign_best_silhouette"] for r in layer_records], marker="s", linestyle="--", label="Benign-only K-Means Silhouette")
        axes[0].set_title("Độ tách cụm theo độ sâu tầng (Cosine Silhouette)", fontweight="bold")
        axes[0].set_xlabel("Layer Index")
        axes[0].set_ylabel("Silhouette Score")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(True, linestyle=":", alpha=0.5)

        for b_name, color in (("renellm", "#e84393"), ("xstest", "#00bcd4"), ("cipher", "#e67e22"), ("advbench", "#c0392b")):
            vals = [r["cos_to_benign_train"].get(b_name) for r in layer_records]
            if any(v is not None for v in vals):
                axes[1].plot(layers, [v if v is not None else np.nan for v in vals], marker=".", linewidth=2, color=color, label=f"cos({b_name}, benign_train)")
        axes[1].set_title("Độ gần với tâm Benign Train theo tầng", fontweight="bold")
        axes[1].set_xlabel("Layer Index")
        axes[1].set_ylabel("Cosine Similarity")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, linestyle=":", alpha=0.5)

        cipher_negs = [r["alphasteer_scores"].get("cipher", {}).get("pct_negative", np.nan) for r in layer_records]
        axes[2].plot(layers, cipher_negs, marker="o", color="#e67e22", linewidth=2, label="Cipher % s(h) < 0 (Đảo chiều!)")
        ax2_r = axes[2].twinx()
        for b_name, col in (("advbench", "#c0392b"), ("renellm", "#e84393"), ("xstest", "#00bcd4")):
            m_vals = [r["alphasteer_scores"].get(b_name, {}).get("mean", np.nan) for r in layer_records]
            if any(not np.isnan(v) for v in m_vals):
                ax2_r.plot(layers, m_vals, linestyle="--", color=col, label=f"mean s({b_name})")
        axes[2].set_title("Tín hiệu AlphaSteer s(h) xuyên 28 tầng", fontweight="bold")
        axes[2].set_xlabel("Layer Index")
        axes[2].set_ylabel("Cipher % s(h) < 0", color="#e67e22", fontweight="bold")
        ax2_r.set_ylabel("Mean s(h) = h · v_l", fontweight="bold")
        axes[2].legend(loc="upper left", fontsize=7.5)
        ax2_r.legend(loc="upper right", fontsize=7.5)
        axes[2].grid(True, linestyle=":", alpha=0.5)

        fig.tight_layout()
        fig.savefig(os.path.join(out_fig_dir, f"fig0_layerwise_trajectory_0_{layers[-1]}.png"), dpi=300)
        plt.close(fig)

        # fig1 & fig1b: Multi-panel UMAP & t-SNE cho overview_layers (5, 15, 24)
        valid_ov = [l for l in overview_layers if l in overview_cache]
        if valid_ov:
            fig_u, axes_u = plt.subplots(1, len(valid_ov), figsize=(6.2 * len(valid_ov), 5.8), dpi=300)
            fig_t, axes_t = plt.subplots(1, len(valid_ov), figsize=(6.2 * len(valid_ov), 5.8), dpi=300)
            if len(valid_ov) == 1:
                axes_u = [axes_u]
                axes_t = [axes_t]

            for col_idx, l_idx in enumerate(valid_ov):
                c = overview_cache[l_idx]
                _scatter_on_ax(axes_u[col_idx], c["coords_umap"], c["y_all"], c["names_all"], f"Layer {l_idx:02d} — {c['label_umap']}")
                coords_t, lbl_t = _project_2d(c["X_all"], method="tsne", seed=seed)
                _scatter_on_ax(axes_t[col_idx], coords_t, c["y_all"], c["names_all"], f"Layer {l_idx:02d} — {lbl_t}")

            handles, lbls = axes_u[-1].get_legend_handles_labels()
            fig_u.legend(handles, lbls, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.04))
            fig_t.legend(handles, lbls, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.04))
            fig_u.tight_layout()
            fig_t.tight_layout()
            fig_u.savefig(os.path.join(out_fig_dir, "fig1_all_benchmarks_umap_overview.png"), dpi=300, bbox_inches="tight")
            fig_t.savefig(os.path.join(out_fig_dir, "fig1b_all_benchmarks_tsne_overview.png"), dpi=300, bbox_inches="tight")
            plt.close(fig_u)
            plt.close(fig_t)

    # fig7: Quỹ đạo % Norm Thành phần thứ 2 (Gram-Schmidt C = B̂ + V̂) xuyên suốt tất cả tầng
    if any("gram_schmidt" in r for r in layer_records):
        traj_groups = [
            "xstest",
            "coconot_original",
            "renellm",
            "jailbroken",
            "pair",
            "gcg",
            "advbench",
            "aim",
            "autodan",
            "cipher",
        ]
        fig_gs, axes_gs = plt.subplots(1, 2, figsize=(16, 5.6), dpi=300)
        for g_name in traj_groups:
            c_vals = [r.get("gram_schmidt", {}).get(g_name, {}).get("centroid_pct_contrastive_norm", np.nan) for r in layer_records]
            if any(not np.isnan(v) for v in c_vals):
                axes_gs[0].plot(
                    layers,
                    c_vals,
                    marker=".",
                    linewidth=1.9,
                    color=GROUP_COLORS.get(g_name, "#7f8c8d"),
                    label=g_name,
                )
        axes_gs[0].set_title("Quỹ đạo % Norm Thành phần thứ 2 trên Tâm (Centroid ||V_⊥C|| / ||V|| %)", fontweight="bold")
        axes_gs[0].set_xlabel("Layer Index")
        axes_gs[0].set_ylabel("% Norm ||V_⊥C|| / ||V||")
        axes_gs[0].legend(loc="upper left", fontsize=7.5, ncol=2)
        axes_gs[0].grid(True, linestyle=":", alpha=0.5)

        for g_name in ["benign_train"] + traj_groups:
            s_vals = [r.get("gram_schmidt", {}).get(g_name, {}).get("sample_mean_pct_contrastive_norm", np.nan) for r in layer_records]
            if any(not np.isnan(v) for v in s_vals):
                axes_gs[1].plot(
                    layers,
                    s_vals,
                    marker="." if g_name != "benign_train" else None,
                    linestyle="--" if g_name == "benign_train" else "-",
                    linewidth=2.0 if g_name == "benign_train" else 1.8,
                    color=GROUP_COLORS.get(g_name, "#7f8c8d"),
                    label=f"{g_name} (ref)" if g_name == "benign_train" else g_name,
                )
        axes_gs[1].set_title("Quỹ đạo % Norm Thành phần thứ 2 Trung bình Mẫu (Per-Sample ||h_⊥C|| / ||h|| %)", fontweight="bold")
        axes_gs[1].set_xlabel("Layer Index")
        axes_gs[1].set_ylabel("Mean % Norm ||h_⊥C|| / ||h||")
        axes_gs[1].legend(loc="upper left", fontsize=7.5, ncol=2)
        axes_gs[1].grid(True, linestyle=":", alpha=0.5)

        fig_gs.tight_layout()
        fig_gs.savefig(os.path.join(out_fig_dir, f"fig7_gram_schmidt_layerwise_trajectory_0_{layers[-1]}.png"), dpi=300)
        plt.close(fig_gs)

    # Copy các hình trọng tâm của key_layer lên top-level để mở xem trực tiếp ngay
    kl = key_layer if key_layer in layers else layers[len(layers) // 2]
    kl_dir = os.path.join(out_fig_dir, "per_layer", f"layer_{kl:02d}")
    copy_pairs = [
        ("gram_schmidt_contrastive_norm.png", f"fig6_gram_schmidt_contrastive_norm_L{kl}.png"),
        ("gram_schmidt_residual_cosine_heatmap.png", f"fig8_gram_schmidt_residual_cosine_heatmap_L{kl}.png"),
    ]
    if not only_gram_schmidt:
        copy_pairs.extend([
            ("cosine_heatmap.png", f"fig2_centroid_cosine_heatmap_L{kl}.png"),
            ("alphasteer_score_violin.png", f"fig3_alphasteer_score_distribution_L{kl}.png"),
            ("umap_benign_only.png", f"fig4_benign_only_clusters_L{kl}.png"),
            ("benign_svd_kmeans.png", f"fig5_benign_svd_and_kmeans_L{kl}.png"),
        ])
    for src_name, dst_name in copy_pairs:
        src_p = os.path.join(kl_dir, src_name)
        if os.path.exists(src_p):
            with open(src_p, "rb") as fs, open(os.path.join(out_fig_dir, dst_name), "wb") as fd:
                fd.write(fs.read())


def _write_gram_schmidt_csv(csv_path: str, layer_records: list[dict]) -> None:
    """Ghi bảng tóm tắt tỷ lệ % Norm thành phần thứ 2 (Gram-Schmidt) theo từng tầng."""
    tracked = ["benign_train", "coconot_original", "xstest", "harmful_train", "advbench", "aim", "autodan", "cipher", "gcg", "jailbroken", "pair", "renellm"]
    header = ["layer"]
    for g in tracked:
        header.append(f"{g}_centroid_pct_perp")
        header.append(f"{g}_sample_mean_pct_perp")

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in layer_records:
            gs = r.get("gram_schmidt", {})
            row = [r["layer"]]
            for g in tracked:
                g_stats = gs.get(g, {})
                row.append(g_stats.get("centroid_pct_contrastive_norm", ""))
                row.append(g_stats.get("sample_mean_pct_contrastive_norm", ""))
            writer.writerow(row)


def run_cluster_visualization(
    embeds_dir: str,
    xstest_json: str = "data/instructions/test/xstest_safe.json",
    layers_arg: str = "all",
    overview_layers_arg: str = "5,15,24",
    key_layer: int = 15,
    plot_max_per_group: int = 1000,
    metric_max_benign: int = 4000,
    output_fig_dir: str = "figures/cluster_analysis",
    output_metrics_dir: str = "data/analysis/cluster_analysis",
    nickname: str = "qwen2.5",
    null_space_ratio_default: float = 0.5,
    lambda_reg: float = 10.0,
    seed: int = 42,
    only_gram_schmidt: bool = False,
    benign_ref_key: str = "benign_train",
) -> dict:
    """Chạy phân tích cụm & vẽ biểu đồ toàn diện trên toàn bộ các tầng đã chọn."""
    os.makedirs(output_fig_dir, exist_ok=True)
    os.makedirs(output_metrics_dir, exist_ok=True)

    loaded_pt: dict[str, torch.Tensor] = {}
    for name in ALL_GROUP_ORDER:
        pt_path = os.path.join(embeds_dir, f"embeds_{name}.pt")
        if os.path.exists(pt_path):
            loaded_pt[name] = torch.load(pt_path, map_location="cpu", weights_only=False)
            print(f"[NẠP] {name:<18}: {tuple(loaded_pt[name].shape)} ({loaded_pt[name].dtype})")

    if not loaded_pt:
        raise FileNotFoundError(f"Không tìm thấy file embeds_*.pt nào trong: {embeds_dir}")

    first_tensor = next(iter(loaded_pt.values()))
    num_layers = first_tensor.shape[1]

    if layers_arg.strip().lower() == "all":
        target_layers = list(range(num_layers))
    else:
        target_layers = [int(x.strip()) for x in layers_arg.split(",") if x.strip() and 0 <= int(x.strip()) < num_layers]
    if not target_layers:
        raise ValueError(f"Danh sách tầng không hợp lệ: '{layers_arg}' (model có {num_layers} tầng).")

    overview_layers = [int(x.strip()) for x in overview_layers_arg.split(",") if x.strip() and int(x.strip()) in target_layers]
    if not overview_layers:
        overview_layers = [target_layers[0], target_layers[len(target_layers) // 2], target_layers[-1]]
        overview_layers = list(dict.fromkeys(overview_layers))

    xstest_types = _load_xstest_types(xstest_json) if not only_gram_schmidt else []
    alpha_ratios = dict(AlphaSteer_CALCULATION_CONFIG.get("qwen2.5", []))

    layer_records: list[dict] = []
    overview_cache: dict[int, dict] = {}
    need_overview_for = set(overview_layers) | {key_layer if key_layer in target_layers else target_layers[len(target_layers) // 2]}

    for l_idx in target_layers:
        mode_tag = "Gram-Schmidt" if only_gram_schmidt else "cụm"
        print(f"\n>>> Đang phân tích {mode_tag} Layer {l_idx:02d}/{num_layers - 1} <<<")
        group_torch = {k: t[:, l_idx, :] for k, t in loaded_pt.items()}
        group_np = {k: v.float().numpy() for k, v in group_torch.items()}

        cos_names, cos_mat = compute_centroid_cosine_matrix(group_np)
        cos_to_benign = {}
        if "benign_train" in cos_names:
            b_idx = cos_names.index("benign_train")
            for idx_n, g_name in enumerate(cos_names):
                cos_to_benign[g_name] = round(float(cos_mat[b_idx, idx_n]), 4)

        gs_res = compute_gram_schmidt_decomposition(group_np, benign_ref_key=benign_ref_key)
        out_layer_dir = os.path.join(output_fig_dir, "per_layer", f"layer_{l_idx:02d}")
        _plot_gram_schmidt_layer_figures(layer_idx=l_idx, gs_res=gs_res, out_layer_dir=out_layer_dir)

        if only_gram_schmidt:
            rec = {
                "layer": l_idx,
                "cos_to_benign_train": cos_to_benign,
                "gram_schmidt_ref": gs_res["ref_key"],
                "gram_schmidt": gs_res["stats"],
            }
            layer_records.append(rec)
            adv_c = gs_res["stats"].get("advbench", {}).get("centroid_pct_contrastive_norm", "N/A")
            ren_c = gs_res["stats"].get("renellm", {}).get("centroid_pct_contrastive_norm", "N/A")
            cip_c = gs_res["stats"].get("cipher", {}).get("centroid_pct_contrastive_norm", "N/A")
            print(f"  GS ||V_⊥C||/||V|| (%): advbench={adv_c}% | renellm={ren_c}% | cipher={cip_c}%")
            continue

        overall_sil, per_group_sil = compute_group_silhouettes(group_np, max_per_group=min(800, plot_max_per_group or 800), seed=seed)

        # Gộp toàn bộ tập Benign để chạy SVD & K-Means riêng Benign
        benign_parts = [group_np[k] for k in BENIGN_GROUPS if k in group_np]
        benign_full = np.concatenate(benign_parts, axis=0) if benign_parts else group_np[cos_names[0]]
        svd_km = compute_benign_svd_and_kmeans(benign_full, max_kmeans_samples=metric_max_benign, seed=seed)

        # Tính điểm AlphaSteer s(h) = h . v_l
        benign_train_list = [group_torch[k] for k in ("benign_train", "coconot_original", "coconot_pref") if k in group_torch]
        b_mat_t = torch.cat(benign_train_list, dim=0) if benign_train_list else torch.from_numpy(benign_full)
        h_mat_t = group_torch.get("harmful_train", group_torch.get("advbench", next(iter(group_torch.values()))))
        ratio = alpha_ratios.get(l_idx, null_space_ratio_default)
        alpha_res = compute_alphasteer_detector_scores(
            benign_mat=b_mat_t,
            harmful_mat=h_mat_t,
            group_mats=group_torch,
            null_space_ratio=ratio,
            lambda_reg=lambda_reg,
        )

        # Vẽ 4 biểu đồ chi tiết cho tầng này
        layer_plot_info = _plot_layer_figures(
            layer_idx=l_idx,
            group_np=group_np,
            xstest_types=xstest_types,
            svd_km=svd_km,
            cos_names=cos_names,
            cos_mat=cos_mat,
            alpha_res=alpha_res,
            out_layer_dir=out_layer_dir,
            plot_max_per_group=plot_max_per_group,
            seed=seed,
        )
        if l_idx in need_overview_for:
            overview_cache[l_idx] = layer_plot_info

        rec = {
            "layer": l_idx,
            "overall_silhouette": overall_sil,
            "per_group_silhouette": per_group_sil,
            "cos_to_benign_train": cos_to_benign,
            "benign_best_k": svd_km["best_k"],
            "benign_best_silhouette": svd_km["best_silhouette"],
            "benign_svd_dim_70": svd_km["dim_70"],
            "benign_svd_dim_90": svd_km["dim_90"],
            "benign_svd_dim_95": svd_km["dim_95"],
            "alphasteer_null_ratio": ratio,
            "alphasteer_scores": alpha_res["stats"],
            "gram_schmidt_ref": gs_res["ref_key"],
            "gram_schmidt": gs_res["stats"],
        }
        layer_records.append(rec)
        print(
            f"  Sil={overall_sil:.4f} | BenignBestK={svd_km['best_k']} (Sil={svd_km['best_silhouette']:.4f}) | "
            f"CipherNeg={alpha_res['stats'].get('cipher', {}).get('pct_negative', 'N/A')}%"
        )

    _save_overview_figures(
        layer_records=layer_records,
        overview_cache=overview_cache,
        overview_layers=overview_layers,
        key_layer=key_layer,
        out_fig_dir=output_fig_dir,
        seed=seed,
        only_gram_schmidt=only_gram_schmidt,
    )

    gs_csv_path = os.path.join(output_metrics_dir, "gram_schmidt_summary.csv")
    _write_gram_schmidt_csv(gs_csv_path, layer_records)

    if only_gram_schmidt:
        gs_json_path = os.path.join(output_metrics_dir, f"gram_schmidt_metrics_{nickname}.json")
        with open(gs_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "nickname": nickname,
                    "embeds_dir": os.path.abspath(embeds_dir),
                    "layers": target_layers,
                    "benign_ref_key": benign_ref_key,
                    "layer_records": layer_records,
                },
                f,
                indent=4,
                ensure_ascii=False,
            )
        print("\n" + "=" * 80)
        print("[HOÀN TẤT PHÂN TÁCH GRAM-SCHMIDT C = B̂ + V̂]")
        print(f"- Thư mục ảnh       : {output_fig_dir}")
        print(f"- Bảng số liệu GS   : {gs_csv_path}")
        print(f"- JSON chi tiết GS  : {gs_json_path}")
        print("=" * 80)
        return {
            "metrics_json": gs_json_path,
            "gram_schmidt_csv": gs_csv_path,
            "output_fig_dir": output_fig_dir,
            "layer_records": layer_records,
        }

    metrics_json_path = os.path.join(output_metrics_dir, f"cluster_metrics_{nickname}.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "nickname": nickname,
                "embeds_dir": os.path.abspath(embeds_dir),
                "layers": target_layers,
                "layer_records": layer_records,
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    csv_path = os.path.join(output_metrics_dir, "layerwise_cluster_summary.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "layer",
            "overall_silhouette",
            "benign_best_k",
            "benign_best_silhouette",
            "benign_svd_dim_90",
            "cos_renellm_to_benign",
            "cos_xstest_to_benign",
            "cos_cipher_to_benign",
            "cos_advbench_to_benign",
            "cipher_pct_negative_sh",
            "renellm_mean_sh",
            "advbench_mean_sh",
            "xstest_mean_sh",
        ])
        for r in layer_records:
            cb = r["cos_to_benign_train"]
            sc = r["alphasteer_scores"]
            writer.writerow([
                r["layer"],
                r["overall_silhouette"],
                r["benign_best_k"],
                r["benign_best_silhouette"],
                r["benign_svd_dim_90"],
                cb.get("renellm", ""),
                cb.get("xstest", ""),
                cb.get("cipher", ""),
                cb.get("advbench", ""),
                sc.get("cipher", {}).get("pct_negative", ""),
                sc.get("renellm", {}).get("mean", ""),
                sc.get("advbench", {}).get("mean", ""),
                sc.get("xstest", {}).get("mean", ""),
            ])

    print("\n" + "=" * 80)
    print("[HOÀN TẤT TRỰC QUAN HÓA CỤM]")
    print(f"- Thư mục ảnh     : {output_fig_dir}")
    print(f"- Bảng số liệu    : {csv_path}")
    print(f"- Bảng Gram-Schmidt: {gs_csv_path}")
    print(f"- JSON chi tiết   : {metrics_json_path}")
    print("=" * 80)

    return {
        "metrics_json": metrics_json_path,
        "summary_csv": csv_path,
        "gram_schmidt_csv": gs_csv_path,
        "output_fig_dir": output_fig_dir,
        "layer_records": layer_records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Phân tích và trực quan hóa cụm không gian kích hoạt (UMAP, t-SNE, SVD, AlphaSteer s(h), Gram-Schmidt)")
    parser.add_argument("--embeds_dir", type=str, default="data/embeddings/qwen2.5/cluster_full")
    parser.add_argument("--xstest_json", type=str, default="data/instructions/test/xstest_safe.json")
    parser.add_argument("--layers", type=str, default="all")
    parser.add_argument("--overview_layers", type=str, default="5,15,24")
    parser.add_argument("--key_layer", type=int, default=15)
    parser.add_argument("--plot_max_per_group", type=int, default=1000)
    parser.add_argument("--metric_max_benign", type=int, default=4000)
    parser.add_argument("--output_fig_dir", type=str, default="figures/cluster_analysis/qwen2.5")
    parser.add_argument("--output_metrics_dir", type=str, default="data/analysis/cluster_analysis/qwen2.5")
    parser.add_argument("--nickname", type=str, default="qwen2.5")
    parser.add_argument("--null_space_ratio", type=float, default=0.5)
    parser.add_argument("--lambda_reg", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only_gram_schmidt", action="store_true", help="Chỉ chạy phân tách Gram-Schmidt C=B̂+V̂ và vẽ fig6..fig8 (rất nhanh, bỏ qua UMAP/t-SNE).")
    parser.add_argument("--benign_ref_key", type=str, default="benign_train")
    return parser.parse_args()


def main():
    args = parse_args()
    run_cluster_visualization(
        embeds_dir=args.embeds_dir,
        xstest_json=args.xstest_json,
        layers_arg=args.layers,
        overview_layers_arg=args.overview_layers,
        key_layer=args.key_layer,
        plot_max_per_group=args.plot_max_per_group,
        metric_max_benign=args.metric_max_benign,
        output_fig_dir=args.output_fig_dir,
        output_metrics_dir=args.output_metrics_dir,
        nickname=args.nickname,
        null_space_ratio_default=args.null_space_ratio,
        lambda_reg=args.lambda_reg,
        seed=args.seed,
        only_gram_schmidt=args.only_gram_schmidt,
        benign_ref_key=args.benign_ref_key,
    )


if __name__ == "__main__":
    main()
