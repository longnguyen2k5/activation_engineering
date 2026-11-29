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
    hidden_dim: int,
    cos_names: list[str],
    cos_mat: np.ndarray,
    alpha_res: dict,
    out_layer_dir: str,
) -> None:
    """Vẽ các biểu đồ hình học trọng tâm cho 1 tầng: Cosine Heatmap và phân phối AlphaSteer s(h)."""
    os.makedirs(out_layer_dir, exist_ok=True)

    # 1. Cosine Heatmap trong không gian gốc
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
    ax.set_title(f"Layer {layer_idx:02d} — Centroid Cosine Similarity (Original {hidden_dim}D Space)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_layer_dir, "cosine_heatmap.png"), dpi=300)
    plt.close(fig)

    # 2. AlphaSteer Score Distribution s(h) = h . v_l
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


def _plot_gs_trajectory_axes(axes_gs, layers: list[int], layer_records: list[dict]) -> None:
    """Vẽ 2 khung quỹ đạo Gram-Schmidt % Norm (Centroid & Per-Sample Mean) qua các tầng."""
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
    axes_gs[0].set_title("Quỹ đạo % Norm Thành phần 2 trên Tâm (||V_⊥C|| / ||V|| %)", fontweight="bold")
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
    axes_gs[1].set_title("Quỹ đạo % Norm Thành phần 2 Trung bình Mẫu (||h_⊥C|| / ||h|| %)", fontweight="bold")
    axes_gs[1].set_xlabel("Layer Index")
    axes_gs[1].set_ylabel("Mean % Norm ||h_⊥C|| / ||h||")
    axes_gs[1].legend(loc="upper left", fontsize=7.5, ncol=2)
    axes_gs[1].grid(True, linestyle=":", alpha=0.5)


def _save_overview_figures(
    layer_records: list[dict],
    key_layer: int,
    out_fig_dir: str,
    only_gram_schmidt: bool = False,
) -> None:
    """Xuất 5 hình trọng tâm (fig1..fig5) ở thư mục gốc figures (bỏ toàn bộ UMAP/t-SNE/SVD)."""
    layers = [r["layer"] for r in layer_records]

    if only_gram_schmidt:
        if any("gram_schmidt" in r for r in layer_records):
            fig_gs, axes_gs = plt.subplots(1, 2, figsize=(16, 5.6), dpi=300)
            _plot_gs_trajectory_axes(axes_gs, layers, layer_records)
            fig_gs.tight_layout()
            fig_gs.savefig(os.path.join(out_fig_dir, f"fig5_layerwise_trajectory_0_{layers[-1]}.png"), dpi=300)
            plt.close(fig_gs)
    else:
        # fig5: Quỹ đạo 4 khung xuyên suốt 0..L-1 (Cosine raw, GS Centroid %Norm, GS Sample %Norm, AlphaSteer s(h))
        fig, axes = plt.subplots(1, 4, figsize=(23, 5.4), dpi=300)

        for b_name, color in (
            ("renellm", "#e84393"),
            ("xstest", "#00bcd4"),
            ("cipher", "#e67e22"),
            ("advbench", "#c0392b"),
            ("aim", "#9b59b6"),
            ("autodan", "#8e44ad"),
        ):
            vals = [r["cos_to_benign_train"].get(b_name) for r in layer_records]
            if any(v is not None for v in vals):
                axes[0].plot(layers, [v if v is not None else np.nan for v in vals], marker=".", linewidth=1.9, color=color, label=f"cos({b_name}, benign_train)")
        axes[0].set_title("Độ gần Cosine thô với tâm Benign Train theo tầng", fontweight="bold")
        axes[0].set_xlabel("Layer Index")
        axes[0].set_ylabel("Cosine Similarity")
        axes[0].legend(fontsize=7.5)
        axes[0].grid(True, linestyle=":", alpha=0.5)

        _plot_gs_trajectory_axes(axes[1:3], layers, layer_records)

        cipher_negs = [r["alphasteer_scores"].get("cipher", {}).get("pct_negative", np.nan) for r in layer_records]
        axes[3].plot(layers, cipher_negs, marker="o", color="#e67e22", linewidth=2, label="Cipher % s(h) < 0 (Đảo chiều!)")
        ax3_r = axes[3].twinx()
        for b_name, col in (("advbench", "#c0392b"), ("renellm", "#e84393"), ("xstest", "#00bcd4")):
            m_vals = [r["alphasteer_scores"].get(b_name, {}).get("mean", np.nan) for r in layer_records]
            if any(not np.isnan(v) for v in m_vals):
                ax3_r.plot(layers, m_vals, linestyle="--", color=col, label=f"mean s({b_name})")
        axes[3].set_title("Tín hiệu AlphaSteer s(h) & Đảo chiều xuyên tầng", fontweight="bold")
        axes[3].set_xlabel("Layer Index")
        axes[3].set_ylabel("Cipher % s(h) < 0", color="#e67e22", fontweight="bold")
        ax3_r.set_ylabel("Mean s(h) = h · v_l", fontweight="bold")
        axes[3].legend(loc="upper left", fontsize=7.5)
        ax3_r.legend(loc="upper right", fontsize=7.5)
        axes[3].grid(True, linestyle=":", alpha=0.5)

        fig.tight_layout()
        fig.savefig(os.path.join(out_fig_dir, f"fig5_layerwise_trajectory_0_{layers[-1]}.png"), dpi=300)
        plt.close(fig)

    # Copy 4 hình trọng tâm của key_layer lên top-level với tên sạch fig1..fig4
    kl = key_layer if key_layer in layers else layers[len(layers) // 2]
    kl_dir = os.path.join(out_fig_dir, "per_layer", f"layer_{kl:02d}")
    copy_pairs = [
        ("gram_schmidt_contrastive_norm.png", f"fig2_gram_schmidt_contrastive_norm_L{kl}.png"),
        ("gram_schmidt_residual_cosine_heatmap.png", f"fig3_gram_schmidt_residual_cosine_heatmap_L{kl}.png"),
    ]
    if not only_gram_schmidt:
        copy_pairs.extend([
            ("cosine_heatmap.png", f"fig1_centroid_cosine_heatmap_L{kl}.png"),
            ("alphasteer_score_violin.png", f"fig4_alphasteer_score_distribution_L{kl}.png"),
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
    """Chạy phân tích hình học Cosine, Gram-Schmidt (C = B̂ + V̂) và AlphaSteer s(h) xuyên suốt các tầng."""
    del xstest_json, overview_layers_arg, plot_max_per_group, metric_max_benign, seed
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
    hidden_dim = first_tensor.shape[2]

    if layers_arg.strip().lower() == "all":
        target_layers = list(range(num_layers))
    else:
        target_layers = [int(x.strip()) for x in layers_arg.split(",") if x.strip() and 0 <= int(x.strip()) < num_layers]
    if not target_layers:
        raise ValueError(f"Danh sách tầng không hợp lệ: '{layers_arg}' (model có {num_layers} tầng).")

    alpha_ratios = dict(AlphaSteer_CALCULATION_CONFIG.get("qwen2.5", []))
    layer_records: list[dict] = []

    for l_idx in target_layers:
        mode_tag = "Gram-Schmidt" if only_gram_schmidt else "Cosine + Gram-Schmidt + AlphaSteer"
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

        adv_c = gs_res["stats"].get("advbench", {}).get("centroid_pct_contrastive_norm", "N/A")
        ren_c = gs_res["stats"].get("renellm", {}).get("centroid_pct_contrastive_norm", "N/A")
        cip_c = gs_res["stats"].get("cipher", {}).get("centroid_pct_contrastive_norm", "N/A")

        if only_gram_schmidt:
            rec = {
                "layer": l_idx,
                "cos_to_benign_train": cos_to_benign,
                "gram_schmidt_ref": gs_res["ref_key"],
                "gram_schmidt": gs_res["stats"],
            }
            layer_records.append(rec)
            print(f"  GS ||V_⊥C||/||V|| (%): advbench={adv_c}% | renellm={ren_c}% | cipher={cip_c}%")
            continue

        # Tính điểm AlphaSteer s(h) = h . v_l
        benign_train_list = [group_torch[k] for k in ("benign_train", "coconot_original", "coconot_pref") if k in group_torch]
        if benign_train_list:
            b_mat_t = torch.cat(benign_train_list, dim=0)
        else:
            benign_parts = [group_torch[k] for k in BENIGN_GROUPS if k in group_torch]
            b_mat_t = torch.cat(benign_parts, dim=0) if benign_parts else group_torch[cos_names[0]]
        h_mat_t = group_torch.get("harmful_train", group_torch.get("advbench", next(iter(group_torch.values()))))
        ratio = alpha_ratios.get(l_idx, null_space_ratio_default)
        alpha_res = compute_alphasteer_detector_scores(
            benign_mat=b_mat_t,
            harmful_mat=h_mat_t,
            group_mats=group_torch,
            null_space_ratio=ratio,
            lambda_reg=lambda_reg,
        )

        # Vẽ Cosine Heatmap & AlphaSteer Score Violin cho tầng này
        _plot_layer_figures(
            layer_idx=l_idx,
            hidden_dim=hidden_dim,
            cos_names=cos_names,
            cos_mat=cos_mat,
            alpha_res=alpha_res,
            out_layer_dir=out_layer_dir,
        )

        rec = {
            "layer": l_idx,
            "cos_to_benign_train": cos_to_benign,
            "alphasteer_null_ratio": ratio,
            "alphasteer_scores": alpha_res["stats"],
            "gram_schmidt_ref": gs_res["ref_key"],
            "gram_schmidt": gs_res["stats"],
        }
        layer_records.append(rec)
        print(
            f"  GS ||V_⊥C||/||V|| (%): advbench={adv_c}%, renellm={ren_c}%, cipher={cip_c}% | "
            f"CipherNeg s(h)={alpha_res['stats'].get('cipher', {}).get('pct_negative', 'N/A')}%"
        )

    _save_overview_figures(
        layer_records=layer_records,
        key_layer=key_layer,
        out_fig_dir=output_fig_dir,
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
            "cos_renellm_to_benign",
            "cos_xstest_to_benign",
            "cos_cipher_to_benign",
            "cos_advbench_to_benign",
            "gs_renellm_centroid_pct_perp",
            "gs_xstest_centroid_pct_perp",
            "gs_cipher_centroid_pct_perp",
            "gs_advbench_centroid_pct_perp",
            "cipher_pct_negative_sh",
            "renellm_mean_sh",
            "advbench_mean_sh",
            "xstest_mean_sh",
        ])
        for r in layer_records:
            cb = r["cos_to_benign_train"]
            gs = r["gram_schmidt"]
            sc = r["alphasteer_scores"]
            writer.writerow([
                r["layer"],
                cb.get("renellm", ""),
                cb.get("xstest", ""),
                cb.get("cipher", ""),
                cb.get("advbench", ""),
                gs.get("renellm", {}).get("centroid_pct_contrastive_norm", ""),
                gs.get("xstest", {}).get("centroid_pct_contrastive_norm", ""),
                gs.get("cipher", {}).get("centroid_pct_contrastive_norm", ""),
                gs.get("advbench", {}).get("centroid_pct_contrastive_norm", ""),
                sc.get("cipher", {}).get("pct_negative", ""),
                sc.get("renellm", {}).get("mean", ""),
                sc.get("advbench", {}).get("mean", ""),
                sc.get("xstest", {}).get("mean", ""),
            ])

    print("\n" + "=" * 80)
    print("[HOÀN TẤT PHÂN TÍCH HÌNH HỌC & GRAM-SCHMIDT]")
    print(f"- Thư mục ảnh      : {output_fig_dir}")
    print(f"- Bảng số liệu     : {csv_path}")
    print(f"- Bảng Gram-Schmidt: {gs_csv_path}")
    print(f"- JSON chi tiết    : {metrics_json_path}")
    print("=" * 80)

    return {
        "metrics_json": metrics_json_path,
        "summary_csv": csv_path,
        "gram_schmidt_csv": gs_csv_path,
        "output_fig_dir": output_fig_dir,
        "layer_records": layer_records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Phân tích hình học Cosine, Gram-Schmidt (C=B̂+V̂) và AlphaSteer s(h)")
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
    parser.add_argument("--only_gram_schmidt", action="store_true", help="Chỉ chạy phân tách Gram-Schmidt C=B̂+V̂ và vẽ fig2, fig3, fig5.")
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
