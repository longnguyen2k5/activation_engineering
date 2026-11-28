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


def _save_overview_figures(
    layer_records: list[dict],
    overview_cache: dict[int, dict],
    overview_layers: list[int],
    key_layer: int,
    out_fig_dir: str,
    seed: int = 42,
) -> None:
    """Xuất các hình tổng hợp toàn cục (fig0..fig5) ở thư mục gốc figures."""
    layers = [r["layer"] for r in layer_records]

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

    # Copy 4 hình trọng tâm của key_layer lên top-level để mở xem trực tiếp ngay
    kl = key_layer if key_layer in layers else layers[len(layers) // 2]
    kl_dir = os.path.join(out_fig_dir, "per_layer", f"layer_{kl:02d}")
    for src_name, dst_name in (
        ("cosine_heatmap.png", f"fig2_centroid_cosine_heatmap_L{kl}.png"),
        ("alphasteer_score_violin.png", f"fig3_alphasteer_score_distribution_L{kl}.png"),
        ("umap_benign_only.png", f"fig4_benign_only_clusters_L{kl}.png"),
        ("benign_svd_kmeans.png", f"fig5_benign_svd_and_kmeans_L{kl}.png"),
    ):
        src_p = os.path.join(kl_dir, src_name)
        if os.path.exists(src_p):
            with open(src_p, "rb") as fs, open(os.path.join(out_fig_dir, dst_name), "wb") as fd:
                fd.write(fs.read())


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

    xstest_types = _load_xstest_types(xstest_json)
    alpha_ratios = dict(AlphaSteer_CALCULATION_CONFIG.get("qwen2.5", []))

    layer_records: list[dict] = []
    overview_cache: dict[int, dict] = {}
    need_overview_for = set(overview_layers) | {key_layer if key_layer in target_layers else target_layers[len(target_layers) // 2]}

    for l_idx in target_layers:
        print(f"\n>>> Đang phân tích cụm Layer {l_idx:02d}/{num_layers - 1} <<<")
        group_torch = {k: t[:, l_idx, :] for k, t in loaded_pt.items()}
        group_np = {k: v.float().numpy() for k, v in group_torch.items()}

        cos_names, cos_mat = compute_centroid_cosine_matrix(group_np)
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
        out_layer_dir = os.path.join(output_fig_dir, "per_layer", f"layer_{l_idx:02d}")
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

        cos_to_benign = {}
        if "benign_train" in cos_names:
            b_idx = cos_names.index("benign_train")
            for idx_n, g_name in enumerate(cos_names):
                cos_to_benign[g_name] = round(float(cos_mat[b_idx, idx_n]), 4)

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
    )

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
    print(f"- Thư mục ảnh  : {output_fig_dir}")
    print(f"- Bảng số liệu : {csv_path}")
    print(f"- JSON chi tiết: {metrics_json_path}")
    print("=" * 80)

    return {
        "metrics_json": metrics_json_path,
        "summary_csv": csv_path,
        "output_fig_dir": output_fig_dir,
        "layer_records": layer_records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Phân tích và trực quan hóa cụm không gian kích hoạt (UMAP, t-SNE, SVD, AlphaSteer s(h))")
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
    )


if __name__ == "__main__":
    main()
