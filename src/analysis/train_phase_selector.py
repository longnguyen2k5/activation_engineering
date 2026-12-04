"""
src/analysis/train_phase_selector.py
Lựa chọn dải tầng can thiệp hoàn toàn trên TẬP TRAIN (Zero Test-Set Leakage)
và đối sánh song song 2 tiêu chí:
  1. %h từng mẫu của người dùng: ||h_⊥C|| / ||h|| (%) với phân tách đối xứng C = B̂ + ĥ (KHÔNG dùng V).
  2. Fisher Discriminant Ratio: F_1D(l) dọc trục phân tách tuyến tính w_l và F_iso(l) đa chiều cầu.
Cả 2 tiêu chí đều dùng chung thuật toán Hồi quy 3 đoạn thẳng liên tục (Huber / L2) + kiểm định BIC.
"""

from typing import Any
import numpy as np
import torch


def per_sample_h_pct_from_unit_dot(dots: np.ndarray | torch.Tensor) -> np.ndarray:
    """
    Tính chính xác 100 * ||h_⊥C||_2 / ||h||_2 cho từng mẫu từ tích vô hướng ĥ · B̂ = cos(φ).
    Đồng nhất thức hình học chính xác trên toàn [-1, 1]: ||ĥ_⊥C|| / ||ĥ|| = sqrt((1 - ĥ·B̂) / 2) = sin(φ / 2).
    """
    if isinstance(dots, torch.Tensor):
        arr = dots.detach().cpu().float().numpy()
    else:
        arr = np.asarray(dots, dtype=np.float64)
    val = np.clip((1.0 - arr) * 0.5, 0.0, 1.0)
    return 100.0 * np.sqrt(val)


def compute_fisher_1d_and_iso(
    mean_pos: torch.Tensor | np.ndarray,
    mean_neg: torch.Tensor | np.ndarray,
    unit_samples_pos: torch.Tensor | np.ndarray | None = None,
    unit_samples_neg: torch.Tensor | np.ndarray | None = None,
) -> dict[str, float]:
    """
    Tính cả 2 biến thể Fisher Discriminant Ratio trên vector đơn vị ĥ:
      - F_iso (100% mẫu, từ 2 vector mean): ||μ+ - μ-||² / ((1 - ||μ+||²) + (1 - ||μ-||²))
      - F_1D  (dọc đúng trục phân tách w = normalize(μ+ - μ-)):
              (μ_z+ - μ_z-)² / (Var(z+) + Var(z-)) với z = ĥ · w.
    """
    mp = mean_pos.detach().cpu().float().numpy() if isinstance(mean_pos, torch.Tensor) else np.asarray(mean_pos, dtype=np.float64)
    mn = mean_neg.detach().cpu().float().numpy() if isinstance(mean_neg, torch.Tensor) else np.asarray(mean_neg, dtype=np.float64)
    mp = mp.astype(np.float64)
    mn = mn.astype(np.float64)

    diff = mp - mn
    diff_norm_sq = float(np.dot(diff, diff))
    var_iso_pos = max(1e-8, 1.0 - float(np.dot(mp, mp)))
    var_iso_neg = max(1e-8, 1.0 - float(np.dot(mn, mn)))
    f_iso = diff_norm_sq / (var_iso_pos + var_iso_neg)

    f_1d = f_iso
    sep_1d = float(np.sqrt(diff_norm_sq))
    std_1d_pos = 0.0
    std_1d_neg = 0.0

    if unit_samples_pos is not None and unit_samples_neg is not None and diff_norm_sq > 1e-12:
        sp = unit_samples_pos.detach().cpu().float().numpy() if isinstance(unit_samples_pos, torch.Tensor) else np.asarray(unit_samples_pos, dtype=np.float64)
        sn = unit_samples_neg.detach().cpu().float().numpy() if isinstance(unit_samples_neg, torch.Tensor) else np.asarray(unit_samples_neg, dtype=np.float64)
        if len(sp) > 1 and len(sn) > 1:
            w = diff / np.sqrt(diff_norm_sq)
            zp = sp.astype(np.float64) @ w
            zn = sn.astype(np.float64) @ w
            mu_zp = float(np.mean(zp))
            mu_zn = float(np.mean(zn))
            var_zp = float(np.var(zp, ddof=1))
            var_zn = float(np.var(zn, ddof=1))
            denom = max(var_zp + var_zn, 1e-8)
            f_1d = ((mu_zp - mu_zn) ** 2) / denom
            sep_1d = abs(mu_zp - mu_zn)
            std_1d_pos = float(np.sqrt(max(var_zp, 0.0)))
            std_1d_neg = float(np.sqrt(max(var_zn, 0.0)))

    return {
        "fisher_1d": float(f_1d),
        "fisher_iso": float(f_iso),
        "sep_1d": float(sep_1d),
        "std_1d_pos": float(std_1d_pos),
        "std_1d_neg": float(std_1d_neg),
    }


def _design_matrix(xs: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    cols = [np.ones_like(xs), xs]
    for k in knots:
        cols.append(np.maximum(0.0, xs - float(k)))
    return np.column_stack(cols)


def _solve_ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    sse = float(np.sum((y - pred) ** 2))
    return coef, pred, sse


def _solve_huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Khớp IRLS Huber Loss để đường hồi quy không bị kéo lệch bởi 1 điểm ngoại lai ở đầu/cuối."""
    coef, pred, _ = _solve_ols(X, y)
    resid = y - pred
    mad = float(np.median(np.abs(resid - np.median(resid))))
    scale = max(mad * 1.4826, float(np.std(y)) * 0.1, 1e-4)
    delta = 1.345 * scale

    for _ in range(max_iter):
        abs_r = np.abs(resid)
        weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        sqrt_w = np.sqrt(weights)
        coef_new, _, _, _ = np.linalg.lstsq(X * sqrt_w[:, None], y * sqrt_w, rcond=None)
        pred_new = X @ coef_new
        if float(np.max(np.abs(coef_new - coef))) < tol:
            coef, pred = coef_new, pred_new
            resid = y - pred
            break
        coef, pred = coef_new, pred_new
        resid = y - pred

    abs_r = np.abs(resid)
    huber_loss = float(np.sum(np.where(abs_r <= delta, 0.5 * resid ** 2, delta * (abs_r - 0.5 * delta))))
    sse = float(np.sum(resid ** 2))
    return coef, pred, huber_loss, sse


def _compute_bic(n: int, sse: float, num_params: int) -> float:
    return float(n * np.log(max(sse / max(n, 1), 1e-12)) + num_params * np.log(max(n, 1)))


def fit_piecewise_linear_k(
    y: list[float] | np.ndarray,
    layers: list[int] | None = None,
    num_segments: int = 3,
    min_seg_len: int = 3,
    loss: str = "huber",
    require_peak_shape: bool = True,
) -> dict[str, Any]:
    """
    Khớp đường gấp khúc liên tục gồm `num_segments` đoạn thẳng (1, 2 hoặc 3 đoạn)
    trên dãy giá trị `y` với `loss in {'huber', 'l2'}`.
    """
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    if n < 2:
        raise ValueError("Cần tối thiểu 2 tầng để hồi quy.")

    layer_ids = list(range(n)) if layers is None else [int(x) for x in layers]
    if len(layer_ids) != n:
        raise ValueError("Độ dài layers không khớp với y.")
    xs = np.asarray(layer_ids, dtype=np.float64)
    y_tot = float(np.sum((arr - np.mean(arr)) ** 2))

    def _fit_one(knots: tuple[float, ...]) -> tuple[float, float, np.ndarray, tuple[float, ...]]:
        X = _design_matrix(xs, knots)
        if loss == "l2":
            coef, pred, sse = _solve_ols(X, arr)
            obj = sse
        elif loss == "huber":
            coef, pred, obj, sse = _solve_huber_irls(X, arr)
        else:
            raise ValueError(f"loss không hợp lệ: '{loss}'. Chọn 'huber' hoặc 'l2'.")

        slopes: list[float] = []
        acc = float(coef[1])
        slopes.append(acc)
        for c_k in coef[2:]:
            acc += float(c_k)
            slopes.append(acc)
        return obj, sse, pred, tuple(slopes)

    if num_segments == 1:
        obj, sse, pred, slopes = _fit_one(())
        r2 = 1.0 - sse / max(y_tot, 1e-12)
        return {
            "num_segments": 1,
            "knots": (),
            "slopes": [round(slopes[0], 4)],
            "y_hat": [round(float(v), 4) for v in pred],
            "objective": round(obj, 4),
            "sse": round(sse, 4),
            "r2": round(r2, 4),
            "bic": round(_compute_bic(n, sse, 2), 4),
        }

    eff_min = max(2, min(int(min_seg_len), max(2, n // num_segments)))

    if num_segments == 2:
        best = None
        for idx in range(eff_min - 1, n - eff_min + 1):
            k_val = xs[idx]
            obj, sse, pred, slopes = _fit_one((k_val,))
            if best is None or obj < best["objective"]:
                best = {
                    "knots": (int(layer_ids[idx]),),
                    "slopes": slopes,
                    "pred": pred,
                    "objective": obj,
                    "sse": sse,
                }
        assert best is not None
        r2 = 1.0 - best["sse"] / max(y_tot, 1e-12)
        return {
            "num_segments": 2,
            "knots": best["knots"],
            "slopes": [round(float(s), 4) for s in best["slopes"]],
            "y_hat": [round(float(v), 4) for v in best["pred"]],
            "objective": round(float(best["objective"]), 4),
            "sse": round(float(best["sse"]), 4),
            "r2": round(r2, 4),
            "bic": round(_compute_bic(n, float(best["sse"]), 4), 4),
        }

    if num_segments != 3:
        raise ValueError("num_segments chỉ hỗ trợ 1, 2 hoặc 3.")

    def _search_3seg(use_shape_constraint: bool) -> dict[str, Any] | None:
        best_res = None
        for i1 in range(eff_min - 1, n - 2 * eff_min + 1):
            for i2 in range(i1 + eff_min, n - eff_min + 1):
                k1, k2 = xs[i1], xs[i2]
                obj, sse, pred, slopes = _fit_one((k1, k2))
                s1, s2, s3 = slopes
                if use_shape_constraint and not (s2 > s1 and s2 > s3):
                    continue
                if best_res is None or obj < best_res["objective"]:
                    best_res = {
                        "i1": i1,
                        "i2": i2,
                        "knots": (int(layer_ids[i1]), int(layer_ids[i2])),
                        "slopes": slopes,
                        "pred": pred,
                        "objective": obj,
                        "sse": sse,
                    }
        return best_res

    best3 = _search_3seg(require_peak_shape)
    constrained_used = best3 is not None and require_peak_shape
    if best3 is None:
        best3 = _search_3seg(False)
        constrained_used = False

    if best3 is None:
        return fit_piecewise_linear_k(arr, layers=layer_ids, num_segments=2, min_seg_len=eff_min, loss=loss)

    b1, b2 = best3["knots"]
    selected = [int(l) for l in layer_ids if b1 <= int(l) <= b2]
    r2 = 1.0 - float(best3["sse"]) / max(y_tot, 1e-12)
    return {
        "num_segments": 3,
        "loss": loss,
        "min_seg_len": eff_min,
        "constrained_peak_shape": constrained_used,
        "start_layer": int(b1),
        "stop_layer": int(b2),
        "selected_layers": selected,
        "knots": (int(b1), int(b2)),
        "slopes": [round(float(s), 4) for s in best3["slopes"]],
        "y_hat": [round(float(v), 4) for v in best3["pred"]],
        "objective": round(float(best3["objective"]), 4),
        "sse": round(float(best3["sse"]), 4),
        "r2": round(r2, 4),
        "bic": round(_compute_bic(n, float(best3["sse"]), 6), 4),
    }


def fit_three_phase_with_bic(
    y: list[float] | np.ndarray,
    layers: list[int] | None = None,
    min_seg_len: int = 3,
    loss: str = "huber",
    require_peak_shape: bool = True,
) -> dict[str, Any]:
    """
    Khớp hồi quy 3 đoạn thẳng liên tục (cả `loss` chính lẫn `l2` đối chiếu)
    và chạy kiểm định BIC so sánh K=1, K=2, K=3 bằng chuẩn OLS.
    """
    primary = fit_piecewise_linear_k(
        y,
        layers=layers,
        num_segments=3,
        min_seg_len=min_seg_len,
        loss=loss,
        require_peak_shape=require_peak_shape,
    )
    l2_3seg = (
        primary
        if loss == "l2"
        else fit_piecewise_linear_k(
            y,
            layers=layers,
            num_segments=3,
            min_seg_len=min_seg_len,
            loss="l2",
            require_peak_shape=require_peak_shape,
        )
    )

    k1 = fit_piecewise_linear_k(y, layers=layers, num_segments=1, min_seg_len=min_seg_len, loss="l2")
    k2 = fit_piecewise_linear_k(y, layers=layers, num_segments=2, min_seg_len=min_seg_len, loss="l2")
    bic_map = {1: k1["bic"], 2: k2["bic"], 3: l2_3seg["bic"]}
    bic_best_k = min(bic_map.keys(), key=lambda k: bic_map[k])

    out = dict(primary)
    out["l2_comparison"] = {
        "start_layer": l2_3seg.get("start_layer"),
        "stop_layer": l2_3seg.get("stop_layer"),
        "slopes": l2_3seg.get("slopes"),
        "r2": l2_3seg.get("r2"),
    }
    out["bic_comparison"] = {
        "K1_bic": k1["bic"],
        "K2_bic": k2["bic"],
        "K3_bic": l2_3seg["bic"],
        "K2_knot": k2.get("knots"),
        "bic_best_k": int(bic_best_k),
    }
    return out


def run_dual_criteria_phase_selection(
    h_curves: dict[str, list[float]],
    fisher_curves: dict[str, list[float]],
    layers: list[int],
    min_seg_len: int = 3,
    loss: str = "huber",
) -> dict[str, Any]:
    """
    Chạy song song Hồi quy 3 đoạn thẳng liên tục + BIC trên CẢ HAI họ tiêu chí tập train:
      - Nhóm tiêu chí %h (per-sample Gram-Schmidt ||h_⊥C|| / ||h|| %)
      - Nhóm tiêu chí Fisher Ratio (F_1D & F_iso)
    """
    h_selections: dict[str, dict[str, Any]] = {}
    for name, curve in h_curves.items():
        if name == "h_benign_train":
            continue
        h_selections[name] = fit_three_phase_with_bic(
            curve, layers=layers, min_seg_len=min_seg_len, loss=loss, require_peak_shape=True
        )

    fisher_selections: dict[str, dict[str, Any]] = {}
    for name, curve in fisher_curves.items():
        fisher_selections[name] = fit_three_phase_with_bic(
            curve, layers=layers, min_seg_len=min_seg_len, loss=loss, require_peak_shape=True
        )

    return {
        "layers": list(layers),
        "loss": loss,
        "min_seg_len": int(min_seg_len),
        "h_curves": h_curves,
        "fisher_curves": fisher_curves,
        "h_selections": h_selections,
        "fisher_selections": fisher_selections,
    }
