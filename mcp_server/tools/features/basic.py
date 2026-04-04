from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _to_2d_array(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={arr.shape}")
    return arr


def _safe_nanmean(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return 0.0
    return float(np.nanmean(x))


def _safe_nanstd(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return 0.0
    return float(np.nanstd(x))


def _safe_nanmin(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return 0.0
    return float(np.nanmin(x))


def _safe_nanmax(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return 0.0
    return float(np.nanmax(x))


def _safe_nanquantile(x: np.ndarray, q: float) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return 0.0
    return float(np.nanquantile(x, q))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 3:
        return 0.0
    aa = a[mask] - np.mean(a[mask])
    bb = b[mask] - np.mean(b[mask])
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)) + 1e-12)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(aa * bb) / denom)


def _moving_average_1d(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be > 0")
    n = len(x)
    y = np.full(n, np.nan, dtype=float)
    valid = np.isfinite(x)
    x_filled = np.where(valid, x, 0.0)
    csum = np.cumsum(x_filled)
    ccount = np.cumsum(valid.astype(int))
    for i in range(n):
        start = max(0, i - window + 1)
        s = csum[i] - (csum[start - 1] if start > 0 else 0.0)
        c = ccount[i] - (ccount[start - 1] if start > 0 else 0)
        y[i] = (s / c) if c > 0 else np.nan
    return y


def _longest_nonzero_run(x: np.ndarray, eps: float = 1e-12) -> int:
    best = 0
    cur = 0
    for v in np.asarray(x, dtype=float).reshape(-1):
        if abs(v) > eps:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def _max_abs_run_ge3(x: np.ndarray, eps: float = 1e-12) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    best = 0.0
    cur: List[float] = []
    for v in arr:
        if abs(v) > eps:
            cur.append(abs(float(v)))
        else:
            if len(cur) >= 3:
                best = max(best, float(max(cur)))
            cur = []
    if len(cur) >= 3:
        best = max(best, float(max(cur)))
    return float(best)


def _longest_nan_run(x: np.ndarray) -> int:
    best = 0
    cur = 0
    for v in np.asarray(x, dtype=float).reshape(-1):
        if np.isnan(v):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def extract_basic_features(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[float], List[str], Dict[str, Any]]:
    cfg = dict(config or {})
    target_dimensions = cfg.get("target_dimensions", [])
    if not isinstance(target_dimensions, list):
        target_dimensions = []
    is_macro_mode = len(target_dimensions) == 0

    q_lo = float(cfg.get("q_lo", 0.1))
    q_hi = float(cfg.get("q_hi", 0.9))
    moving_window = int(cfg.get("moving_window", 5))

    arr = _to_2d_array(X)
    T, N = arr.shape
    if T == 0 or N == 0:
        return [], [], {"points": T, "dims": N, "per_dim_feature_count": 0, "summary": {}}

    if timestamps_ms is not None and len(timestamps_ms) == T:
        t = np.asarray(timestamps_ms, dtype=float)
        t = (t - t[0]) / 1000.0
    else:
        t = np.arange(T, dtype=float)

    feature_names: List[str] = []
    features: List[float] = []

    slope_list: List[float] = []
    diff_std_list: List[float] = []
    moving_gap_list: List[float] = []
    lag1_autocorr_list: List[float] = []
    zero_ratio_list: List[float] = []
    longest_nonzero_run_list: List[int] = []
    head_tail_gap_z_list: List[float] = []
    plateau_score_list: List[float] = []
    max_abs_run_ge3_list: List[float] = []
    missing_ratio_list: List[float] = []
    missing_count_list: List[int] = []
    longest_missing_run_list: List[int] = []

    tail_points = max(3, min(T, int(round(T * 0.1))))

    for j in range(N):
        x = arr[:, j]
        mu = _safe_nanmean(x)
        sd = _safe_nanstd(x)
        mn = _safe_nanmin(x)
        mx = _safe_nanmax(x)
        q1 = _safe_nanquantile(x, q_lo)
        p50 = _safe_nanquantile(x, 0.5)
        q9 = _safe_nanquantile(x, q_hi)
        energy = _safe_nanmean(x * x)

        valid = np.isfinite(x)
        if np.sum(valid) >= 2:
            tt = t[valid]
            xx = x[valid]
            tt0 = tt - np.mean(tt)
            denom = float(np.sum(tt0 * tt0) + 1e-12)
            slope = float(np.sum(tt0 * (xx - np.mean(xx))) / denom)
        else:
            slope = 0.0
        slope_list.append(slope)

        dx_std = _safe_nanstd(np.diff(x)) if T >= 2 else 0.0
        diff_std_list.append(dx_std)

        ma = _moving_average_1d(x, window=max(1, moving_window))
        residual = x - ma
        moving_gap = _safe_nanmean(np.abs(residual))
        moving_gap_list.append(moving_gap)

        lag1_corr = _safe_corr(x[1:], x[:-1]) if T >= 2 else 0.0
        lag1_autocorr_list.append(lag1_corr)

        zero_ratio = float(np.mean(np.abs(np.nan_to_num(x)) <= 1e-12))
        longest_nonzero = _longest_nonzero_run(x)
        zero_ratio_list.append(zero_ratio)
        longest_nonzero_run_list.append(longest_nonzero)

        missing_ratio = float(np.mean(~np.isfinite(x)))
        missing_count = int(np.sum(~np.isfinite(x)))
        longest_missing_run = _longest_nan_run(x)
        missing_ratio_list.append(missing_ratio)
        missing_count_list.append(missing_count)
        longest_missing_run_list.append(longest_missing_run)

        head = x[: max(3, T // 5)]
        tail = x[-max(3, T // 5) :]
        head_mean = _safe_nanmean(head)
        tail_mean = _safe_nanmean(tail)
        head_tail_gap_z = float(abs(tail_mean - head_mean) / (sd + 1e-12))
        head_tail_gap_z_list.append(head_tail_gap_z)

        tail_std = _safe_nanstd(tail)
        plateau_score = float(abs(tail_mean - head_mean) / (tail_std + 1e-12)) if tail_std > 0 else float(abs(tail_mean - head_mean) > 0)
        plateau_score_list.append(plateau_score)

        run_ge3 = _max_abs_run_ge3(x)
        max_abs_run_ge3_list.append(run_ge3)

        if not is_macro_mode and j in target_dimensions:
            feature_names += [
                f"dim{j}_mean",
                f"dim{j}_std",
                f"dim{j}_min",
                f"dim{j}_max",
                f"dim{j}_q{int(q_lo * 100)}",
                f"dim{j}_median",
                f"dim{j}_q{int(q_hi * 100)}",
                f"dim{j}_energy",
                f"dim{j}_slope",
                f"dim{j}_diff_std",
                f"dim{j}_moving_gap",
                f"dim{j}_lag1_autocorr",
                f"dim{j}_zero_ratio",
                f"dim{j}_longest_nonzero_run",
                f"dim{j}_head_tail_gap_z",
                f"dim{j}_plateau_score",
                f"dim{j}_max_abs_run_ge3",
                f"dim{j}_missing_ratio",
                f"dim{j}_missing_count",
                f"dim{j}_longest_missing_run",
            ]
            features += [
                mu,
                sd,
                mn,
                mx,
                q1,
                p50,
                q9,
                energy,
                slope,
                dx_std,
                moving_gap,
                lag1_corr,
                zero_ratio,
                float(longest_nonzero),
                head_tail_gap_z,
                plateau_score,
                run_ge3,
                missing_ratio,
                float(missing_count),
                float(longest_missing_run),
            ]

    stds = np.nanstd(arr, axis=0)
    valid_mask = np.isfinite(stds) & (stds > 1e-12)
    valid_dims = int(np.sum(valid_mask))
    zero_var_dims = int(N - valid_dims)

    summary = {
        "points": int(T),
        "dims": int(N),
        "valid_dims": valid_dims,
        "zero_var_dims": zero_var_dims,
        "slope_abs_mean": float(np.mean(np.abs(slope_list))) if slope_list else None,
        "slope_abs_max": float(np.max(np.abs(slope_list))) if slope_list else None,
        "diff_std_mean": float(np.mean(diff_std_list)) if diff_std_list else None,
        "diff_std_max": float(np.max(diff_std_list)) if diff_std_list else None,
        "moving_gap_mean": float(np.mean(moving_gap_list)) if moving_gap_list else None,
        "moving_gap_max": float(np.max(moving_gap_list)) if moving_gap_list else None,
        "lag1_autocorr_mean": float(np.mean(lag1_autocorr_list)) if lag1_autocorr_list else None,
        "lag1_autocorr_max": float(np.max(lag1_autocorr_list)) if lag1_autocorr_list else None,
        "zero_ratio_mean": float(np.mean(zero_ratio_list)) if zero_ratio_list else None,
        "zero_ratio_max": float(np.max(zero_ratio_list)) if zero_ratio_list else None,
        "longest_nonzero_run_max": int(np.max(longest_nonzero_run_list)) if longest_nonzero_run_list else 0,
        "head_tail_gap_z_mean": float(np.mean(head_tail_gap_z_list)) if head_tail_gap_z_list else None,
        "head_tail_gap_z_max": float(np.max(head_tail_gap_z_list)) if head_tail_gap_z_list else None,
        "plateau_score_mean": float(np.mean(plateau_score_list)) if plateau_score_list else None,
        "plateau_score_max": float(np.max(plateau_score_list)) if plateau_score_list else None,
        "max_abs_run_ge3_mean": float(np.mean(max_abs_run_ge3_list)) if max_abs_run_ge3_list else None,
        "max_abs_run_ge3_max": float(np.max(max_abs_run_ge3_list)) if max_abs_run_ge3_list else None,
        "missing_ratio_mean": float(np.mean(missing_ratio_list)) if missing_ratio_list else None,
        "missing_ratio_max": float(np.max(missing_ratio_list)) if missing_ratio_list else None,
        "missing_count_max": int(np.max(missing_count_list)) if missing_count_list else 0,
        "longest_missing_run_max": int(np.max(longest_missing_run_list)) if longest_missing_run_list else 0,
        "moving_window": int(moving_window),
        "tail_points": int(tail_points),
    }

    per_dim_feature_count = (len(features) // len(target_dimensions)) if target_dimensions else 0
    meta = {
        "points": int(T),
        "dims": int(N),
        "per_dim_feature_count": int(per_dim_feature_count),
        "summary": summary,
        "feature_groups": {
            "stats": True,
            "trend": True,
            "diff": True,
            "moving": True,
            "periodic": True,
            "routing_hints": True,
        },
    }
    return features, feature_names, meta


extract_features_basic = extract_basic_features
