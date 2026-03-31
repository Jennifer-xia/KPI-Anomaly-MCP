# mcp_server/tools/baseline/zscore_baseline.py
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np


def _to_2d_np(X: Any) -> np.ndarray:
    """
    Accept:
      - 1D list -> (T,1)
      - 2D list -> (T,N)
      - np.ndarray 1D/2D
    """
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X_ref must be 1D or 2D, got shape={arr.shape}")
    return arr


def fit_zscore_baseline(
    X_ref: Any,
    *,
    eps: float = 1e-8,
    robust: bool = False,
    forbid_nan: bool = True,
) -> Dict[str, Any]:
    """
    Fit baseline_mu / baseline_sigma for z-score detection.

    robust=False: mean/std (ignore NaN)
    robust=True : median/MAD (ignore NaN), sigma ~= 1.4826 * MAD

    Returns:
      {
        "baseline_mu": [...],
        "baseline_sigma": [...],
        "meta": {"points": T, "dims": N, "eps": eps, "robust": robust, "method": "..."}
      }
    """
    X2 = _to_2d_np(X_ref)
    T, N = X2.shape
    if T < 2:
        raise ValueError("X_ref must have at least 2 rows to fit baseline.")
    if forbid_nan and np.isnan(X2).any():
        raise ValueError("X_ref contains NaN while forbid_nan=True. Please handle NaN in preprocess first.")

    eps_f = float(eps)

    if robust:
        mu = np.nanmedian(X2, axis=0)
        mad = np.nanmedian(np.abs(X2 - mu[None, :]), axis=0)
        sigma = 1.4826 * mad
        method = "median_mad"
    else:
        mu = np.nanmean(X2, axis=0)
        # 用 ddof=0，和你现有 zscore 检测实现保持一致（更稳，不会因样本点数变化抖动）
        sigma = np.nanstd(X2, axis=0, ddof=0)
        method = "mean_std"

    sigma = np.maximum(sigma, eps_f)

    return {
        "baseline_mu": mu.tolist(),
        "baseline_sigma": sigma.tolist(),
        "meta": {
            "points": int(T),
            "dims": int(N),
            "eps": eps_f,
            "robust": bool(robust),
            "method": method,
        },
    }
