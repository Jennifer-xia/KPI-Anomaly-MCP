from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def _to_2d(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape={arr.shape}")
    return arr


def fit_mahal_baseline(
    X_ref: Any,
    regularization: float = 1e-6,
    use_pinv: bool = True,
    forbid_nan: bool = True,
) -> Dict[str, Any]:
    """
    拟合 Mahalanobis baseline（固定参照）：
    - baseline_mu: (N,)
    - baseline_inv_cov: (N,N)

    参数
    - X_ref: (T0,N) 参考数据（应为“正常段”）
    - regularization: 协方差对角正则，避免不可逆
    - use_pinv: inv 失败时是否使用 pinv 兜底
    - forbid_nan: 是否禁止 NaN（小白阶段建议 True，遇到 NaN 直接报错，提示先做预处理）

    返回
    - baseline_mu: list[float]
    - baseline_inv_cov: list[list[float]]
    - meta: dict(T0,dims,regularization,used_pinv,cond_number)
    """
    X = _to_2d(X_ref)
    T0, N = X.shape
    if T0 < 2:
        raise ValueError("X_ref must have at least 2 rows to fit covariance.")

    if forbid_nan and np.isnan(X).any():
        raise ValueError("X_ref contains NaN. Please handle NaNs in preprocess before fitting baseline.")

    mu = X.mean(axis=0)  # (N,)
    centered = X - mu

    cov = np.cov(centered, rowvar=False)
    if cov.shape == ():  # N=1
        cov = np.array([[float(cov)]], dtype=float)

    cov = cov + float(regularization) * np.eye(N, dtype=float)

    used_pinv = False
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        if not use_pinv:
            raise
        inv_cov = np.linalg.pinv(cov)
        used_pinv = True

    # 条件数（可解释性/健康度指标）
    try:
        cond_number = float(np.linalg.cond(cov))
    except Exception:
        cond_number = None

    return {
        "baseline_mu": mu.tolist(),
        "baseline_inv_cov": inv_cov.tolist(),
        "meta": {
            "points": int(T0),
            "dims": int(N),
            "regularization": float(regularization),
            "used_pinv": bool(used_pinv),
            "cond_number": cond_number,
        },
    }
