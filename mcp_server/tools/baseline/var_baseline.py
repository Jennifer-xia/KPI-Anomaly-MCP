from __future__ import annotations

from typing import Any, Dict, List
import numpy as np


def _to_2d_list(X: Any) -> List[List[float]]:
    if not isinstance(X, list) or len(X) == 0:
        return []
    if not isinstance(X[0], list):
        return [[float(v)] for v in X]

    n = len(X[0])
    out: List[List[float]] = []
    for row in X:
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("X must be rectangular 2D list")
        out.append([float(v) for v in row])
    return out


def fit_var_baseline(
    X_ref: List,
    *,
    p: int = 1,
    ridge: float = 1e-6,
    forbid_nan: bool = True,
) -> Dict[str, Any]:
    """
    Fit VAR(p) with ridge regression (closed-form).
    X_ref: (T, N)

    Returns:
      {
        "p": p,
        "dims": N,
        "coef": (p*N + 1, N)  (last row is intercept),
        "residual_sigma": (N,),
        "meta": {"points": T, "ridge": ridge, "forbid_nan": forbid_nan}
      }
    """
    X2 = _to_2d_list(X_ref)
    X = np.asarray(X2, dtype=float)
    if X.ndim != 2:
        raise ValueError("X_ref must be 2D")

    T, N = X.shape
    p = int(p)
    if T <= p + 5:
        raise ValueError(f"need more points: T={T}, p={p}")

    if forbid_nan and np.isnan(X).any():
        raise ValueError("X_ref contains NaN while forbid_nan=True. Please handle NaN in preprocess first.")

    # Build design matrix Z and targets Y
    # For t=p..T-1:
    #   z_t = [x_{t-1}, x_{t-2}, ..., x_{t-p}, 1]
    #   y_t = x_t
    rows = T - p
    Z = np.zeros((rows, p * N + 1), dtype=float)
    Y = np.zeros((rows, N), dtype=float)

    for i, t in enumerate(range(p, T)):
        lag_block = []
        for k in range(1, p + 1):
            lag_block.append(X[t - k])
        Z[i, : p * N] = np.concatenate(lag_block, axis=0)
        Z[i, -1] = 1.0
        Y[i] = X[t]

    # Ridge: coef = (Z^T Z + ridge I)^-1 Z^T Y
    I = np.eye(Z.shape[1], dtype=float)
    I[-1, -1] = 0.0  # intercept 不正则（可选）
    A = Z.T @ Z + float(ridge) * I
    B = Z.T @ Y
    coef = np.linalg.solve(A, B)  # (p*N+1, N)

    # residual sigma on training
    Y_hat = Z @ coef
    resid = Y - Y_hat
    sigma = np.std(resid, axis=0, ddof=1)
    sigma = np.where(sigma < 1e-8, 1e-8, sigma)

    return {
        "p": int(p),
        "dims": int(N),
        "coef": coef.tolist(),
        "residual_sigma": sigma.tolist(),
        "meta": {"points": int(T), "ridge": float(ridge), "forbid_nan": bool(forbid_nan)},
    }
