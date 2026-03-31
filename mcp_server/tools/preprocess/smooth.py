from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _to_2d(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"values must be 1D or 2D, got shape={arr.shape}")
    return arr


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be > 0")
    T, N = x.shape
    y = np.full_like(x, np.nan, dtype=float)
    for j in range(N):
        col = x[:, j]
        valid = np.isfinite(col)
        col_filled = np.where(valid, col, 0.0)
        csum = np.cumsum(col_filled)
        ccount = np.cumsum(valid.astype(int))
        for i in range(T):
            start = max(0, i - window + 1)
            s = csum[i] - (csum[start - 1] if start > 0 else 0.0)
            c = ccount[i] - (ccount[start - 1] if start > 0 else 0)
            y[i, j] = (s / c) if c > 0 else np.nan
    return y


def _ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    T, N = x.shape
    y = np.full_like(x, np.nan, dtype=float)
    for j in range(N):
        prev = np.nan
        for i in range(T):
            v = x[i, j]
            if np.isnan(v):
                y[i, j] = np.nan
                continue
            if np.isnan(prev):
                prev = v
            else:
                prev = alpha * v + (1.0 - alpha) * prev
            y[i, j] = prev
    return y


def pre_smooth(
    values: Any,
    method: str = "moving_average",
    window: int = 5,
    alpha: float = 0.3,
    return_residual: bool = False,
) -> Dict[str, Any]:
    x = _to_2d(values)
    method_norm = str(method).strip().lower()
    if method_norm in {"moving_average", "ma", "mean", "rolling_mean"}:
        y = _moving_average(x, window=int(window))
        method_used = "moving_average"
        params = {"window": int(window)}
    elif method_norm in {"ewma", "ema"}:
        y = _ewma(x, alpha=float(alpha))
        method_used = "ema"
        params = {"alpha": float(alpha)}
    else:
        raise ValueError("method must be one of: moving_average / ema / ewma")

    residual: Optional[np.ndarray] = (x - y) if bool(return_residual) else None
    input_std = float(np.nanstd(x)) if x.size else 0.0
    output_std = float(np.nanstd(y)) if y.size else 0.0
    residual_std = float(np.nanstd(residual)) if residual is not None and residual.size else None

    meta = {
        "method": method_used,
        "params": params,
        "dims": int(x.shape[1]),
        "points": int(x.shape[0]),
        "nan_ratio_input": float(np.isnan(x).mean()),
        "nan_ratio_smoothed": float(np.isnan(y).mean()),
        "returned_residual": bool(return_residual),
        "summary": {
            "input_std": input_std,
            "output_std": output_std,
            "std_reduction_ratio": float((input_std + 1e-12) / (output_std + 1e-12)),
            "residual_std": residual_std,
            "max_abs_input": float(np.nanmax(np.abs(x))) if x.size else 0.0,
            "max_abs_smoothed": float(np.nanmax(np.abs(y))) if y.size else 0.0,
            "max_abs_residual": float(np.nanmax(np.abs(residual))) if residual is not None and residual.size else None,
        },
    }

    return {
        "X": y.tolist(),
        "residual": residual.tolist() if residual is not None else None,
        "meta": meta,
    }


smooth_series = pre_smooth
smooth_values = pre_smooth
smooth_window = pre_smooth
