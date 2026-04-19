from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _to_2d(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"values must be 1D or 2D, got shape={arr.shape}")
    return arr


def _dedup_keep_last(t_ms: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(t_ms)
    t_sorted = t_ms[order]
    x_sorted = x[order]

    t_rev = t_sorted[::-1]
    x_rev = x_sorted[::-1]

    _, idx = np.unique(t_rev, return_index=True)
    t_d = t_rev[idx]
    x_d = x_rev[idx]

    asc = np.argsort(t_d)
    return t_d[asc], x_d[asc]


def _interpolate_on_target_grid(
    target_t: np.ndarray,
    source_t: np.ndarray,
    source_x: np.ndarray,
    *,
    max_gap_ms: int,
    edge_fill_max_missing_points: int,
) -> np.ndarray:
    Tn, N = target_t.shape[0], source_x.shape[1]
    y = np.full((Tn, N), np.nan, dtype=float)

    for j in range(N):
        col = source_x[:, j]
        valid = np.isfinite(col)
        if np.sum(valid) < 2:
            continue

        t_valid = source_t[valid].astype(np.int64)
        v_valid = col[valid].astype(float)

        interp_vals = np.interp(
            target_t.astype(float),
            t_valid.astype(float),
            v_valid,
        ).astype(float)

        left_outside = target_t < t_valid[0]
        right_outside = target_t > t_valid[-1]
        interp_vals[left_outside | right_outside] = np.nan

        if int(edge_fill_max_missing_points) >= 0:
            left_missing_count = int(np.sum(left_outside))
            if 0 < left_missing_count <= int(edge_fill_max_missing_points):
                interp_vals[left_outside] = float(v_valid[0])

            right_missing_count = int(np.sum(right_outside))
            if 0 < right_missing_count <= int(edge_fill_max_missing_points):
                interp_vals[right_outside] = float(v_valid[-1])

        if max_gap_ms >= 0 and len(t_valid) >= 2:
            gaps = np.diff(t_valid)
            big_gap_idx = np.where(gaps > max_gap_ms)[0]
            for gap_idx in big_gap_idx:
                left_t = int(t_valid[gap_idx])
                right_t = int(t_valid[gap_idx + 1])
                mask = (target_t > left_t) & (target_t < right_t)
                interp_vals[mask] = np.nan

        y[:, j] = interp_vals

    return y


def pre_resample(
    timestamps_ms: List[int],
    values: Any,
    target_interval_sec: float = 60.0,
    method: str = "linear",
    max_gap_sec: float = 300.0,
    target_timestamps_ms: Optional[List[int]] = None,
    edge_fill_max_missing_points: int = 5,
) -> Dict[str, Any]:
    if method != "linear":
        raise ValueError("Only method='linear' is implemented in the current version.")

    if len(timestamps_ms) == 0:
        raise ValueError("timestamps_ms is empty")

    x = _to_2d(values)
    t = np.asarray(timestamps_ms, dtype=np.int64)

    if len(t) != x.shape[0]:
        raise ValueError(f"len(timestamps_ms)={len(t)} must match T={x.shape[0]}")

    step_ms = int(round(float(target_interval_sec) * 1000.0))
    if step_ms <= 0:
        raise ValueError("target_interval_sec must be > 0")

    max_gap_ms = int(round(float(max_gap_sec) * 1000.0))
    if max_gap_ms < 0:
        raise ValueError("max_gap_sec must be >= 0")
    if int(edge_fill_max_missing_points) < 0:
        raise ValueError("edge_fill_max_missing_points must be >= 0")

    t_d, x_d = _dedup_keep_last(t, x)

    if target_timestamps_ms is not None:
        if len(target_timestamps_ms) == 0:
            raise ValueError("target_timestamps_ms is empty")
        target_t = np.asarray(target_timestamps_ms, dtype=np.int64).reshape(-1)
    else:
        start = int(t_d[0])
        end = int(t_d[-1])
        target_t = np.arange(start, end + step_ms, step_ms, dtype=np.int64)

    y = _interpolate_on_target_grid(
        target_t=target_t,
        source_t=t_d,
        source_x=x_d,
        max_gap_ms=max_gap_ms,
        edge_fill_max_missing_points=int(edge_fill_max_missing_points),
    )

    filled_points = 0
    if y.shape[0] == x.shape[0]:
        filled_points = int(np.sum(np.isnan(x) & np.isfinite(y)))

    meta = {
        "method": "linear",
        "input_points": int(len(timestamps_ms)),
        "dedup_points": int(len(t_d)),
        "output_points": int(target_t.shape[0]),
        "dims": int(x_d.shape[1]),
        "target_interval_sec": float(target_interval_sec),
        "max_gap_sec": float(max_gap_sec),
        "edge_fill_max_missing_points": int(edge_fill_max_missing_points),
        "filled_points": filled_points,
        "preserved_input_length": bool(target_t.shape[0] == x.shape[0]),
        "nan_ratio": float(np.isnan(y).mean()),
        "remaining_nan_points": int(np.sum(~np.isfinite(y))),
        "used_explicit_target_timestamps": bool(target_timestamps_ms is not None),
        "source_observed_points": int(np.sum(np.isfinite(x))),
    }

    return {
        "timestamps_ms": target_t.tolist(),
        "X": y.tolist(),
        "meta": meta,
    }


interpolate_resample = pre_resample
resample_interpolate = pre_resample
resample_by_interpolation = pre_resample
