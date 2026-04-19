from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mcp_server.schemas.detection import DetectionEvent, DetectionResult


def _to_2d(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape={arr.shape}")
    return arr


def _timestamp_at(timestamps_ms: Optional[List[int]], idx: int) -> Optional[int]:
    if timestamps_ms is None:
        return None
    if 0 <= idx < len(timestamps_ms):
        return int(timestamps_ms[idx])
    return None


def _build_contiguous_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    segments: List[Tuple[int, int]] = []
    n = int(mask.shape[0])
    start: Optional[int] = None
    for i in range(n):
        if bool(mask[i]) and start is None:
            start = i
        elif (not bool(mask[i])) and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, n))
    return segments


def _bridge_small_gaps(mask: np.ndarray, max_gap: int = 1) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool).copy()
    if max_gap <= 0:
        return arr
    n = len(arr)
    i = 0
    while i < n:
        if arr[i]:
            i += 1
            continue
        j = i
        while j < n and not arr[j]:
            j += 1
        gap_len = j - i
        left_true = i - 1 >= 0 and arr[i - 1]
        right_true = j < n and arr[j]
        if left_true and right_true and gap_len <= max_gap:
            arr[i:j] = True
        i = j
    return arr


def _rolling_robust_stats(x: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x)
    med = np.zeros(n, dtype=float)
    sigma = np.zeros(n, dtype=float)
    half = max(1, window // 2)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = x[lo:hi]
        m = float(np.nanmedian(chunk))
        mad = float(np.nanmedian(np.abs(chunk - m)))
        med[i] = m
        sigma[i] = max(1e-8, 1.4826 * mad)
    return med, sigma


def zscore_window(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    threshold: float = 99.7,
    min_exceed: int = 1,
    eps: float = 1e-2,
    min_delta: float = 0.0,
    min_continuous_points: int = 3,
    baseline_mu: Optional[List[float]] = None,
    baseline_sigma: Optional[List[float]] = None,
    rolling_window: int = 9,
    bridge_gap_points: int = 1,
) -> DetectionResult:
    X2 = _to_2d(X)
    T, N = X2.shape
    if N != 1:
        raise ValueError("detect_zscore currently requires univariate input (N=1).")
    if T < 3:
        raise ValueError("X must have at least 3 rows for detection.")

    x = X2[:, 0]
    if np.isnan(x).any():
        raise ValueError("detect_zscore does not accept NaN values. Please preprocess missing points first.")
    if baseline_mu is not None and baseline_sigma is not None:
        mu = np.asarray(baseline_mu, dtype=float).reshape(-1)
        sigma = np.maximum(np.asarray(baseline_sigma, dtype=float).reshape(-1), eps)
        if mu.size == 1:
            mu = np.repeat(mu, T)
        if sigma.size == 1:
            sigma = np.repeat(sigma, T)
        baseline_mode = "external_baseline"
    else:
        mu, sigma = _rolling_robust_stats(x, window=max(5, int(rolling_window) | 1))
        sigma = np.maximum(sigma, eps)
        baseline_mode = "rolling_robust_baseline"

    z_threshold = 3.0 if float(threshold) >= 99.0 else max(2.5, float(threshold))
    residual = x - mu
    z = np.abs(residual) / sigma
    exceed_mask = (z >= z_threshold) & (np.abs(residual) >= float(min_delta))
    exceed_mask = _bridge_small_gaps(exceed_mask, max_gap=int(max(0, bridge_gap_points)))

    exceed_count = int(np.sum(exceed_mask))
    exceed_ratio = float(exceed_count / T) if T > 0 else 0.0
    score = float(np.max(z)) if T > 0 else 0.0
    top_t = int(np.argmax(z)) if T > 0 else 0

    top_point = {
        "t_index": top_t,
        "dim_index": 0,
        "timestamp_ms": _timestamp_at(timestamps_ms, top_t),
        "score": float(z[top_t]),
        "z": float(z[top_t]),
        "z_point_max": float(z[top_t]),
    }

    segments = _build_contiguous_segments(exceed_mask)
    valid_segments = [(s, e) for s, e in segments if (e - s) >= int(min_continuous_points)]

    events: List[DetectionEvent] = []
    for seg_idx, (start, end) in enumerate(valid_segments):
        seg_z = z[start:end]
        local_argmax = int(np.argmax(seg_z))
        t_local = start + local_argmax
        events.append(
            {
                "event_id": f"zscore-{seg_idx}",
                "detector": "zscore",
                "event_type": "point_extreme",
                "score": float(seg_z.max()),
                "span": {"start": int(start), "end": int(end)},
                "ts_start": _timestamp_at(timestamps_ms, start),
                "ts_end": _timestamp_at(timestamps_ms, end - 1),
                "top_point": {
                    "t_index": int(t_local),
                    "dim_index": 0,
                    "timestamp_ms": _timestamp_at(timestamps_ms, t_local),
                    "score": float(z[t_local]),
                    "z": float(z[t_local]),
                    "z_point_max": float(z[t_local]),
                },
                "details": {
                    "segment_length_points": int(end - start),
                    "baseline_mode": baseline_mode,
                    "z_threshold": float(z_threshold),
                },
            }
        )

    return {
        "detector": "zscore",
        "score": score,
        "threshold": float(threshold),
        "events": events,
        "exceed_count": exceed_count,
        "exceed_ratio": exceed_ratio,
        "top_point": top_point,
        "details": {
            "method": "rolling_robust_local_zscore",
            "baseline_mode": baseline_mode,
            "params": {
                "threshold": float(threshold),
                "effective_z_threshold": float(z_threshold),
                "min_continuous_points": int(min_continuous_points),
                "rolling_window": int(rolling_window),
                "bridge_gap_points": int(bridge_gap_points),
                "min_delta": float(min_delta),
                "min_exceed": int(min_exceed),
                "eps": float(eps),
            },
            "top_indices": np.argsort(z)[-5:][::-1].tolist(),
            "top_scores": [float(z[i]) for i in np.argsort(z)[-5:][::-1].tolist()],
            "local_mu_at_top": float(mu[top_t]),
            "local_sigma_at_top": float(sigma[top_t]),
            "residual_at_top": float(residual[top_t]),
        },
    }


def detect_zscore(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    return zscore_window(X=X, timestamps_ms=timestamps_ms, **cfg)
