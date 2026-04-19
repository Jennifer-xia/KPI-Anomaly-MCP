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
    n = len(arr)
    i = 0
    while i < n:
        if arr[i]:
            i += 1
            continue
        j = i
        while j < n and not arr[j]:
            j += 1
        gap = j - i
        if gap <= max_gap and i - 1 >= 0 and j < n and arr[i - 1] and arr[j]:
            arr[i:j] = True
        i = j
    return arr


def _robust_scale(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1e-2
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    sigma = 1.4826 * mad
    if sigma < 1e-8:
        sigma = float(np.std(finite))
    return max(float(sigma), 1e-2)


def _pooled_segment_scale(x: np.ndarray, split_idx: int) -> float:
    left = np.asarray(x[:split_idx], dtype=float).reshape(-1)
    right = np.asarray(x[split_idx:], dtype=float).reshape(-1)
    if left.size == 0 or right.size == 0:
        return _robust_scale(x)
    left_resid = left - float(np.mean(left))
    right_resid = right - float(np.mean(right))
    return _robust_scale(np.concatenate([left_resid, right_resid], axis=0))


def mean_shift_window(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    threshold: float = 3.0,
    min_shift_delta: float = 0.05,
    min_continuous_points: int = 3,
    baseline_mu: Optional[List[float]] = None,
    baseline_sigma: Optional[List[float]] = None,
    bridge_gap_points: int = 1,
) -> DetectionResult:
    X2 = _to_2d(X)
    T, N = X2.shape
    if N != 1:
        raise ValueError("detect_mean_shift currently requires univariate input (N=1).")
    if T < 6:
        raise ValueError("X must have at least 6 rows for mean-shift detection.")

    x = X2[:, 0]
    if np.isnan(x).any():
        raise ValueError("detect_mean_shift does not accept NaN values. Please preprocess missing points first.")
    sigma = np.asarray(baseline_sigma, dtype=float).reshape(-1) if baseline_sigma is not None else np.array([], dtype=float)
    sigma0_default = float(np.nanmedian(sigma)) if sigma.size else _robust_scale(np.diff(x) if T >= 3 else x)
    sigma0_default = max(float(sigma0_default), 1e-2)

    z_scores = np.zeros(T, dtype=float)
    deltas = np.zeros(T, dtype=float)
    left_means = np.zeros(T, dtype=float)
    right_means = np.zeros(T, dtype=float)
    pooled_sigmas = np.full(T, sigma0_default, dtype=float)
    min_context_points = max(2, int(min_continuous_points))
    for t in range(int(min_context_points), T - int(min_context_points)):
        left_mean = float(np.nanmean(x[:t]))
        right_mean = float(np.nanmean(x[t:]))
        delta = abs(right_mean - left_mean)
        sigma_t = sigma0_default if sigma.size else _pooled_segment_scale(x, t)
        deltas[t] = delta
        pooled_sigmas[t] = max(float(sigma_t), 1e-2)
        z_scores[t] = delta / pooled_sigmas[t]
        left_means[t] = left_mean
        right_means[t] = right_mean

    top_t = int(np.argmax(z_scores)) if T > 0 else 0
    score = float(z_scores[top_t]) if T > 0 else 0.0
    left_mean = float(left_means[top_t])
    right_mean = float(right_means[top_t])
    sigma0 = float(pooled_sigmas[top_t]) if T > 0 else sigma0_default

    exceed_mask = np.zeros(T, dtype=bool)
    if score >= float(threshold) and deltas[top_t] >= float(min_shift_delta):
        significance = np.abs(x - left_mean) >= max(float(min_shift_delta), 0.5 * sigma0)
        preference = np.abs(x - right_mean) + 1e-12 < np.abs(x - left_mean)
        exceed_mask = significance & preference
        exceed_mask[: max(0, top_t - 1)] = False
        exceed_mask = _bridge_small_gaps(exceed_mask, max_gap=max(0, int(bridge_gap_points)))

    exceed_count = int(np.sum(exceed_mask))
    exceed_ratio = float(exceed_count / T) if T > 0 else 0.0
    top_point = {
        "t_index": top_t,
        "dim_index": 0,
        "timestamp_ms": _timestamp_at(timestamps_ms, top_t),
        "score": float(score),
        "z": float(score),
        "z_point_max": float(score),
    }

    raw_segments = _build_contiguous_segments(exceed_mask)
    valid_segments = [(s, e) for s, e in raw_segments if (e - s) >= int(min_continuous_points)]

    events: List[DetectionEvent] = []
    for seg_idx, (start, end) in enumerate(valid_segments):
        seg_scores = np.abs(x[start:end] - left_mean) / sigma0
        local_top_t = int(start + np.argmax(seg_scores))
        events.append(
            {
                "event_id": f"mean-shift-{seg_idx}",
                "detector": "mean_shift",
                "event_type": "sustained_segment",
                "score": float(np.max(seg_scores)),
                "span": {"start": int(start), "end": int(end)},
                "ts_start": _timestamp_at(timestamps_ms, start),
                "ts_end": _timestamp_at(timestamps_ms, end - 1),
                "top_point": {
                    "t_index": local_top_t,
                    "dim_index": 0,
                    "timestamp_ms": _timestamp_at(timestamps_ms, local_top_t),
                    "score": float(np.max(seg_scores)),
                    "z": float(np.max(seg_scores)),
                    "z_point_max": float(np.max(seg_scores)),
                },
                "details": {
                    "segment_length_points": int(end - start),
                    "changepoint_index": int(top_t),
                    "left_mean": left_mean,
                    "right_mean": right_mean,
                    "delta": float(deltas[top_t]),
                },
            }
        )

    return {
        "detector": "mean_shift",
        "score": score,
        "threshold": float(threshold),
        "events": events,
        "exceed_count": exceed_count,
        "exceed_ratio": exceed_ratio,
        "top_point": top_point,
        "details": {
            "method": "localized_sliding_binary_segmentation",
            "params": {
                "threshold": float(threshold),
                "min_shift_delta": float(min_shift_delta),
                "min_continuous_points": int(min_continuous_points),
                "bridge_gap_points": int(bridge_gap_points),
            },
            "left_mean": left_mean,
            "right_mean": right_mean,
            "delta": float(deltas[top_t]),
            "sigma": float(sigma0),
            "changepoint_index": int(top_t),
        },
    }


def detect_mean_shift(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    return mean_shift_window(X=X, timestamps_ms=timestamps_ms, **cfg)
