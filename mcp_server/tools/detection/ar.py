from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mcp_server.schemas.detection import DetectionEvent, DetectionResultBase, TopPoint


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
    if mask.ndim != 1:
        raise ValueError("mask must be 1D")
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


def detect_ar(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = config or {}
    p = int(cfg.get("p", 3))
    threshold = float(cfg.get("threshold", 3.0))
    min_continuous_points = int(cfg.get("min_continuous_points", 3))

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError("AutoRegression (AR) strictly requires univariate data (N=1).")
    
    series = X_mat[:, 0]
    if np.isnan(series).any():
        raise ValueError(
            "AutoRegression detector does not accept NaN values. "
            "Please call pre_interpolate first or choose a NaN-tolerant detector."
        )
    
    if T <= p + 1:
        raise ValueError(f"Window size {T} is too short to fit AR({p}) model.")

    # 1. On-the-fly AR(p) fitting via Least Squares
    Y = series[p:]
    X_hist = np.column_stack([series[i : T - p + i] for i in range(p)[::-1]])
    
    try:
        coef, _, _, _ = np.linalg.lstsq(X_hist, Y, rcond=None)
    except np.linalg.LinAlgError:
        raise ValueError("Singular matrix encountered during AR on-the-fly fitting.")

    # 2. Compute residuals
    Y_pred = X_hist @ coef
    residuals = np.zeros(T)
    residuals[p:] = np.abs(Y - Y_pred)
    
    # 3. Z-score on residuals & Cold Start Zeroing (专家与研究人员确认的物理底层对齐)
    mu = np.mean(residuals[p:])
    sigma = np.std(residuals[p:])
    sigma = max(sigma, 1e-8)
    z_scores = (residuals - mu) / sigma
    z_scores[:p] = 0.0  # 前 p 个点作为冷启动历史，异常分数严格置零
    
    is_anomaly = z_scores > threshold
    
    # 4. Protocol calculations
    exceed_mask = is_anomaly
    exceed_count = int(np.sum(exceed_mask))
    exceed_ratio = float(exceed_count / T) if T > 0 else 0.0
    global_max_score = float(np.max(z_scores)) if T > 0 else 0.0
    top_t = int(np.argmax(z_scores)) if T > 0 else 0

    top_point: TopPoint = {
        "t_index": top_t,
        "dim_index": 0,
        "timestamp_ms": _timestamp_at(timestamps_ms, top_t),
        "score": float(z_scores[top_t]),
        "z": float(z_scores[top_t]),
        "z_point_max": float(z_scores[top_t])
    }

    # 5. Extract valid segments
    raw_segments = _build_contiguous_segments(exceed_mask)
    valid_segments = [seg for seg in raw_segments if (seg[1] - seg[0]) >= min_continuous_points]
    
    events: List[DetectionEvent] = []
    for seg_idx, (start, end) in enumerate(valid_segments):
        seg_scores = z_scores[start:end]
        local_max = float(np.max(seg_scores))
        local_top_t = int(start + np.argmax(seg_scores))
        
        ev: DetectionEvent = {
            "event_id": f"ar-{seg_idx}",
            "detector": "detect_ar",
            "event_type": "trend",  # 专家与研究人员确认的映射：时序趋势破裂
            "score": local_max,
            "span": {"start": start, "end": end},
            "ts_start": _timestamp_at(timestamps_ms, start),
            "ts_end": _timestamp_at(timestamps_ms, end - 1),
            "top_point": {
                "t_index": local_top_t,
                "dim_index": 0,
                "timestamp_ms": _timestamp_at(timestamps_ms, local_top_t),
                "score": local_max,
                "z": local_max,
                "z_point_max": local_max
            },
            "details": {
                "segment_length_points": end - start,
                "used_baseline": False
            }
        }
        events.append(ev)

    result: DetectionResultBase = {
        "score": global_max_score,
        "threshold": threshold,
        "events": events,
        "exceed_count": exceed_count,
        "exceed_ratio": exceed_ratio,
        "top_point": top_point,
        "details": {
            "method": "autoregression_onthefly",
            "ar_order_p": p,
            "resid_mu": float(mu),
            "resid_sigma": float(sigma),
            "min_continuous_points": min_continuous_points
        }
    }
    return result # type: ignore
