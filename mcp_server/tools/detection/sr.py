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


def detect_sr(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = config or {}
    threshold = float(cfg.get("threshold", 3.0))
    min_continuous_points = int(cfg.get("min_continuous_points", 3))

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError("Spectral Residual (SR) strictly requires univariate data (N=1).")
    
    series = X_mat[:, 0]
    if np.isnan(series).any():
        raise ValueError(
            "Spectral Residual detector does not accept NaN values. "
            "Please call pre_interpolate first or choose a NaN-tolerant detector."
        )
    
    # 1. Fourier Transform & Spectral Residual Computation
    fft_vals = np.fft.fft(series)
    amp = np.abs(fft_vals)
    phase = np.angle(fft_vals)
    
    log_amp = np.log(np.where(amp == 0, 1e-8, amp))
    kernel = np.ones(3) / 3.0
    local_avg = np.convolve(log_amp, kernel, mode='same')
    spectral_residual = log_amp - local_avg
    
    # 2. Inverse Fourier Transform to Saliency Map
    sr_fft = np.exp(spectral_residual + 1j * phase)
    saliency_map = np.abs(np.fft.ifft(sr_fft))
    
    # 3. Z-score normalization on Saliency Map
    mu = np.mean(saliency_map)
    sigma = np.std(saliency_map)
    sigma = max(sigma, 1e-8)
    z_scores = (saliency_map - mu) / sigma
    
    is_anomaly = z_scores > threshold
    
    # 4. Strictly follow protocol calculations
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
            "event_id": f"sr-{seg_idx}",
            "detector": "detect_sr",
            "event_type": "pattern",  # 专家与研究人员确认的映射：频域结构破坏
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
            "method": "microsoft_spectral_residual",
            "saliency_mu": float(mu),
            "saliency_sigma": float(sigma),
            "min_continuous_points": min_continuous_points
        }
    }
    return result # type: ignore
