from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mcp_server.schemas.detection import DetectionEvent, DetectionResultBase, TopPoint

try:
    from prophet import Prophet
except Exception:  # pragma: no cover - import error is surfaced at runtime with a clear message
    Prophet = None  # type: ignore[assignment]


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


def _build_prophet_frame(series: np.ndarray, timestamps_ms: Optional[List[int]]) -> pd.DataFrame:
    if timestamps_ms is not None and len(timestamps_ms) == len(series):
        ds = pd.to_datetime(pd.Series(timestamps_ms, dtype='int64'), unit='ms', utc=True).dt.tz_localize(None)
    else:
        ds = pd.date_range(start='2020-01-01', periods=len(series), freq='min')
    return pd.DataFrame({'ds': ds, 'y': series.astype(float)})


def detect_prophet(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if Prophet is None:
        raise ImportError(
            "prophet package is not installed. Please add 'prophet' to dependencies and reinstall the environment."
        )

    cfg = config or {}
    residual_z_threshold = float(cfg.get('residual_z_threshold', 3.0))
    min_continuous_points = int(cfg.get('min_continuous_points', 3))
    changepoint_prior_scale = float(cfg.get('changepoint_prior_scale', 0.05))
    interval_width = float(cfg.get('interval_width', 0.80))

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError('Prophet detector strictly requires univariate data (N=1).')
    if T < 24:
        raise ValueError(f'Window size {T} is too short for stable Prophet fitting. Need at least 24 points.')

    series = X_mat[:, 0]
    if np.isnan(series).any():
        raise ValueError('Prophet detector does not accept NaN values. Please preprocess missing points first.')

    df = _build_prophet_frame(series, timestamps_ms)
    n_changepoints = max(1, min(10, T // 6))

    model = Prophet(
        growth='linear',
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        seasonality_mode='additive',
        changepoint_prior_scale=changepoint_prior_scale,
        interval_width=interval_width,
        n_changepoints=n_changepoints,
        uncertainty_samples=0,
    )
    model.fit(df)
    forecast = model.predict(df[['ds']])

    yhat = forecast['yhat'].to_numpy(dtype=float)
    residual = series - yhat
    abs_residual = np.abs(residual)

    center = float(np.median(residual))
    mad = float(np.median(np.abs(residual - center)))
    robust_sigma = 1.4826 * mad
    if robust_sigma < 1e-8:
        robust_sigma = float(np.std(residual))
    robust_sigma = max(robust_sigma, 1e-8)

    z_scores = abs_residual / robust_sigma
    exceed_mask = z_scores > residual_z_threshold
    exceed_count = int(np.sum(exceed_mask))
    exceed_ratio = float(exceed_count / T) if T > 0 else 0.0
    global_max_score = float(np.max(z_scores)) if T > 0 else 0.0
    top_t = int(np.argmax(z_scores)) if T > 0 else 0

    top_point: TopPoint = {
        't_index': top_t,
        'dim_index': 0,
        'timestamp_ms': _timestamp_at(timestamps_ms, top_t),
        'score': float(z_scores[top_t]),
        'z': float(z_scores[top_t]),
        'z_point_max': float(z_scores[top_t]),
    }

    raw_segments = _build_contiguous_segments(exceed_mask)
    valid_segments = [seg for seg in raw_segments if (seg[1] - seg[0]) >= min_continuous_points]

    events: List[DetectionEvent] = []
    for seg_idx, (start, end) in enumerate(valid_segments):
        seg_scores = z_scores[start:end]
        local_max = float(np.max(seg_scores))
        local_top_t = int(start + np.argmax(seg_scores))
        event_type = 'spike' if (end - start) <= 2 else 'trend'
        ev: DetectionEvent = {
            'event_id': f'prophet-{seg_idx}',
            'detector': 'detect_prophet',
            'event_type': event_type,
            'score': local_max,
            'span': {'start': start, 'end': end},
            'ts_start': _timestamp_at(timestamps_ms, start),
            'ts_end': _timestamp_at(timestamps_ms, end - 1),
            'top_point': {
                't_index': local_top_t,
                'dim_index': 0,
                'timestamp_ms': _timestamp_at(timestamps_ms, local_top_t),
                'score': local_max,
                'z': local_max,
                'z_point_max': local_max,
            },
            'details': {
                'segment_length_points': end - start,
                'residual_center': center,
                'residual_sigma': robust_sigma,
                'used_baseline': False,
            },
        }
        events.append(ev)

    top_indices = np.argsort(z_scores)[-5:][::-1].tolist() if T > 0 else []
    top_scores = [float(z_scores[i]) for i in top_indices]

    result: DetectionResultBase = {
        'detector': 'detect_prophet',
        'score': global_max_score,
        'threshold': residual_z_threshold,
        'events': events,
        'exceed_count': exceed_count,
        'exceed_ratio': exceed_ratio,
        'top_indices': top_indices,
        'top_scores': top_scores,
        'top_point': top_point,
        'details': {
            'method': 'prophet_forecast_residual',
            'points': int(T),
            'dims': int(N),
            'n_changepoints': int(n_changepoints),
            'changepoint_prior_scale': changepoint_prior_scale,
            'interval_width': interval_width,
            'residual_center': center,
            'residual_sigma': robust_sigma,
            'yhat_at_top': float(yhat[top_t]),
            'residual_at_top': float(residual[top_t]),
            'min_continuous_points': min_continuous_points,
        },
    }
    return result  # type: ignore[return-value]
