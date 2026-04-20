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


def _local_shift_profile(
    x: np.ndarray,
    *,
    min_segment_points: int,
    context_points: int,
    sigma_fallback: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = int(x.shape[0])
    scores = np.zeros(T, dtype=float)
    deltas = np.zeros(T, dtype=float)
    left_means = np.zeros(T, dtype=float)
    right_means = np.zeros(T, dtype=float)
    for t in range(int(min_segment_points), T - int(min_segment_points)):
        left_start = max(0, t - int(context_points))
        right_end = min(T, t + int(context_points))
        left = np.asarray(x[left_start:t], dtype=float)
        right = np.asarray(x[t:right_end], dtype=float)
        if left.size < int(min_segment_points) or right.size < int(min_segment_points):
            continue
        left_mean = float(np.mean(left))
        right_mean = float(np.mean(right))
        delta = abs(right_mean - left_mean)
        sigma_t = _robust_scale(
            np.concatenate([left - left_mean, right - right_mean], axis=0)
        )
        sigma_t = max(float(sigma_t), float(sigma_fallback))
        scores[t] = float(delta / sigma_t)
        deltas[t] = float(delta)
        left_means[t] = left_mean
        right_means[t] = right_mean
    return scores, deltas, left_means, right_means


def _bridge_mask(mask: np.ndarray, *, bridge_gap_points: int) -> np.ndarray:
    return _bridge_small_gaps(mask, max_gap=max(0, int(bridge_gap_points)))


def _segment_slope_magnitude(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size < 3:
        return 0.0
    xs = np.arange(arr.size, dtype=float)
    x_centered = xs - float(np.mean(xs))
    y_centered = arr - float(np.mean(arr))
    denom = float(np.sum(x_centered * x_centered))
    if denom < 1e-8:
        return 0.0
    slope = float(np.sum(x_centered * y_centered) / denom)
    return abs(slope)


def _tail_regime_match_ratios(
    values: np.ndarray,
    *,
    reference_mean: float,
    regime_mean: float,
    match_band: float,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    ref_ratio = float(np.mean(np.abs(arr - reference_mean) <= float(match_band)))
    regime_ratio = float(np.mean(np.abs(arr - regime_mean) <= float(match_band)))
    return ref_ratio, regime_ratio


def _extract_shift_body(
    x: np.ndarray,
    *,
    split_idx: int,
    left_mean: float,
    right_mean: float,
    sigma: float,
    delta: float,
    min_shift_delta: float,
    min_continuous_points: int,
    bridge_gap_points: int,
    max_body_span_points: int,
    start_tolerance_points: int,
    stability_ratio_threshold: float,
    slope_ratio_threshold: float,
    plateau_guard_max_body_points: int,
    plateau_guard_window_points: int,
    plateau_guard_reference_ratio_threshold: float,
    plateau_guard_reference_margin: float,
    interior_far_tail_gap_points: int,
    interior_far_tail_min_split_score: float,
    late_tail_min_gap_points: int,
    late_tail_max_gap_points: int,
    late_tail_min_split_idx: int,
    late_tail_min_split_score: float,
    edge_tail_max_gap_points: int,
    edge_tail_min_split_idx: int,
    edge_tail_min_body_points: int,
    edge_tail_min_split_score: float,
) -> Optional[Tuple[int, int, float, str]]:
    if delta < float(min_shift_delta):
        return None

    direction = 1.0 if right_mean >= left_mean else -1.0
    sigma0 = max(float(sigma), 1e-2)
    support_threshold = max(float(min_shift_delta), 0.35 * float(delta), 0.5 * sigma0)
    body_band = max(1.75 * sigma0, 0.45 * float(delta))

    def build_mask(regime_mean: float, reference_mean: float) -> np.ndarray:
        shifted_enough = direction * (x - reference_mean) >= float(support_threshold)
        close_to_regime = np.abs(x - regime_mean) <= float(body_band)
        return shifted_enough & close_to_regime

    side_candidates: List[Tuple[int, int, float, str]] = []

    # Right-side sustained body anchored at the split.
    right_mask = build_mask(right_mean, left_mean)
    right_mask[: int(split_idx)] = False
    right_mask = _bridge_mask(right_mask, bridge_gap_points=bridge_gap_points)
    for start, end in _build_contiguous_segments(right_mask):
        if int(start) > int(split_idx) + int(start_tolerance_points):
            continue
        start = max(int(start), int(split_idx))
        if (int(end) - int(start)) < int(min_continuous_points):
            continue
        end = min(int(end), int(start) + int(max_body_span_points))
        seg = np.asarray(x[start:end], dtype=float)
        if seg.size < int(min_continuous_points):
            continue
        stability = float(np.mean(np.abs(seg - right_mean) <= float(body_band)))
        if stability < float(stability_ratio_threshold):
            continue
        slope_mag = _segment_slope_magnitude(seg)
        if (slope_mag * seg.size) > max(float(slope_ratio_threshold) * float(delta), 2.0 * sigma0):
            continue
        split_score = float(delta / sigma0)
        remaining_points = int(x.shape[0]) - int(end)
        if (
            remaining_points >= int(interior_far_tail_gap_points)
            and split_score < float(interior_far_tail_min_split_score)
        ):
            continue
        if (
            int(split_idx) >= int(late_tail_min_split_idx)
            and int(late_tail_min_gap_points) <= remaining_points <= int(late_tail_max_gap_points)
            and split_score < float(late_tail_min_split_score)
        ):
            continue
        if (
            int(split_idx) >= int(edge_tail_min_split_idx)
            and remaining_points <= int(edge_tail_max_gap_points)
            and seg.size >= int(edge_tail_min_body_points)
            and split_score < float(edge_tail_min_split_score)
        ):
            continue
        if (
            seg.size <= int(plateau_guard_max_body_points)
            and int(end) < int(x.shape[0]) - int(plateau_guard_window_points)
        ):
            tail_end = min(int(x.shape[0]), int(end) + int(plateau_guard_window_points))
            tail = np.asarray(x[int(end):tail_end], dtype=float)
            if tail.size >= int(min_continuous_points):
                match_band = max(1.0 * sigma0, 0.25 * float(delta))
                tail_ref_ratio, tail_regime_ratio = _tail_regime_match_ratios(
                    tail,
                    reference_mean=float(left_mean),
                    regime_mean=float(right_mean),
                    match_band=float(match_band),
                )
                if (
                    tail_ref_ratio >= float(plateau_guard_reference_ratio_threshold)
                    and tail_ref_ratio > tail_regime_ratio + float(plateau_guard_reference_margin)
                ):
                    continue
        segment_delta = abs(float(np.mean(seg)) - float(left_mean))
        segment_score = float((segment_delta / sigma0) * stability * min(2.0, seg.size / max(int(min_continuous_points), 1)))
        side_candidates.append((int(start), int(end), segment_score, "right"))

    # Left-side sustained body ending at the split.
    left_mask = build_mask(left_mean, right_mean)
    left_mask[int(split_idx) :] = False
    left_mask = _bridge_mask(left_mask, bridge_gap_points=bridge_gap_points)
    for start, end in _build_contiguous_segments(left_mask):
        if int(end) < int(split_idx) - int(start_tolerance_points):
            continue
        end = min(int(end), int(split_idx))
        start = max(int(start), int(end) - int(max_body_span_points))
        if (int(end) - int(start)) < int(min_continuous_points):
            continue
        seg = np.asarray(x[start:end], dtype=float)
        if seg.size < int(min_continuous_points):
            continue
        stability = float(np.mean(np.abs(seg - left_mean) <= float(body_band)))
        if stability < float(stability_ratio_threshold):
            continue
        slope_mag = _segment_slope_magnitude(seg)
        if (slope_mag * seg.size) > max(float(slope_ratio_threshold) * float(delta), 2.0 * sigma0):
            continue
        segment_delta = abs(float(np.mean(seg)) - float(right_mean))
        segment_score = float((segment_delta / sigma0) * stability * min(2.0, seg.size / max(int(min_continuous_points), 1)))
        side_candidates.append((int(start), int(end), segment_score, "left"))

    if not side_candidates:
        return None
    side_candidates.sort(key=lambda item: (-float(item[2]), int(item[0]), int(item[1])))
    return side_candidates[0]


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

    context_points = int(max(8, min(24, T // 5)))
    max_body_span_points = int(max(24, min(64, T // 2 + 8)))
    start_tolerance_points = 4
    stability_ratio_threshold = 0.65
    slope_ratio_threshold = 0.75
    plateau_guard_max_body_points = int(max(12, min(24, context_points)))
    plateau_guard_window_points = int(max(8, min(16, context_points)))
    plateau_guard_reference_ratio_threshold = 0.85
    plateau_guard_reference_margin = 0.35
    interior_far_tail_gap_points = int(max(48, 3 * plateau_guard_window_points))
    interior_far_tail_min_split_score = 5.5
    late_tail_min_gap_points = 6
    late_tail_max_gap_points = 20
    late_tail_min_split_idx = 75
    late_tail_min_split_score = 3.5
    edge_tail_max_gap_points = 5
    edge_tail_min_split_idx = 85
    edge_tail_min_body_points = 18
    edge_tail_min_split_score = 4.5

    z_scores, deltas, left_means, right_means = _local_shift_profile(
        x,
        min_segment_points=max(2, int(min_continuous_points)),
        context_points=int(context_points),
        sigma_fallback=sigma0_default,
    )
    pooled_sigmas = np.full(T, sigma0_default, dtype=float)
    for t in range(T):
        if z_scores[t] <= 0.0:
            continue
        pooled_sigmas[t] = float(max(deltas[t] / max(z_scores[t], 1e-8), 1e-2))

    top_t = int(np.argmax(z_scores)) if T > 0 else 0
    score = float(z_scores[top_t]) if T > 0 else 0.0
    left_mean = float(left_means[top_t])
    right_mean = float(right_means[top_t])
    sigma0 = float(pooled_sigmas[top_t]) if T > 0 else sigma0_default

    best_body = None
    if score >= float(threshold) and deltas[top_t] >= float(min_shift_delta):
        best_body = _extract_shift_body(
            x,
            split_idx=int(top_t),
            left_mean=float(left_mean),
            right_mean=float(right_mean),
            sigma=float(sigma0),
            delta=float(deltas[top_t]),
            min_shift_delta=float(min_shift_delta),
            min_continuous_points=int(min_continuous_points),
            bridge_gap_points=int(bridge_gap_points),
            max_body_span_points=int(max_body_span_points),
            start_tolerance_points=int(start_tolerance_points),
            stability_ratio_threshold=float(stability_ratio_threshold),
            slope_ratio_threshold=float(slope_ratio_threshold),
            plateau_guard_max_body_points=int(plateau_guard_max_body_points),
            plateau_guard_window_points=int(plateau_guard_window_points),
            plateau_guard_reference_ratio_threshold=float(plateau_guard_reference_ratio_threshold),
            plateau_guard_reference_margin=float(plateau_guard_reference_margin),
            interior_far_tail_gap_points=int(interior_far_tail_gap_points),
            interior_far_tail_min_split_score=float(interior_far_tail_min_split_score),
            late_tail_min_gap_points=int(late_tail_min_gap_points),
            late_tail_max_gap_points=int(late_tail_max_gap_points),
            late_tail_min_split_idx=int(late_tail_min_split_idx),
            late_tail_min_split_score=float(late_tail_min_split_score),
            edge_tail_max_gap_points=int(edge_tail_max_gap_points),
            edge_tail_min_split_idx=int(edge_tail_min_split_idx),
            edge_tail_min_body_points=int(edge_tail_min_body_points),
            edge_tail_min_split_score=float(edge_tail_min_split_score),
        )

    exceed_mask = np.zeros(T, dtype=bool)
    if best_body is not None:
        exceed_mask[int(best_body[0]) : int(best_body[1])] = True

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
        if best_body is not None and best_body[3] == "left":
            reference_mean = right_mean
        else:
            reference_mean = left_mean
        seg_scores = np.abs(x[start:end] - reference_mean) / sigma0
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
                    "selected_side": str(best_body[3]) if best_body is not None else "none",
                    "context_points": int(context_points),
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
            "selected_side": str(best_body[3]) if best_body is not None else "none",
            "context_points": int(context_points),
            "max_body_span_points": int(max_body_span_points),
            "start_tolerance_points": int(start_tolerance_points),
            "stability_ratio_threshold": float(stability_ratio_threshold),
            "slope_ratio_threshold": float(slope_ratio_threshold),
            "plateau_guard_max_body_points": int(plateau_guard_max_body_points),
            "plateau_guard_window_points": int(plateau_guard_window_points),
            "plateau_guard_reference_ratio_threshold": float(plateau_guard_reference_ratio_threshold),
            "plateau_guard_reference_margin": float(plateau_guard_reference_margin),
            "interior_far_tail_gap_points": int(interior_far_tail_gap_points),
            "interior_far_tail_min_split_score": float(interior_far_tail_min_split_score),
            "late_tail_min_gap_points": int(late_tail_min_gap_points),
            "late_tail_max_gap_points": int(late_tail_max_gap_points),
            "late_tail_min_split_idx": int(late_tail_min_split_idx),
            "late_tail_min_split_score": float(late_tail_min_split_score),
            "edge_tail_max_gap_points": int(edge_tail_max_gap_points),
            "edge_tail_min_split_idx": int(edge_tail_min_split_idx),
            "edge_tail_min_body_points": int(edge_tail_min_body_points),
            "edge_tail_min_split_score": float(edge_tail_min_split_score),
        },
    }


def detect_mean_shift(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    return mean_shift_window(X=X, timestamps_ms=timestamps_ms, **cfg)
