from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mcp_server.schemas.detection import DetectionEvent, DetectionResultBase, TopPoint

try:  # pragma: no cover - optional dependency
    import stumpy  # type: ignore
except Exception:  # pragma: no cover - import error is handled by deterministic fallback
    stumpy = None  # type: ignore[assignment]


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


def _robust_scale(x: np.ndarray) -> float:
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))
    sigma = 1.4826 * mad
    if sigma < 1e-8:
        sigma = float(np.std(x))
    return max(float(sigma), 1e-8)


def _sliding_windows(series: np.ndarray, m: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.asarray(series, dtype=float), m)


def _z_normalize_rows(windows: np.ndarray) -> np.ndarray:
    means = np.mean(windows, axis=1, keepdims=True)
    stds = np.std(windows, axis=1, keepdims=True)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return (windows - means) / stds


def _fallback_matrix_profile(series: np.ndarray, *, m: int, exclusion_zone_points: int) -> np.ndarray:
    windows = _sliding_windows(series, m)
    z_windows = _z_normalize_rows(windows)
    count = int(z_windows.shape[0])
    profile = np.full(count, np.inf, dtype=float)
    for i in range(count):
        left = max(0, i - int(exclusion_zone_points))
        right = min(count, i + int(exclusion_zone_points) + 1)
        best = np.inf
        for j in range(count):
            if left <= j < right:
                continue
            dist = float(np.linalg.norm(z_windows[i] - z_windows[j]))
            if np.isfinite(dist) and dist < best:
                best = dist
        if np.isfinite(best):
            profile[i] = best
    return profile


def _compute_matrix_profile(
    series: np.ndarray,
    *,
    m: int,
    exclusion_zone_points: int,
) -> Tuple[np.ndarray, str]:
    if stumpy is not None:
        try:
            mp = stumpy.stump(np.asarray(series, dtype=float), m=m, ignore_trivial=True)
            profile = np.asarray(mp[:, 0], dtype=float).reshape(-1)
            return profile, "stumpy"
        except Exception:
            pass
    return _fallback_matrix_profile(series, m=m, exclusion_zone_points=exclusion_zone_points), "local_fallback"


def _profile_to_scores(profile: np.ndarray) -> np.ndarray:
    scores = np.asarray(profile, dtype=float).reshape(-1)
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return np.zeros_like(scores, dtype=float)
    median = float(np.median(finite))
    sigma = _robust_scale(finite)
    out = np.zeros_like(scores, dtype=float)
    valid = np.isfinite(scores)
    out[valid] = (scores[valid] - median) / sigma
    out[~valid] = 0.0
    return out


def _pick_discord_indices(
    score_profile: np.ndarray,
    *,
    score_threshold: float,
    max_discords: int,
    min_gap_points: int,
) -> List[int]:
    ranked = np.argsort(score_profile)[::-1].tolist()
    selected: List[int] = []
    for idx in ranked:
        score = float(score_profile[idx])
        if score < float(score_threshold):
            break
        if any(abs(int(idx) - int(existing)) < int(min_gap_points) for existing in selected):
            continue
        selected.append(int(idx))
        if len(selected) >= int(max_discords):
            break
    selected.sort()
    return selected


def _pick_top_point(series: np.ndarray, start: int, end: int) -> int:
    segment = np.asarray(series[start:end], dtype=float)
    if segment.size == 0:
        return int(start)
    seg_median = float(np.median(segment))
    offset = int(np.argmax(np.abs(segment - seg_median)))
    return int(start + offset)


def detect_matrix_profile(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    window_size_points = int(cfg.get("window_size_points", 12))
    max_discords = int(cfg.get("max_discords", 1))
    score_threshold = float(cfg.get("score_threshold", 2.5))
    min_event_points = int(cfg.get("min_event_points", 4))
    max_event_span_points = int(cfg.get("max_event_span_points", 12))
    exclusion_zone_ratio = float(cfg.get("exclusion_zone_ratio", 0.5))

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError("detect_matrix_profile strictly requires univariate data (N=1).")
    if window_size_points < int(min_event_points):
        raise ValueError("window_size_points must be >= min_event_points.")
    if T < max(int(window_size_points) + 4, 12):
        raise ValueError(
            f"Window size {T} is too short for matrix-profile detection with window_size_points={window_size_points}."
        )

    series = np.asarray(X_mat[:, 0], dtype=float)
    if np.isnan(series).any():
        raise ValueError("detect_matrix_profile does not accept NaN values. Please preprocess missing points first.")
    series_median = float(np.median(series))
    series_sigma = _robust_scale(series)

    subseq_count = int(T - window_size_points + 1)
    exclusion_zone_points = max(1, int(round(float(window_size_points) * float(exclusion_zone_ratio))))
    raw_profile, backend = _compute_matrix_profile(
        series,
        m=int(window_size_points),
        exclusion_zone_points=int(exclusion_zone_points),
    )
    if int(raw_profile.shape[0]) != int(subseq_count):
        raise ValueError(
            f"matrix-profile backend returned profile length {raw_profile.shape[0]} but expected {subseq_count}"
        )

    score_profile = _profile_to_scores(raw_profile)
    discord_indices = _pick_discord_indices(
        score_profile,
        score_threshold=float(score_threshold),
        max_discords=int(max_discords),
        min_gap_points=max(int(min_event_points), int(window_size_points)),
    )

    events: List[DetectionEvent] = []
    covered_points = np.zeros(T, dtype=bool)
    for idx, start in enumerate(discord_indices):
        span_len = min(int(window_size_points), int(max_event_span_points))
        end = int(min(T, int(start) + int(span_len)))
        if (end - int(start)) < int(min_event_points):
            continue
        edge_distance = int(min(int(start), max(0, T - int(end))))
        # Boundary subsequences are too brittle to treat as formal compact alarms in this first rollout.
        if edge_distance < 2:
            continue
        top_t = _pick_top_point(series, int(start), int(end))
        local_score = float(score_profile[int(start)])
        if local_score < float(score_threshold):
            continue
        segment_peak_z = float(np.max(np.abs(series[int(start):int(end)] - series_median)) / max(series_sigma, 1e-8))
        if segment_peak_z < 3.0:
            continue
        events.append(
            {
                "event_id": f"matrix-profile-{idx}",
                "detector": "detect_matrix_profile",
                "event_type": "pattern_break",
                "score": local_score,
                "span": {"start": int(start), "end": int(end)},
                "ts_start": _timestamp_at(timestamps_ms, int(start)),
                "ts_end": _timestamp_at(timestamps_ms, int(end) - 1),
                "top_point": {
                    "t_index": int(top_t),
                    "dim_index": 0,
                    "timestamp_ms": _timestamp_at(timestamps_ms, int(top_t)),
                    "score": float(local_score),
                    "z": float(local_score),
                    "z_point_max": float(local_score),
                },
                "details": {
                    "subsequence_start": int(start),
                    "subsequence_end": int(end),
                    "window_size_points": int(window_size_points),
                    "edge_distance_points": int(edge_distance),
                    "segment_peak_z": float(segment_peak_z),
                    "nearest_neighbor_distance": (
                        float(raw_profile[int(start)]) if np.isfinite(raw_profile[int(start)]) else None
                    ),
                    "exclusion_zone_points": int(exclusion_zone_points),
                    "backend": backend,
                },
            }
        )
        covered_points[int(start) : int(end)] = True

    ranked_indices = sorted(discord_indices, key=lambda idx: float(score_profile[int(idx)]), reverse=True)
    if ranked_indices:
        global_top_start = int(ranked_indices[0])
    else:
        global_top_start = int(np.argmax(score_profile)) if score_profile.size > 0 else 0
    top_end = int(min(T, global_top_start + min(int(window_size_points), int(max_event_span_points))))
    global_top_t = _pick_top_point(series, int(global_top_start), int(top_end))
    global_top_score = float(score_profile[int(global_top_start)]) if score_profile.size > 0 else 0.0

    top_point: TopPoint = {
        "t_index": int(global_top_t),
        "dim_index": 0,
        "timestamp_ms": _timestamp_at(timestamps_ms, int(global_top_t)),
        "score": float(global_top_score),
        "z": float(global_top_score),
        "z_point_max": float(global_top_score),
    }

    finite_scores = score_profile[np.isfinite(score_profile)]
    result: DetectionResultBase = {
        "detector": "detect_matrix_profile",  # type: ignore[typeddict-item]
        "score": float(np.max(finite_scores)) if finite_scores.size else 0.0,
        "threshold": float(score_threshold),
        "events": events,  # type: ignore[typeddict-item]
        "exceed_count": int(np.sum(covered_points)),  # type: ignore[typeddict-item]
        "exceed_ratio": float(np.sum(covered_points) / max(T, 1)),  # type: ignore[typeddict-item]
        "top_indices": [int(idx) for idx in ranked_indices],  # type: ignore[typeddict-item]
        "top_scores": [float(score_profile[int(idx)]) for idx in ranked_indices],  # type: ignore[typeddict-item]
        "top_point": top_point,  # type: ignore[typeddict-item]
        "details": {
            "method": "matrix_profile_discord",
            "backend": backend,
            "window_size_points": int(window_size_points),
            "max_discords": int(max_discords),
            "min_event_points": int(min_event_points),
            "max_event_span_points": int(max_event_span_points),
            "exclusion_zone_points": int(exclusion_zone_points),
            "discord_indices": [int(idx) for idx in ranked_indices],
            "profile_scores": [float(score_profile[int(idx)]) for idx in ranked_indices[:5]],
        },
    }
    return result  # type: ignore[return-value]
