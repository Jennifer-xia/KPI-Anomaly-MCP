from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mcp_server.schemas.detection import DetectionEvent, DetectionResultBase, TopPoint

try:  # pragma: no cover - optional dependency
    import ruptures as rpt  # type: ignore
except Exception:  # pragma: no cover - import error is handled by deterministic fallback
    rpt = None  # type: ignore[assignment]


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


def _local_change_profile(series: np.ndarray, min_segment_points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(series.shape[0])
    scores = np.zeros(n, dtype=float)
    left_means = np.full(n, np.nan, dtype=float)
    right_means = np.full(n, np.nan, dtype=float)
    if n >= 3:
        sigma = _robust_scale(np.diff(series))
    else:
        sigma = _robust_scale(series)
    context = max(int(min_segment_points), min(12, max(4, n // 6)))
    for t in range(int(min_segment_points), n - int(min_segment_points)):
        left = series[max(0, t - context) : t]
        right = series[t : min(n, t + context)]
        if left.size < int(min_segment_points) or right.size < int(min_segment_points):
            continue
        left_mean = float(np.mean(left))
        right_mean = float(np.mean(right))
        left_means[t] = left_mean
        right_means[t] = right_mean
        scores[t] = abs(right_mean - left_mean) / sigma
    return scores, left_means, right_means


def _pick_change_points_from_profile(
    scores: np.ndarray,
    *,
    min_segment_points: int,
    max_change_points: int,
    score_threshold: float,
) -> List[int]:
    ranked = np.argsort(scores)[::-1].tolist()
    min_gap = max(int(min_segment_points), 6)
    selected: List[int] = []
    for idx in ranked:
        score = float(scores[idx])
        if score < float(score_threshold):
            break
        if any(abs(int(idx) - int(existing)) < min_gap for existing in selected):
            continue
        selected.append(int(idx))
        if len(selected) >= int(max_change_points):
            break
    selected.sort()
    return selected


def _dedupe_change_points(points: List[int], scores: np.ndarray, *, min_segment_points: int) -> List[int]:
    min_gap = max(int(min_segment_points), 6)
    ranked = sorted({int(point) for point in points}, key=lambda idx: (-float(scores[idx]), int(idx)))
    selected: List[int] = []
    for idx in ranked:
        if any(abs(int(idx) - int(existing)) < min_gap for existing in selected):
            continue
        selected.append(int(idx))
    selected.sort()
    return selected


def _ruptures_change_points(
    series: np.ndarray,
    *,
    min_segment_points: int,
    max_change_points: int,
    jump: int,
    penalty: float,
) -> List[int]:
    if rpt is None:
        return []
    signal = np.asarray(series, dtype=float).reshape(-1, 1)
    candidates: List[int] = []
    try:
        algo = rpt.Pelt(model="l2", min_size=int(min_segment_points), jump=int(jump)).fit(signal)
        candidates = [int(cp) for cp in algo.predict(pen=float(penalty))]
    except Exception:
        candidates = []
    if not candidates:
        try:
            algo = rpt.Binseg(model="l2", jump=int(jump), min_size=int(min_segment_points)).fit(signal)
            candidates = [int(cp) for cp in algo.predict(n_bkps=int(max_change_points))]
        except Exception:
            candidates = []
    n = int(series.shape[0])
    return sorted({int(cp) for cp in candidates if 0 < int(cp) < n})


def _local_jump_magnitude(series: np.ndarray, cp: int) -> float:
    if cp <= 0 or cp >= int(series.shape[0]):
        return 0.0
    return float(abs(float(series[int(cp)]) - float(series[int(cp) - 1])))


def detect_ruptures(
    X: Any,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    score_threshold = float(cfg.get("score_threshold", 3.0))
    min_segment_points = int(cfg.get("min_segment_points", 4))
    max_change_points = int(cfg.get("max_change_points", 2))
    jump = int(cfg.get("jump", 1))
    penalty = float(cfg.get("penalty", 8.0))
    max_event_span_points = int(cfg.get("max_event_span_points", 16))
    min_event_anchor_points = int(cfg.get("min_event_anchor_points", 6))
    dominance_ratio_threshold = float(cfg.get("dominance_ratio_threshold", 1.18))
    dominance_margin = float(cfg.get("dominance_margin", 0.45))
    sharpness_ratio_threshold = 0.25

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError("detect_ruptures strictly requires univariate data (N=1).")
    if T < max(12, 2 * min_segment_points + 2):
        raise ValueError(
            f"Window size {T} is too short for stable change-point detection with min_segment_points={min_segment_points}."
        )

    series = X_mat[:, 0]
    if np.isnan(series).any():
        raise ValueError("detect_ruptures does not accept NaN values. Please preprocess missing points first.")

    scores, left_means, right_means = _local_change_profile(series, min_segment_points=min_segment_points)
    candidate_change_points = _ruptures_change_points(
        series,
        min_segment_points=min_segment_points,
        max_change_points=max_change_points,
        jump=jump,
        penalty=penalty,
    )
    if candidate_change_points:
        candidate_change_points = [
            int(cp) for cp in candidate_change_points if float(scores[int(cp)]) >= float(score_threshold)
        ]
    if not candidate_change_points:
        candidate_change_points = _pick_change_points_from_profile(
            scores,
            min_segment_points=min_segment_points,
            max_change_points=max_change_points,
            score_threshold=score_threshold,
        )
    candidate_change_points = _dedupe_change_points(
        candidate_change_points,
        scores,
        min_segment_points=min_segment_points,
    )

    ranked_change_points = sorted(
        [int(cp) for cp in candidate_change_points],
        key=lambda idx: (-float(scores[int(idx)]), int(idx)),
    )
    best_cp = int(ranked_change_points[0]) if ranked_change_points else None
    best_score = float(scores[best_cp]) if best_cp is not None else 0.0
    second_score = float(scores[ranked_change_points[1]]) if len(ranked_change_points) >= 2 else 0.0
    strongest_is_dominant = bool(
        best_cp is not None
        and (
            len(ranked_change_points) <= 1
            or best_score >= (second_score * float(dominance_ratio_threshold))
            or (best_score - second_score) >= float(dominance_margin)
        )
    )
    formal_change_points: List[int]
    if best_cp is None:
        formal_change_points = []
    elif strongest_is_dominant:
        formal_change_points = [int(best_cp)]
    else:
        formal_change_points = [int(best_cp)]

    boundaries = [0] + sorted(formal_change_points) + [int(T)]
    events: List[DetectionEvent] = []
    top_indices = np.argsort(scores)[-5:][::-1].tolist() if T > 0 else []
    top_scores = [float(scores[i]) for i in top_indices]

    for idx, cp in enumerate(formal_change_points):
        left_bound = int(boundaries[idx])
        right_bound = int(boundaries[idx + 2])
        event_start = int(cp)
        event_end = int(right_bound)
        if (event_end - event_start) < int(min_segment_points):
            continue

        left_mean = float(left_means[cp]) if np.isfinite(left_means[cp]) else float(np.mean(series[left_bound:event_start]))
        right_mean = float(right_means[cp]) if np.isfinite(right_means[cp]) else float(np.mean(series[event_start:event_end]))
        delta = abs(right_mean - left_mean)
        local_jump = _local_jump_magnitude(series, int(cp))
        sharpness_ratio = float(local_jump / max(delta, 1e-8))
        local_score = float(scores[cp])
        if local_score < float(score_threshold):
            continue
        if sharpness_ratio < float(sharpness_ratio_threshold):
            continue

        seg_values = series[event_start:event_end]
        if seg_values.size == 0:
            continue
        top_offset = int(np.argmax(np.abs(seg_values - left_mean)))
        top_t = int(event_start + top_offset)
        full_segment_start = int(event_start)
        full_segment_end = int(event_end)
        segment_len = int(full_segment_end - full_segment_start)
        anchor_len = int(
            min(
                max(int(min_event_anchor_points), int(min_segment_points) + 2),
                max(int(max_event_span_points), int(min_event_anchor_points)),
                max(segment_len, 1),
            )
        )
        if segment_len <= int(max_event_span_points):
            anchor_start = int(full_segment_start)
            anchor_end = int(full_segment_end)
        else:
            anchor_start = int(max(full_segment_start, min(int(top_t) - 2, full_segment_end - anchor_len)))
            anchor_end = int(min(full_segment_end, anchor_start + anchor_len))
            if (anchor_end - anchor_start) < int(min_event_anchor_points):
                anchor_start = int(full_segment_start)
                anchor_end = int(min(full_segment_end, anchor_start + max(int(min_event_anchor_points), anchor_len)))
        events.append(
            {
                "event_id": f"ruptures-{idx}",
                "detector": "detect_ruptures",
                "event_type": "change_anchor",
                "score": local_score,
                "span": {"start": int(anchor_start), "end": int(anchor_end)},
                "ts_start": _timestamp_at(timestamps_ms, anchor_start),
                "ts_end": _timestamp_at(timestamps_ms, anchor_end - 1),
                "top_point": {
                    "t_index": int(top_t),
                    "dim_index": 0,
                    "timestamp_ms": _timestamp_at(timestamps_ms, top_t),
                    "score": float(local_score),
                    "z": float(local_score),
                    "z_point_max": float(local_score),
                },
                "details": {
                    "is_dominant_event": bool(cp == best_cp and strongest_is_dominant),
                    "dominance_ratio": float(best_score / max(second_score, 1e-6)) if len(ranked_change_points) >= 2 else None,
                    "secondary_score": float(second_score) if len(ranked_change_points) >= 2 else None,
                    "segment_length_points": int(segment_len),
                    "anchor_segment_start": int(anchor_start),
                    "anchor_segment_end": int(anchor_end),
                    "full_segment_start": int(full_segment_start),
                    "full_segment_end": int(full_segment_end),
                    "changepoint_index": int(cp),
                    "left_segment_start": int(left_bound),
                    "left_segment_end": int(full_segment_start),
                    "right_segment_start": int(full_segment_start),
                    "right_segment_end": int(full_segment_end),
                    "left_mean": float(left_mean),
                    "right_mean": float(right_mean),
                    "delta": float(delta),
                    "local_jump": float(local_jump),
                    "sharpness_ratio": float(sharpness_ratio),
                    "backend": "ruptures" if rpt is not None else "local_fallback",
                },
            }
        )

    exceed_count = int(sum(int(ev["span"]["end"]) - int(ev["span"]["start"]) for ev in events))
    exceed_ratio = float(exceed_count / max(T, 1))
    if events:
        best_event = max(events, key=lambda ev: float(ev.get("score", 0.0)))
        best_top = dict(best_event.get("top_point", {}))
        global_score = float(best_event.get("score", 0.0))
    else:
        top_t = int(np.argmax(scores)) if T > 0 else 0
        best_top = {
            "t_index": int(top_t),
            "dim_index": 0,
            "timestamp_ms": _timestamp_at(timestamps_ms, top_t),
            "score": float(scores[top_t]) if T > 0 else 0.0,
            "z": float(scores[top_t]) if T > 0 else 0.0,
            "z_point_max": float(scores[top_t]) if T > 0 else 0.0,
        }
        global_score = float(scores[top_t]) if T > 0 else 0.0

    return {
        "detector": "detect_ruptures",
        "score": float(global_score),
        "threshold": float(score_threshold),
        "events": events,
        "exceed_count": int(exceed_count),
        "exceed_ratio": float(exceed_ratio),
        "top_indices": top_indices,
        "top_scores": top_scores,
        "top_point": best_top,  # type: ignore[typeddict-item]
        "details": {
            "method": "ruptures_change_point_segmentation",
            "backend": "ruptures" if rpt is not None else "local_fallback",
            "points": int(T),
            "dims": int(N),
            "score_threshold": float(score_threshold),
            "min_segment_points": int(min_segment_points),
            "max_change_points": int(max_change_points),
            "dominance_ratio_threshold": float(dominance_ratio_threshold),
            "dominance_margin": float(dominance_margin),
            "strongest_is_dominant": bool(strongest_is_dominant),
            "jump": int(jump),
            "penalty": float(penalty),
            "changepoints": [int(cp) for cp in candidate_change_points],
            "formal_changepoints": [int(cp) for cp in formal_change_points],
            "segments": [
                {"start": int(boundaries[i]), "end": int(boundaries[i + 1])}
                for i in range(len(boundaries) - 1)
            ],
        },
    }
