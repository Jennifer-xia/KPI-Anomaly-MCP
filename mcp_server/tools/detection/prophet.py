from __future__ import annotations

import math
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


def _bridge_small_gaps_without_opposite_seeds(
    mask: np.ndarray,
    *,
    opposite_seed_mask: np.ndarray,
    max_gap: int,
) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool).copy()
    opposite = np.asarray(opposite_seed_mask, dtype=bool).reshape(-1)
    if max_gap <= 0:
        return arr
    n = int(arr.shape[0])
    i = 0
    while i < n:
        if arr[i]:
            i += 1
            continue
        j = i
        while j < n and not arr[j]:
            j += 1
        gap_len = int(j - i)
        left_true = i - 1 >= 0 and bool(arr[i - 1])
        right_true = j < n and bool(arr[j])
        if left_true and right_true and gap_len <= int(max_gap) and not bool(np.any(opposite[i:j])):
            arr[i:j] = True
        i = j
    return arr


def _apply_strong_core_local_fill(
    seed_mask: np.ndarray,
    signed_z_scores: np.ndarray,
    *,
    positive_side: bool,
    min_continuous_points: int,
    strong_core_z_threshold: float,
    support_z_threshold: float,
    local_radius: int,
    edge_distance: int,
    edge_local_radius: int,
    min_density_ratio: float,
    max_filled_segment_length: int,
    opposite_seed_mask: np.ndarray,
) -> np.ndarray:
    seeds = np.asarray(seed_mask, dtype=bool).reshape(-1)
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    opposite = np.asarray(opposite_seed_mask, dtype=bool).reshape(-1)
    out = seeds.copy()
    n = int(seeds.shape[0])

    if local_radius <= 0 or max_filled_segment_length < min_continuous_points:
        return out

    for start, end in _build_contiguous_segments(seeds):
        seg_len = int(end - start)
        if seg_len >= int(min_continuous_points):
            continue

        seg_indices = np.arange(int(start), int(end), dtype=int)
        if seg_indices.size == 0:
            continue
        core_local_idx = int(np.argmax(np.abs(signed_z[seg_indices])))
        core_idx = int(seg_indices[core_local_idx])
        core_strength = float(abs(signed_z[core_idx]))
        if core_strength < float(strong_core_z_threshold):
            continue

        radius = int(edge_local_radius) if (core_idx <= int(edge_distance) or core_idx >= n - 1 - int(edge_distance)) else int(local_radius)
        left = max(0, core_idx - radius)
        right = min(n, core_idx + radius + 1)
        if left >= right:
            continue

        local_indices = np.arange(left, right, dtype=int)
        if positive_side:
            support_mask = signed_z[local_indices] >= float(support_z_threshold)
        else:
            support_mask = signed_z[local_indices] <= -float(support_z_threshold)
        support_indices = local_indices[support_mask]

        if support_indices.size < int(min_continuous_points):
            continue

        fill_start = int(np.min(support_indices))
        fill_end = int(np.max(support_indices)) + 1
        fill_len = int(fill_end - fill_start)
        density_ratio = float(support_indices.size / fill_len) if fill_len > 0 else 0.0

        if fill_len > int(max_filled_segment_length):
            continue
        if density_ratio < float(min_density_ratio):
            continue
        if bool(np.any(opposite[fill_start:fill_end])):
            continue

        out[fill_start:fill_end] = True

    return out


def _scan_local_core_segment(
    signed_z_scores: np.ndarray,
    *,
    positive_side: bool,
    strong_core_z_threshold: float,
    dominant_core_z_threshold: float,
    support_z_threshold: float,
    dominant_support_z_threshold: float,
    edge_support_z_threshold: float,
    scan_radius: int,
    edge_distance: int,
    edge_scan_radius: int,
    min_continuous_points: int,
    min_density_ratio: float,
    max_segment_length: int,
    opposite_seed_mask: np.ndarray,
) -> Optional[Dict[str, Any]]:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    opposite = np.asarray(opposite_seed_mask, dtype=bool).reshape(-1)
    n = int(signed_z.shape[0])
    if n == 0:
        return None

    side_scores = signed_z if positive_side else -signed_z
    core_idx = int(np.argmax(side_scores))
    core_strength = float(side_scores[core_idx])
    if core_strength < float(strong_core_z_threshold):
        return None

    edge_aware_used = bool(core_idx <= int(edge_distance) or core_idx >= n - 1 - int(edge_distance))
    radius = int(edge_scan_radius) if edge_aware_used else int(scan_radius)
    if radius <= 0:
        return None

    support_threshold = (
        float(dominant_support_z_threshold)
        if core_strength >= float(dominant_core_z_threshold)
        else float(support_z_threshold)
    )
    if edge_aware_used:
        support_threshold = min(support_threshold, float(edge_support_z_threshold))

    best: Optional[Dict[str, Any]] = None
    start_min = max(0, core_idx - radius)
    start_max = core_idx
    end_min = core_idx + 1
    end_max = min(n, core_idx + radius + 1)

    for start in range(start_min, start_max + 1):
        for end in range(end_min, end_max + 1):
            seg_len = int(end - start)
            if seg_len < int(min_continuous_points) or seg_len > int(max_segment_length):
                continue
            if not (start <= core_idx < end):
                continue
            if bool(np.any(opposite[start:end])):
                continue

            local = signed_z[start:end]
            if positive_side:
                support_mask = local >= support_threshold
            else:
                support_mask = local <= -support_threshold
            support_mask = np.asarray(support_mask, dtype=bool)
            support_mask[int(core_idx - start)] = True
            support_count = int(np.sum(support_mask))
            if support_count < int(min_continuous_points):
                continue

            density = float(support_count / seg_len) if seg_len > 0 else 0.0
            if density < float(min_density_ratio):
                continue

            support_strength = float(np.sum(np.abs(local[support_mask])))
            centeredness = float(abs(((start + end - 1) / 2.0) - core_idx))
            score = float(support_strength * density)

            candidate = {
                "start": int(start),
                "end": int(end),
                "formation_mode": "strongest_core_scan",
                "core_idx": int(core_idx),
                "core_strength": float(core_strength),
                "support_threshold": float(support_threshold),
                "support_count": int(support_count),
                "density": float(density),
                "edge_aware_used": edge_aware_used,
                "scan_radius_used": int(radius),
                "score": float(score),
                "centeredness": float(centeredness),
                "segment_length_points": int(seg_len),
            }
            if best is None:
                best = candidate
                continue

            if candidate["score"] > best["score"]:
                best = candidate
            elif math.isclose(candidate["score"], best["score"], rel_tol=1e-9, abs_tol=1e-9):
                if candidate["segment_length_points"] < best["segment_length_points"]:
                    best = candidate
                elif candidate["segment_length_points"] == best["segment_length_points"] and candidate["centeredness"] < best["centeredness"]:
                    best = candidate

    return best


def _score_short_band_segment(
    signed_z_scores: np.ndarray,
    *,
    positive_side: bool,
    strong_core_z_threshold: float,
    dominant_core_z_threshold: float,
    support_z_threshold: float,
    dominant_support_z_threshold: float,
    scan_radius: int,
    edge_distance: int,
    edge_scan_radius: int,
    min_segment_length: int,
    max_segment_length: int,
    min_support_count: int,
    min_density_ratio: float,
    min_core_dominance_ratio: float,
    opposite_seed_mask: np.ndarray,
) -> Optional[Dict[str, Any]]:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    opposite = np.asarray(opposite_seed_mask, dtype=bool).reshape(-1)
    n = int(signed_z.shape[0])
    if n == 0:
        return None

    side_scores = signed_z if positive_side else -signed_z
    core_idx = int(np.argmax(side_scores))
    core_strength = float(side_scores[core_idx])
    if core_strength < float(strong_core_z_threshold):
        return None

    edge_aware_used = bool(core_idx <= int(edge_distance) or core_idx >= n - 1 - int(edge_distance))
    radius = int(edge_scan_radius) if edge_aware_used else int(scan_radius)
    if radius <= 0:
        return None

    support_threshold = (
        float(dominant_support_z_threshold)
        if core_strength >= float(dominant_core_z_threshold)
        else float(support_z_threshold)
    )

    exclusion_left = max(0, core_idx - radius)
    exclusion_right = min(n, core_idx + radius + 1)
    distant_scores = np.concatenate(
        [
            side_scores[:exclusion_left],
            side_scores[exclusion_right:],
        ]
    )
    distant_max = float(np.max(distant_scores)) if distant_scores.size > 0 else 0.0
    if distant_max > 0.0:
        dominance_ratio = float(core_strength / distant_max)
    else:
        dominance_ratio = float("inf")
    if dominance_ratio < float(min_core_dominance_ratio):
        return None

    best: Optional[Dict[str, Any]] = None
    start_min = max(0, core_idx - radius)
    start_max = core_idx
    end_min = core_idx + 1
    end_max = min(n, core_idx + radius + 2)

    for start in range(start_min, start_max + 1):
        for end in range(end_min, end_max + 1):
            seg_len = int(end - start)
            if seg_len < int(min_segment_length) or seg_len > int(max_segment_length):
                continue
            if not (start <= core_idx < end):
                continue
            if bool(np.any(opposite[start:end])):
                continue

            local_side_scores = side_scores[start:end]
            support_mask = np.asarray(local_side_scores >= float(support_threshold), dtype=bool)
            support_mask[int(core_idx - start)] = True
            support_count = int(np.sum(support_mask))
            if support_count < int(min_support_count):
                continue

            density = float(support_count / seg_len) if seg_len > 0 else 0.0
            if density < float(min_density_ratio):
                continue

            support_sum = float(np.sum(local_side_scores[support_mask]))
            centeredness = float(abs(((start + end - 1) / 2.0) - core_idx))
            score = float(support_sum * density)
            candidate = {
                "start": int(start),
                "end": int(end),
                "formation_mode": "short_band_residual_score",
                "core_idx": int(core_idx),
                "core_strength": float(core_strength),
                "support_threshold": float(support_threshold),
                "support_count": int(support_count),
                "density": float(density),
                "edge_aware_used": edge_aware_used,
                "scan_radius_used": int(radius),
                "band_score": float(score),
                "core_dominance_ratio": float(dominance_ratio),
                "centeredness": float(centeredness),
                "segment_length_points": int(seg_len),
            }
            if best is None:
                best = candidate
                continue

            if candidate["band_score"] > best["band_score"]:
                best = candidate
            elif math.isclose(candidate["band_score"], best["band_score"], rel_tol=1e-9, abs_tol=1e-9):
                if candidate["segment_length_points"] < best["segment_length_points"]:
                    best = candidate
                elif candidate["segment_length_points"] == best["segment_length_points"] and candidate["centeredness"] < best["centeredness"]:
                    best = candidate

    return best


def _build_prophet_frame(series: np.ndarray, timestamps_ms: Optional[List[int]]) -> pd.DataFrame:
    if timestamps_ms is not None and len(timestamps_ms) == len(series):
        ds = pd.to_datetime(pd.Series(timestamps_ms, dtype='int64'), unit='ms', utc=True).dt.tz_localize(None)
    else:
        ds = pd.date_range(start='2020-01-01', periods=len(series), freq='min')
    return pd.DataFrame({'ds': ds, 'y': series.astype(float)})


def _fit_prophet_and_compute_signed_z(
    series: np.ndarray,
    timestamps_ms: Optional[List[int]],
    *,
    changepoint_prior_scale: float,
    interval_width: float,
    n_changepoints: int,
    fit_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    df_full = _build_prophet_frame(series, timestamps_ms)
    fit_df = df_full
    masked_points = 0

    if fit_mask is not None:
        mask = np.asarray(fit_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != series.shape[0]:
            raise ValueError("fit_mask must align with series length")
        masked_points = int(np.sum(mask))
        fit_df = df_full.loc[~mask].reset_index(drop=True)

    if len(fit_df) < 24:
        raise ValueError(f"Masked Prophet fit is too short ({len(fit_df)} points). Need at least 24 points.")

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
    model.fit(fit_df)
    forecast = model.predict(df_full[['ds']])

    yhat = forecast['yhat'].to_numpy(dtype=float)
    residual = series - yhat
    abs_residual = np.abs(residual)

    center = float(np.median(residual))
    mad = float(np.median(np.abs(residual - center)))
    robust_sigma = 1.4826 * mad
    if robust_sigma < 1e-8:
        robust_sigma = float(np.std(residual))
    robust_sigma = max(robust_sigma, 1e-8)

    centered_residual = residual - center
    signed_z_scores = centered_residual / robust_sigma
    z_scores = np.abs(signed_z_scores)

    return {
        "yhat": yhat,
        "residual": residual,
        "abs_residual": abs_residual,
        "center": center,
        "robust_sigma": robust_sigma,
        "signed_z_scores": signed_z_scores,
        "z_scores": z_scores,
        "masked_points": int(masked_points),
    }


def _strongest_core_summary(signed_z_scores: np.ndarray) -> Dict[str, Any]:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    if signed_z.size == 0:
        return {
            "core_idx": None,
            "core_strength": 0.0,
            "core_sign": "none",
            "positive_side": True,
        }
    core_idx = int(np.argmax(np.abs(signed_z)))
    core_strength = float(abs(signed_z[core_idx]))
    positive_side = bool(signed_z[core_idx] >= 0.0)
    return {
        "core_idx": int(core_idx),
        "core_strength": float(core_strength),
        "core_sign": "positive" if positive_side else "negative",
        "positive_side": positive_side,
    }


def _count_local_same_sign_support(
    signed_z_scores: np.ndarray,
    *,
    core_idx: int,
    positive_side: bool,
    threshold: float,
    radius: int,
) -> int:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    n = int(signed_z.shape[0])
    if not (0 <= core_idx < n):
        return 0
    left = max(0, core_idx - int(radius))
    right = min(n, core_idx + int(radius) + 1)
    local = signed_z[left:right]
    if positive_side:
        return int(np.sum(local >= float(threshold)))
    return int(np.sum(local <= -float(threshold)))


def _count_local_opposite_strong_points(
    signed_z_scores: np.ndarray,
    *,
    core_idx: int,
    positive_side: bool,
    threshold: float,
    radius: int,
) -> int:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    n = int(signed_z.shape[0])
    if not (0 <= core_idx < n):
        return 0
    left = max(0, core_idx - int(radius))
    right = min(n, core_idx + int(radius) + 1)
    local = signed_z[left:right]
    if positive_side:
        return int(np.sum(local <= -float(threshold)))
    return int(np.sum(local >= float(threshold)))


def _build_local_signed_z_snapshot(
    signed_z_scores: np.ndarray,
    *,
    core_idx: Optional[int],
    radius: int,
) -> Dict[int, float]:
    if core_idx is None:
        return {}
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    n = int(signed_z.shape[0])
    left = max(0, int(core_idx) - int(radius))
    right = min(n, int(core_idx) + int(radius) + 1)
    return {int(i): float(signed_z[i]) for i in range(left, right)}


def _should_trigger_stiff(
    signed_z_scores: np.ndarray,
    *,
    segment_records: List[Dict[str, Any]],
    strong_core_z_threshold: float,
    neighbor_support_threshold: float,
    neighbor_support_radius: int,
    opposite_seed_threshold: float,
) -> Optional[Dict[str, Any]]:
    if segment_records:
        return None

    core = _strongest_core_summary(signed_z_scores)
    core_idx = core.get("core_idx")
    core_strength = float(core.get("core_strength", 0.0))
    if core_idx is None or core_strength < float(strong_core_z_threshold):
        return None

    support_count = _count_local_same_sign_support(
        signed_z_scores,
        core_idx=int(core_idx),
        positive_side=bool(core["positive_side"]),
        threshold=float(neighbor_support_threshold),
        radius=int(neighbor_support_radius),
    )
    if support_count < 2:
        return None

    opposite_strong_count = _count_local_opposite_strong_points(
        signed_z_scores,
        core_idx=int(core_idx),
        positive_side=bool(core["positive_side"]),
        threshold=float(opposite_seed_threshold),
        radius=int(neighbor_support_radius),
    )
    if opposite_strong_count > 0:
        return None

    return {
        "core_idx": int(core_idx),
        "core_strength": float(core_strength),
        "core_sign": str(core["core_sign"]),
        "positive_side": bool(core["positive_side"]),
        "neighbor_support_count": int(support_count),
        "opposite_strong_count": int(opposite_strong_count),
    }


def _should_trigger_core_excluded_scale(
    signed_z_scores: np.ndarray,
    *,
    segment_records: List[Dict[str, Any]],
    strong_core_z_threshold: float,
    local_radius: int,
    existing_support_threshold: float,
    secondary_core_z_threshold: float,
    weak_support_threshold: float,
    opposite_seed_threshold: float,
) -> Optional[Dict[str, Any]]:
    if segment_records:
        return None

    core = _strongest_core_summary(signed_z_scores)
    core_idx = core.get("core_idx")
    core_strength = float(core.get("core_strength", 0.0))
    if core_idx is None or core_strength < float(strong_core_z_threshold):
        return None

    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    n = int(signed_z.shape[0])
    left = max(0, int(core_idx) - int(local_radius))
    right = min(n, int(core_idx) + int(local_radius) + 1)
    local_indices = np.arange(left, right, dtype=int)
    if local_indices.size < 3:
        return None

    positive_side = bool(core["positive_side"])
    side_scores = signed_z if positive_side else -signed_z
    local_side_scores = side_scores[local_indices]

    existing_support_mask = local_side_scores >= float(existing_support_threshold)
    support_indices = local_indices[existing_support_mask]
    if support_indices.size != 2:
        return None

    support_strengths = side_scores[support_indices]
    support_order = np.argsort(support_strengths)[::-1]
    support_indices = support_indices[support_order]
    support_strengths = support_strengths[support_order]
    if float(support_strengths[-1]) < float(secondary_core_z_threshold):
        return None

    weak_support_mask = (local_side_scores >= float(weak_support_threshold)) & ~existing_support_mask
    weak_support_indices = local_indices[weak_support_mask]
    if weak_support_indices.size < 1:
        return None

    opposite_local = signed_z[local_indices]
    if positive_side:
        opposite_strong_count = int(np.sum(opposite_local <= -float(opposite_seed_threshold)))
    else:
        opposite_strong_count = int(np.sum(opposite_local >= float(opposite_seed_threshold)))
    if opposite_strong_count > 0:
        return None

    return {
        "core_idx": int(core_idx),
        "core_strength": float(core_strength),
        "core_sign": str(core["core_sign"]),
        "positive_side": positive_side,
        "local_indices": [int(i) for i in local_indices.tolist()],
        "existing_support_indices": [int(i) for i in support_indices.tolist()],
        "existing_support_count": int(support_indices.size),
        "weak_support_indices": [int(i) for i in weak_support_indices.tolist()],
        "weak_support_count": int(weak_support_indices.size),
        "opposite_strong_count": int(opposite_strong_count),
    }


def _recompute_local_signed_z_excluding_top_supports(
    signed_z_scores: np.ndarray,
    *,
    core_idx: int,
    positive_side: bool,
    local_radius: int,
    exclude_top_k: int,
) -> Optional[Dict[str, Any]]:
    signed_z = np.asarray(signed_z_scores, dtype=float).reshape(-1)
    n = int(signed_z.shape[0])
    left = max(0, int(core_idx) - int(local_radius))
    right = min(n, int(core_idx) + int(local_radius) + 1)
    local_indices = np.arange(left, right, dtype=int)
    if local_indices.size < 5:
        return None

    side_scores = signed_z if positive_side else -signed_z
    local_side_scores = side_scores[local_indices]
    same_sign_mask = local_side_scores > 0.0
    same_sign_indices = local_indices[same_sign_mask]
    if same_sign_indices.size < int(exclude_top_k):
        return None

    support_order = np.argsort(side_scores[same_sign_indices])[::-1]
    excluded_indices = same_sign_indices[support_order[: int(exclude_top_k)]]
    keep_mask = ~np.isin(local_indices, excluded_indices)
    keep_values = signed_z[local_indices[keep_mask]]
    if keep_values.size < 3:
        return None

    local_center = float(np.median(keep_values))
    local_mad = float(np.median(np.abs(keep_values - local_center)))
    local_sigma = 1.4826 * local_mad
    if local_sigma < 1e-8:
        local_sigma = float(np.std(keep_values))
    local_sigma = max(local_sigma, 1e-8)

    recalculated_local_z = {
        int(idx): float((signed_z[idx] - local_center) / local_sigma)
        for idx in local_indices
    }
    return {
        "local_indices": [int(i) for i in local_indices.tolist()],
        "excluded_indices": [int(i) for i in excluded_indices.tolist()],
        "local_center": float(local_center),
        "local_sigma": float(local_sigma),
        "local_signed_z": recalculated_local_z,
    }


def _apply_local_snapshot_override(
    signed_z_scores: np.ndarray,
    *,
    local_signed_z_override: Dict[int, float],
) -> np.ndarray:
    out = np.asarray(signed_z_scores, dtype=float).copy()
    for idx, value in local_signed_z_override.items():
        if 0 <= int(idx) < out.shape[0]:
            out[int(idx)] = float(value)
    return out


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
    bridge_gap_points = int(cfg.get('bridge_gap_points', 1))
    strong_core_z_threshold = float(cfg.get('strong_core_z_threshold', 5.0))
    local_support_z_threshold = float(cfg.get('local_support_z_threshold', 2.0))
    strong_core_local_radius = int(cfg.get('strong_core_local_radius', 3))
    edge_distance = int(cfg.get('edge_distance', 2))
    edge_local_radius = int(cfg.get('edge_local_radius', 4))
    dominant_core_z_threshold = float(cfg.get('dominant_core_z_threshold', 8.0))
    dominant_local_support_z_threshold = float(cfg.get('dominant_local_support_z_threshold', 1.8))
    scan_local_radius = int(cfg.get('scan_local_radius', 3))
    edge_scan_radius = int(cfg.get('edge_scan_radius', 4))
    edge_support_z_threshold = float(cfg.get('edge_support_z_threshold', 1.8))
    max_scanned_segment_length = int(cfg.get('max_scanned_segment_length', 6))
    min_local_density_ratio = float(cfg.get('min_local_density_ratio', 0.6))
    max_density_filled_segment_length = int(cfg.get('max_density_filled_segment_length', 6))
    short_band_enabled = bool(cfg.get('short_band_enabled', True))
    short_band_support_z_threshold = float(cfg.get('short_band_support_z_threshold', 1.0))
    short_band_dominant_support_z_threshold = float(cfg.get('short_band_dominant_support_z_threshold', 0.9))
    short_band_scan_radius = int(cfg.get('short_band_scan_radius', 3))
    short_band_edge_scan_radius = int(cfg.get('short_band_edge_scan_radius', 4))
    short_band_min_segment_length = int(cfg.get('short_band_min_segment_length', 3))
    short_band_max_segment_length = int(cfg.get('short_band_max_segment_length', 6))
    short_band_min_support_count = int(cfg.get('short_band_min_support_count', 3))
    short_band_min_density_ratio = float(cfg.get('short_band_min_density_ratio', 0.6))
    short_band_min_core_dominance_ratio = float(cfg.get('short_band_min_core_dominance_ratio', 2.0))
    core_excluded_scale_enabled = bool(cfg.get('core_excluded_scale_enabled', True))
    core_excluded_scale_strong_core_z_threshold = float(cfg.get('core_excluded_scale_strong_core_z_threshold', 8.0))
    core_excluded_scale_existing_support_threshold = float(cfg.get('core_excluded_scale_existing_support_threshold', short_band_support_z_threshold))
    core_excluded_scale_secondary_core_z_threshold = float(cfg.get('core_excluded_scale_secondary_core_z_threshold', 5.0))
    core_excluded_scale_weak_support_threshold = float(cfg.get('core_excluded_scale_weak_support_threshold', 0.2))
    core_excluded_scale_local_radius = int(cfg.get('core_excluded_scale_local_radius', 3))
    core_excluded_scale_exclude_top_k = int(cfg.get('core_excluded_scale_exclude_top_k', 2))
    changepoint_prior_scale = float(cfg.get('changepoint_prior_scale', 0.05))
    interval_width = float(cfg.get('interval_width', 0.80))
    stiff_enabled = bool(cfg.get('stiff_enabled', True))
    stiff_trigger_neighbor_support_threshold = float(cfg.get('stiff_trigger_neighbor_support_threshold', 1.5))
    stiff_trigger_neighbor_radius = int(cfg.get('stiff_trigger_neighbor_radius', 2))
    stiff_opposite_seed_threshold = float(cfg.get('stiff_opposite_seed_threshold', residual_z_threshold))
    stiff_changepoint_prior_scale = float(cfg.get('stiff_changepoint_prior_scale', 0.015))
    stiff_n_changepoints = int(cfg.get('stiff_n_changepoints', 5))
    local_snapshot_radius = int(cfg.get('local_snapshot_radius', 3))

    X_mat = _to_2d(X)
    T, N = X_mat.shape
    if N != 1:
        raise ValueError('Prophet detector strictly requires univariate data (N=1).')
    if T < 24:
        raise ValueError(f'Window size {T} is too short for stable Prophet fitting. Need at least 24 points.')

    series = X_mat[:, 0]
    if np.isnan(series).any():
        raise ValueError('Prophet detector does not accept NaN values. Please preprocess missing points first.')

    n_changepoints = max(1, min(10, T // 6))
    def _build_stage_segments(stage_signed_z_scores: np.ndarray) -> Dict[str, Any]:
        seed_positive = stage_signed_z_scores > residual_z_threshold
        seed_negative = stage_signed_z_scores < -residual_z_threshold

        seed_positive = _bridge_small_gaps_without_opposite_seeds(
            seed_positive,
            opposite_seed_mask=seed_negative,
            max_gap=bridge_gap_points,
        )
        seed_negative = _bridge_small_gaps_without_opposite_seeds(
            seed_negative,
            opposite_seed_mask=seed_positive,
            max_gap=bridge_gap_points,
        )

        seed_positive = _apply_strong_core_local_fill(
            seed_positive,
            stage_signed_z_scores,
            positive_side=True,
            min_continuous_points=min_continuous_points,
            strong_core_z_threshold=strong_core_z_threshold,
            support_z_threshold=local_support_z_threshold,
            local_radius=strong_core_local_radius,
            edge_distance=edge_distance,
            edge_local_radius=edge_local_radius,
            min_density_ratio=min_local_density_ratio,
            max_filled_segment_length=max_density_filled_segment_length,
            opposite_seed_mask=seed_negative,
        )
        seed_negative = _apply_strong_core_local_fill(
            seed_negative,
            stage_signed_z_scores,
            positive_side=False,
            min_continuous_points=min_continuous_points,
            strong_core_z_threshold=strong_core_z_threshold,
            support_z_threshold=local_support_z_threshold,
            local_radius=strong_core_local_radius,
            edge_distance=edge_distance,
            edge_local_radius=edge_local_radius,
            min_density_ratio=min_local_density_ratio,
            max_filled_segment_length=max_density_filled_segment_length,
            opposite_seed_mask=seed_positive,
        )

        standard_positive_segments = [
            {"start": int(start), "end": int(end), "formation_mode": "standard_seed_segment"}
            for start, end in _build_contiguous_segments(seed_positive)
            if (end - start) >= min_continuous_points
        ]
        standard_negative_segments = [
            {"start": int(start), "end": int(end), "formation_mode": "standard_seed_segment"}
            for start, end in _build_contiguous_segments(seed_negative)
            if (end - start) >= min_continuous_points
        ]

        if not standard_positive_segments:
            positive_scan = _scan_local_core_segment(
                stage_signed_z_scores,
                positive_side=True,
                strong_core_z_threshold=strong_core_z_threshold,
                dominant_core_z_threshold=dominant_core_z_threshold,
                support_z_threshold=local_support_z_threshold,
                dominant_support_z_threshold=dominant_local_support_z_threshold,
                edge_support_z_threshold=edge_support_z_threshold,
                scan_radius=scan_local_radius,
                edge_distance=edge_distance,
                edge_scan_radius=edge_scan_radius,
                min_continuous_points=min_continuous_points,
                min_density_ratio=min_local_density_ratio,
                max_segment_length=max_scanned_segment_length,
                opposite_seed_mask=seed_negative,
            )
            if positive_scan is not None:
                standard_positive_segments.append(positive_scan)
            elif short_band_enabled:
                positive_band = _score_short_band_segment(
                    stage_signed_z_scores,
                    positive_side=True,
                    strong_core_z_threshold=strong_core_z_threshold,
                    dominant_core_z_threshold=dominant_core_z_threshold,
                    support_z_threshold=short_band_support_z_threshold,
                    dominant_support_z_threshold=short_band_dominant_support_z_threshold,
                    scan_radius=short_band_scan_radius,
                    edge_distance=edge_distance,
                    edge_scan_radius=short_band_edge_scan_radius,
                    min_segment_length=short_band_min_segment_length,
                    max_segment_length=short_band_max_segment_length,
                    min_support_count=short_band_min_support_count,
                    min_density_ratio=short_band_min_density_ratio,
                    min_core_dominance_ratio=short_band_min_core_dominance_ratio,
                    opposite_seed_mask=seed_negative,
                )
                if positive_band is not None:
                    standard_positive_segments.append(positive_band)

        if not standard_negative_segments:
            negative_scan = _scan_local_core_segment(
                stage_signed_z_scores,
                positive_side=False,
                strong_core_z_threshold=strong_core_z_threshold,
                dominant_core_z_threshold=dominant_core_z_threshold,
                support_z_threshold=local_support_z_threshold,
                dominant_support_z_threshold=dominant_local_support_z_threshold,
                edge_support_z_threshold=edge_support_z_threshold,
                scan_radius=scan_local_radius,
                edge_distance=edge_distance,
                edge_scan_radius=edge_scan_radius,
                min_continuous_points=min_continuous_points,
                min_density_ratio=min_local_density_ratio,
                max_segment_length=max_scanned_segment_length,
                opposite_seed_mask=seed_positive,
            )
            if negative_scan is not None:
                standard_negative_segments.append(negative_scan)
            elif short_band_enabled:
                negative_band = _score_short_band_segment(
                    stage_signed_z_scores,
                    positive_side=False,
                    strong_core_z_threshold=strong_core_z_threshold,
                    dominant_core_z_threshold=dominant_core_z_threshold,
                    support_z_threshold=short_band_support_z_threshold,
                    dominant_support_z_threshold=short_band_dominant_support_z_threshold,
                    scan_radius=short_band_scan_radius,
                    edge_distance=edge_distance,
                    edge_scan_radius=short_band_edge_scan_radius,
                    min_segment_length=short_band_min_segment_length,
                    max_segment_length=short_band_max_segment_length,
                    min_support_count=short_band_min_support_count,
                    min_density_ratio=short_band_min_density_ratio,
                    min_core_dominance_ratio=short_band_min_core_dominance_ratio,
                    opposite_seed_mask=seed_positive,
                )
                if negative_band is not None:
                    standard_negative_segments.append(negative_band)

        return {
            "seed_positive": seed_positive,
            "seed_negative": seed_negative,
            "segment_records": sorted(
                standard_positive_segments + standard_negative_segments,
                key=lambda seg: (int(seg["start"]), int(seg["end"])),
            ),
        }

    stage1_fit = _fit_prophet_and_compute_signed_z(
        series,
        timestamps_ms,
        changepoint_prior_scale=changepoint_prior_scale,
        interval_width=interval_width,
        n_changepoints=n_changepoints,
    )
    stage1_segments = _build_stage_segments(stage1_fit["signed_z_scores"])
    stage1_core = _strongest_core_summary(stage1_fit["signed_z_scores"])
    stage1_snapshot = _build_local_signed_z_snapshot(
        stage1_fit["signed_z_scores"],
        core_idx=stage1_core.get("core_idx"),
        radius=local_snapshot_radius,
    )
    raw_exceed_mask = stage1_fit["z_scores"] > residual_z_threshold
    exceed_count = int(np.sum(raw_exceed_mask))
    exceed_ratio = float(exceed_count / T) if T > 0 else 0.0
    stage1_local_support_count = None
    stage1_local_opposite_strong_count = None
    if stage1_core.get("core_idx") is not None:
        stage1_local_support_count = _count_local_same_sign_support(
            stage1_fit["signed_z_scores"],
            core_idx=int(stage1_core["core_idx"]),
            positive_side=bool(stage1_core["positive_side"]),
            threshold=stiff_trigger_neighbor_support_threshold,
            radius=stiff_trigger_neighbor_radius,
        )
        stage1_local_opposite_strong_count = _count_local_opposite_strong_points(
            stage1_fit["signed_z_scores"],
            core_idx=int(stage1_core["core_idx"]),
            positive_side=bool(stage1_core["positive_side"]),
            threshold=stiff_opposite_seed_threshold,
            radius=stiff_trigger_neighbor_radius,
        )

    stiff_trigger = None
    stage2_fit: Optional[Dict[str, Any]] = None
    stage2_segments: Optional[Dict[str, Any]] = None
    stage2_core: Optional[Dict[str, Any]] = None
    stage2_snapshot: Dict[int, float] = {}
    stage2_local_support_count = None
    stage2_local_opposite_strong_count = None

    if stiff_enabled:
        stiff_trigger = _should_trigger_stiff(
            stage1_fit["signed_z_scores"],
            segment_records=stage1_segments["segment_records"],
            strong_core_z_threshold=strong_core_z_threshold,
            neighbor_support_threshold=stiff_trigger_neighbor_support_threshold,
            neighbor_support_radius=stiff_trigger_neighbor_radius,
            opposite_seed_threshold=stiff_opposite_seed_threshold,
        )
        if stiff_trigger is not None:
            stage2_fit = _fit_prophet_and_compute_signed_z(
                series,
                timestamps_ms,
                changepoint_prior_scale=stiff_changepoint_prior_scale,
                interval_width=interval_width,
                n_changepoints=max(1, min(int(stiff_n_changepoints), T - 1)),
            )
            stage2_segments = _build_stage_segments(stage2_fit["signed_z_scores"])
            stage2_core = _strongest_core_summary(stage2_fit["signed_z_scores"])
            stage2_snapshot = _build_local_signed_z_snapshot(
                stage2_fit["signed_z_scores"],
                core_idx=stage2_core.get("core_idx"),
                radius=local_snapshot_radius,
            )
            if stage2_core.get("core_idx") is not None:
                stage2_local_support_count = _count_local_same_sign_support(
                    stage2_fit["signed_z_scores"],
                    core_idx=int(stage2_core["core_idx"]),
                    positive_side=bool(stage2_core["positive_side"]),
                    threshold=stiff_trigger_neighbor_support_threshold,
                    radius=stiff_trigger_neighbor_radius,
                )
                stage2_local_opposite_strong_count = _count_local_opposite_strong_points(
                    stage2_fit["signed_z_scores"],
                    core_idx=int(stage2_core["core_idx"]),
                    positive_side=bool(stage2_core["positive_side"]),
                    threshold=stiff_opposite_seed_threshold,
                    radius=stiff_trigger_neighbor_radius,
                )

    selected_stage = "stage1"
    selected_fit = stage1_fit
    selected_segments = stage1_segments
    stiff_improved_local_support = bool(
        stage2_local_support_count is not None
        and stage1_local_support_count is not None
        and stage2_local_support_count > stage1_local_support_count
    )
    stiff_changed_sign_pattern_near_core = bool(
        stage2_local_opposite_strong_count is not None
        and stage1_local_opposite_strong_count is not None
        and stage2_local_opposite_strong_count < stage1_local_opposite_strong_count
    )
    if stage2_fit is not None and stage2_segments is not None and stage2_segments["segment_records"]:
        selected_stage = "stage2_adaptive_stiff"
        selected_fit = stage2_fit
        selected_segments = stage2_segments

    selected_signed_z_scores = np.asarray(selected_fit["signed_z_scores"], dtype=float)
    stage3_trigger = None
    stage3_signed_z_scores: Optional[np.ndarray] = None
    stage3_seed_positive: Optional[np.ndarray] = None
    stage3_seed_negative: Optional[np.ndarray] = None
    stage3_segment: Optional[Dict[str, Any]] = None
    stage3_snapshot: Dict[int, float] = {}
    stage3_local_support_count = None
    stage3_local_opposite_strong_count = None
    stage3_local_center = None
    stage3_local_sigma = None
    stage3_excluded_indices: List[int] = []

    if core_excluded_scale_enabled:
        stage3_trigger = _should_trigger_core_excluded_scale(
            selected_signed_z_scores,
            segment_records=selected_segments["segment_records"],
            strong_core_z_threshold=core_excluded_scale_strong_core_z_threshold,
            local_radius=core_excluded_scale_local_radius,
            existing_support_threshold=core_excluded_scale_existing_support_threshold,
            secondary_core_z_threshold=core_excluded_scale_secondary_core_z_threshold,
            weak_support_threshold=core_excluded_scale_weak_support_threshold,
            opposite_seed_threshold=stiff_opposite_seed_threshold,
        )
        if stage3_trigger is not None:
            stage3_local = _recompute_local_signed_z_excluding_top_supports(
                selected_signed_z_scores,
                core_idx=int(stage3_trigger["core_idx"]),
                positive_side=bool(stage3_trigger["positive_side"]),
                local_radius=core_excluded_scale_local_radius,
                exclude_top_k=core_excluded_scale_exclude_top_k,
            )
            if stage3_local is not None:
                stage3_signed_z_scores = _apply_local_snapshot_override(
                    selected_signed_z_scores,
                    local_signed_z_override=stage3_local["local_signed_z"],
                )
                stage3_snapshot = _build_local_signed_z_snapshot(
                    stage3_signed_z_scores,
                    core_idx=int(stage3_trigger["core_idx"]),
                    radius=local_snapshot_radius,
                )
                stage3_local_support_count = _count_local_same_sign_support(
                    stage3_signed_z_scores,
                    core_idx=int(stage3_trigger["core_idx"]),
                    positive_side=bool(stage3_trigger["positive_side"]),
                    threshold=core_excluded_scale_existing_support_threshold,
                    radius=core_excluded_scale_local_radius,
                )
                stage3_local_opposite_strong_count = _count_local_opposite_strong_points(
                    stage3_signed_z_scores,
                    core_idx=int(stage3_trigger["core_idx"]),
                    positive_side=bool(stage3_trigger["positive_side"]),
                    threshold=stiff_opposite_seed_threshold,
                    radius=core_excluded_scale_local_radius,
                )
                stage3_local_center = float(stage3_local["local_center"])
                stage3_local_sigma = float(stage3_local["local_sigma"])
                stage3_excluded_indices = [int(i) for i in stage3_local["excluded_indices"]]
                stage3_seed_positive = stage3_signed_z_scores > residual_z_threshold
                stage3_seed_negative = stage3_signed_z_scores < -residual_z_threshold
                stage3_segment = _score_short_band_segment(
                    stage3_signed_z_scores,
                    positive_side=bool(stage3_trigger["positive_side"]),
                    strong_core_z_threshold=strong_core_z_threshold,
                    dominant_core_z_threshold=dominant_core_z_threshold,
                    support_z_threshold=short_band_support_z_threshold,
                    dominant_support_z_threshold=short_band_dominant_support_z_threshold,
                    scan_radius=short_band_scan_radius,
                    edge_distance=edge_distance,
                    edge_scan_radius=short_band_edge_scan_radius,
                    min_segment_length=short_band_min_segment_length,
                    max_segment_length=short_band_max_segment_length,
                    min_support_count=short_band_min_support_count,
                    min_density_ratio=short_band_min_density_ratio,
                    min_core_dominance_ratio=short_band_min_core_dominance_ratio,
                    opposite_seed_mask=stage3_seed_negative if bool(stage3_trigger["positive_side"]) else stage3_seed_positive,
                )
                if (
                    stage3_segment is not None
                    and stage3_local_support_count is not None
                    and int(stage3_local_support_count) > int(stage3_trigger["existing_support_count"])
                ):
                    selected_stage = "stage3_core_excluded_scale"
                    selected_segments = {
                        "seed_positive": stage3_seed_positive,
                        "seed_negative": stage3_seed_negative,
                        "segment_records": [stage3_segment],
                    }
                    selected_signed_z_scores = stage3_signed_z_scores

    yhat = selected_fit["yhat"]
    residual = selected_fit["residual"]
    center = float(selected_fit["center"])
    robust_sigma = float(selected_fit["robust_sigma"])
    signed_z_scores = selected_signed_z_scores
    z_scores = selected_fit["z_scores"]
    if selected_stage == "stage3_core_excluded_scale":
        z_scores = np.abs(signed_z_scores)
    segment_records = selected_segments["segment_records"]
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

    events: List[DetectionEvent] = []
    for seg_idx, seg in enumerate(segment_records):
        start = int(seg["start"])
        end = int(seg["end"])
        seg_scores = z_scores[start:end]
        local_max = float(np.max(seg_scores))
        local_top_t = int(start + np.argmax(seg_scores))
        ev: DetectionEvent = {
            'event_id': f'prophet-{seg_idx}',
            'detector': 'detect_prophet',
            'event_type': 'forecast_residual_segment',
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
                'bridge_gap_points': int(bridge_gap_points),
                'strong_core_z_threshold': float(strong_core_z_threshold),
                'local_support_z_threshold': float(local_support_z_threshold),
                'strong_core_local_radius': int(strong_core_local_radius),
                'dominant_core_z_threshold': float(dominant_core_z_threshold),
                'dominant_local_support_z_threshold': float(dominant_local_support_z_threshold),
                'scan_local_radius': int(scan_local_radius),
                'edge_distance': int(edge_distance),
                'edge_local_radius': int(edge_local_radius),
                'edge_scan_radius': int(edge_scan_radius),
                'edge_support_z_threshold': float(edge_support_z_threshold),
                'min_local_density_ratio': float(min_local_density_ratio),
                'max_density_filled_segment_length': int(max_density_filled_segment_length),
                'max_scanned_segment_length': int(max_scanned_segment_length),
                'formation_mode': str(seg.get("formation_mode", "standard_seed_segment")),
                'selection_stage': selected_stage,
                'core_idx': seg.get("core_idx"),
                'core_strength': seg.get("core_strength"),
                'support_threshold': seg.get("support_threshold"),
                'support_count': seg.get("support_count"),
                'density': seg.get("density"),
                'edge_aware_used': seg.get("edge_aware_used"),
                'scan_radius_used': seg.get("scan_radius_used"),
                'band_score': seg.get("band_score"),
                'core_dominance_ratio': seg.get("core_dominance_ratio"),
                'stage3_local_center': stage3_local_center if selected_stage == "stage3_core_excluded_scale" else None,
                'stage3_local_sigma': stage3_local_sigma if selected_stage == "stage3_core_excluded_scale" else None,
                'stage3_excluded_indices': stage3_excluded_indices if selected_stage == "stage3_core_excluded_scale" else None,
            },
        }
        events.append(ev)

    top_indices = np.argsort(z_scores)[-5:][::-1].tolist() if T > 0 else []
    top_scores = [float(z_scores[i]) for i in top_indices]

    stage1_best_event_span = None
    if stage1_segments["segment_records"]:
        best_stage1_seg = max(
            stage1_segments["segment_records"],
            key=lambda seg: (int(seg["end"]) - int(seg["start"]), -int(seg["start"])),
        )
        stage1_best_event_span = [int(best_stage1_seg["start"]), int(best_stage1_seg["end"]) - 1]

    stage2_best_event_span = None
    if stage2_segments is not None and stage2_segments["segment_records"]:
        best_stage2_seg = max(
            stage2_segments["segment_records"],
            key=lambda seg: (int(seg["end"]) - int(seg["start"]), -int(seg["start"])),
        )
        stage2_best_event_span = [int(best_stage2_seg["start"]), int(best_stage2_seg["end"]) - 1]
    stage3_best_event_span = None
    if stage3_segment is not None:
        stage3_best_event_span = [int(stage3_segment["start"]), int(stage3_segment["end"]) - 1]
    stiff_improved_event_formation = bool(
        (len(stage1_segments["segment_records"]) == 0)
        and (stage2_segments is not None)
        and bool(stage2_segments["segment_records"])
    )
    stage3_improved_local_support = bool(
        stage3_local_support_count is not None
        and stage3_trigger is not None
        and int(stage3_local_support_count) > int(stage3_trigger["existing_support_count"])
    )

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
            'selection_stage': selected_stage,
            'residual_center': center,
            'residual_sigma': robust_sigma,
            'yhat_at_top': float(yhat[top_t]),
            'residual_at_top': float(residual[top_t]),
            'min_continuous_points': min_continuous_points,
            'bridge_gap_points': int(bridge_gap_points),
            'strong_core_z_threshold': float(strong_core_z_threshold),
            'local_support_z_threshold': float(local_support_z_threshold),
            'strong_core_local_radius': int(strong_core_local_radius),
            'dominant_core_z_threshold': float(dominant_core_z_threshold),
            'dominant_local_support_z_threshold': float(dominant_local_support_z_threshold),
            'scan_local_radius': int(scan_local_radius),
            'edge_distance': int(edge_distance),
            'edge_local_radius': int(edge_local_radius),
            'edge_scan_radius': int(edge_scan_radius),
            'edge_support_z_threshold': float(edge_support_z_threshold),
            'min_local_density_ratio': float(min_local_density_ratio),
            'max_density_filled_segment_length': int(max_density_filled_segment_length),
            'max_scanned_segment_length': int(max_scanned_segment_length),
            'short_band_enabled': bool(short_band_enabled),
            'short_band_support_z_threshold': float(short_band_support_z_threshold),
            'short_band_dominant_support_z_threshold': float(short_band_dominant_support_z_threshold),
            'short_band_scan_radius': int(short_band_scan_radius),
            'short_band_edge_scan_radius': int(short_band_edge_scan_radius),
            'short_band_min_segment_length': int(short_band_min_segment_length),
            'short_band_max_segment_length': int(short_band_max_segment_length),
            'short_band_min_support_count': int(short_band_min_support_count),
            'short_band_min_density_ratio': float(short_band_min_density_ratio),
            'short_band_min_core_dominance_ratio': float(short_band_min_core_dominance_ratio),
            'core_excluded_scale_enabled': bool(core_excluded_scale_enabled),
            'core_excluded_scale_strong_core_z_threshold': float(core_excluded_scale_strong_core_z_threshold),
            'core_excluded_scale_existing_support_threshold': float(core_excluded_scale_existing_support_threshold),
            'core_excluded_scale_secondary_core_z_threshold': float(core_excluded_scale_secondary_core_z_threshold),
            'core_excluded_scale_weak_support_threshold': float(core_excluded_scale_weak_support_threshold),
            'core_excluded_scale_local_radius': int(core_excluded_scale_local_radius),
            'core_excluded_scale_exclude_top_k': int(core_excluded_scale_exclude_top_k),
            'stiff_enabled': bool(stiff_enabled),
            'stiff_trigger_neighbor_support_threshold': float(stiff_trigger_neighbor_support_threshold),
            'stiff_trigger_neighbor_radius': int(stiff_trigger_neighbor_radius),
            'stiff_opposite_seed_threshold': float(stiff_opposite_seed_threshold),
            'stiff_changepoint_prior_scale': float(stiff_changepoint_prior_scale),
            'stiff_n_changepoints': int(stiff_n_changepoints),
            'local_snapshot_radius': int(local_snapshot_radius),
            'stage1_core_idx': stage1_core.get("core_idx"),
            'stage1_core_strength': stage1_core.get("core_strength"),
            'stage1_core_sign': stage1_core.get("core_sign"),
            'stage1_event_count': int(len(stage1_segments["segment_records"])),
            'stage1_best_event_span': stage1_best_event_span,
            'stage1_triggered_stiff': bool(stiff_trigger is not None),
            'stage1_local_same_sign_support_count': stage1_local_support_count,
            'stage1_local_opposite_strong_count': stage1_local_opposite_strong_count,
            'stage1_local_signed_z': stage1_snapshot,
            'stage2_core_idx': None if stage2_core is None else stage2_core.get("core_idx"),
            'stage2_core_strength': None if stage2_core is None else stage2_core.get("core_strength"),
            'stage2_core_sign': None if stage2_core is None else stage2_core.get("core_sign"),
            'stage2_mode': None if stage2_fit is None else "adaptive_stiff",
            'stage2_event_count': 0 if stage2_segments is None else int(len(stage2_segments["segment_records"])),
            'stage2_best_event_span': stage2_best_event_span,
            'stage2_selected': bool(selected_stage == "stage2_adaptive_stiff"),
            'stage2_local_same_sign_support_count': stage2_local_support_count,
            'stage2_local_opposite_strong_count': stage2_local_opposite_strong_count,
            'stage2_local_signed_z': stage2_snapshot,
            'stiff_improved_event_formation': bool(stiff_improved_event_formation),
            'stiff_improved_local_support': bool(stiff_improved_local_support),
            'stiff_changed_sign_pattern_near_core': bool(stiff_changed_sign_pattern_near_core),
            'stage3_triggered_core_excluded_scale': bool(stage3_trigger is not None),
            'stage3_trigger_reason': None if stage3_trigger is None else "two_point_sharp_core",
            'stage3_best_event_span': stage3_best_event_span,
            'stage3_selected': bool(selected_stage == "stage3_core_excluded_scale"),
            'stage3_local_same_sign_support_count': stage3_local_support_count,
            'stage3_local_opposite_strong_count': stage3_local_opposite_strong_count,
            'stage3_local_signed_z': stage3_snapshot,
            'stage3_local_center': stage3_local_center,
            'stage3_local_sigma': stage3_local_sigma,
            'stage3_excluded_indices': stage3_excluded_indices,
            'stage3_improved_local_support': bool(stage3_improved_local_support),
        },
    }
    return result  # type: ignore[return-value]
