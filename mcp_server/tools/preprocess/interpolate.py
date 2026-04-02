from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def _to_2d(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"values must be 1D or 2D, got shape={arr.shape}")
    if arr.shape[1] != 1:
        raise ValueError("Current KPI interpolation tool strictly requires univariate input (N=1).")
    return arr


def _ensure_strict_grid(
    timestamps_ms: List[int],
    values_2d: np.ndarray,
    expected_interval_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if not timestamps_ms:
        raise ValueError("timestamps_ms is empty")

    ts = np.asarray(timestamps_ms, dtype=np.int64).reshape(-1)
    if ts.shape[0] != values_2d.shape[0]:
        raise ValueError(
            f"timestamps length {ts.shape[0]} must match values rows {values_2d.shape[0]}"
        )

    step_ms = int(round(float(expected_interval_sec) * 1000.0))
    if step_ms <= 0:
        raise ValueError("expected_interval_sec must be > 0")

    order = np.argsort(ts)
    ts_sorted = ts[order]
    values_sorted = values_2d[order]

    start = int(ts_sorted[0])
    end = int(ts_sorted[-1])
    target_ts = np.arange(start, end + step_ms, step_ms, dtype=np.int64)
    target_values = np.full((target_ts.shape[0], 1), np.nan, dtype=float)

    slot_lookup = {int(t): idx for idx, t in enumerate(target_ts.tolist())}
    for src_ts, src_value in zip(ts_sorted.tolist(), values_sorted[:, 0].tolist()):
        slot_idx = slot_lookup.get(int(src_ts))
        if slot_idx is None:
            raise ValueError(
                f"Timestamp {src_ts} is off the expected {int(expected_interval_sec)}s grid."
            )
        target_values[slot_idx, 0] = float(src_value)

    return target_ts, target_values


def _build_spans(mask: np.ndarray) -> List[Tuple[int, int]]:
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    spans: List[Tuple[int, int]] = []
    start = -1
    in_span = False
    for idx, flag in enumerate(arr.tolist()):
        if flag and not in_span:
            start = idx
            in_span = True
        elif (not flag) and in_span:
            spans.append((start, idx - 1))
            in_span = False
    if in_span:
        spans.append((start, len(arr) - 1))
    return spans


def pre_interpolate(
    timestamps_ms: List[int],
    values: Any,
    expected_interval_sec: float = 60.0,
    max_interpolation_gap_points: int = 5,
    max_edge_gap_points: int = 2,
) -> Dict[str, Any]:
    x = _to_2d(values)
    target_ts, aligned_values = _ensure_strict_grid(
        timestamps_ms=timestamps_ms,
        values_2d=x,
        expected_interval_sec=expected_interval_sec,
    )

    series = aligned_values[:, 0].copy()
    original_missing_mask = np.isnan(series)
    filled_series = series.copy()
    is_imputed = np.zeros(series.shape[0], dtype=np.int32)
    strategies: List[Dict[str, Any]] = []

    for start, end in _build_spans(original_missing_mask):
        gap_len = int(end - start + 1)
        left_idx = start - 1
        right_idx = end + 1
        has_left = left_idx >= 0 and np.isfinite(series[left_idx])
        has_right = right_idx < series.shape[0] and np.isfinite(series[right_idx])
        strategy = "kept_missing"

        if has_left and has_right and gap_len <= int(max_interpolation_gap_points):
            left_t = float(target_ts[left_idx])
            right_t = float(target_ts[right_idx])
            left_v = float(series[left_idx])
            right_v = float(series[right_idx])
            for idx in range(start, end + 1):
                cur_t = float(target_ts[idx])
                weight_left = (right_t - cur_t) / (right_t - left_t)
                weight_right = (cur_t - left_t) / (right_t - left_t)
                filled_series[idx] = weight_left * left_v + weight_right * right_v
                is_imputed[idx] = 1
            strategy = "time_weighted_linear_between_nearest_neighbors"
        elif (has_left ^ has_right) and gap_len <= int(max_edge_gap_points):
            neighbor_idx = left_idx if has_left else right_idx
            neighbor_value = float(series[neighbor_idx])
            filled_series[start : end + 1] = neighbor_value
            is_imputed[start : end + 1] = 1
            strategy = "single_side_nearest_neighbor_boundary_fill"

        strategies.append(
            {
                "start": int(start),
                "end": int(end),
                "gap_points": gap_len,
                "has_left_neighbor": bool(has_left),
                "has_right_neighbor": bool(has_right),
                "strategy": strategy,
            }
        )

    remaining_missing_mask = np.isnan(filled_series)
    missing_spans_after = [
        [int(start), int(end)] for start, end in _build_spans(remaining_missing_mask)
    ]

    return {
        "timestamps_ms": target_ts.astype(np.int64).tolist(),
        "X": filled_series.reshape(-1, 1).tolist(),
        "is_imputed": is_imputed.astype(np.int32).tolist(),
        "remaining_missing_mask": remaining_missing_mask.astype(np.int32).tolist(),
        "meta": {
            "method": "nearest-time-neighbor-weighted-interpolation",
            "expected_interval_sec": float(expected_interval_sec),
            "max_interpolation_gap_points": int(max_interpolation_gap_points),
            "max_edge_gap_points": int(max_edge_gap_points),
            "input_points": int(x.shape[0]),
            "output_points": int(target_ts.shape[0]),
            "original_missing_points": int(np.sum(original_missing_mask)),
            "imputed_points": int(np.sum(is_imputed)),
            "remaining_missing_points": int(np.sum(remaining_missing_mask)),
            "remaining_missing_spans": missing_spans_after,
            "gap_strategies": strategies,
        },
    }


# Backward-compatible aliases retained for older references.
pre_interpolate_missing = pre_interpolate
pre_resample = pre_interpolate
interpolate_resample = pre_interpolate
resample_interpolate = pre_interpolate
resample_by_interpolation = pre_interpolate
