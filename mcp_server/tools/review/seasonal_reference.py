from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from mcp_server.config.reference_days import (
    DEFAULT_REFERENCE_OBSERVED_RATIO_THRESHOLD,
    get_reference_csv_for_kpi,
)
from mcp_server.config.runtime_defaults import DEFAULT_WINDOW_POINTS
from mcp_server.tools.preprocess.interpolate import pre_resample as _LOCAL_PRE_RESAMPLE

DEFAULT_KPI_INTERVAL_SEC = 60
DEFAULT_KPI_DAY_POINTS = 1440
DEFAULT_KPI_TIMEZONE = ZoneInfo("Asia/Shanghai")
DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC = float(os.getenv("KPI_PRE_RESAMPLE_MAX_GAP_SEC", "300"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _longest_true_run(mask_1d: np.ndarray) -> int:
    best = 0
    current = 0
    for flag in np.asarray(mask_1d, dtype=bool).reshape(-1).tolist():
        if flag:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def _normalize_closed_spans(spans: Any, *, window_points: int) -> List[List[int]]:
    out: List[List[int]] = []
    if not isinstance(spans, list):
        return out
    for item in spans:
        if not isinstance(item, list) or len(item) < 2:
            continue
        left = _safe_int(item[0], -1)
        right = _safe_int(item[1], -1)
        if left < 0 or right < 0:
            continue
        if left > right:
            left, right = right, left
        left = max(0, min(window_points - 1, left))
        right = max(0, min(window_points - 1, right))
        if left <= right:
            span = [int(left), int(right)]
            if span not in out:
                out.append(span)
    return out


def _matrix_to_payload(matrix: np.ndarray) -> List[List[Optional[float]]]:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    payload: List[List[Optional[float]]] = []
    for row in arr.tolist():
        payload.append([float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None for v in row])
    return payload


def _load_reference_day_csv(reference_csv_path: Path) -> Dict[str, Any]:
    rows: List[Tuple[int, float]] = []
    with reference_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required = {"timestamp", "value", "KPI ID"}
        if not required.issubset(fieldnames):
            raise ValueError(
                f"reference csv missing required columns. required={sorted(required)}, actual={sorted(fieldnames)}"
            )
        for idx, row in enumerate(reader):
            try:
                ts_sec = int(row["timestamp"])
                value = float(row["value"])
            except Exception as exc:
                raise ValueError(f"failed to parse reference csv row {idx + 2}: {exc}") from exc
            rows.append((ts_sec, value))

    if not rows:
        raise ValueError(f"reference csv is empty: {reference_csv_path}")

    rows.sort(key=lambda item: item[0])
    timestamps_sec = [item[0] for item in rows]
    if len(set(timestamps_sec)) != len(timestamps_sec):
        raise ValueError(f"duplicate timestamps are not allowed in reference csv: {reference_csv_path}")

    return {
        "timestamps_sec": np.asarray(timestamps_sec, dtype=np.int64),
        "values": np.asarray([item[1] for item in rows], dtype=float).reshape(-1, 1),
        "date_str": reference_csv_path.stem,
        "csv_path": str(reference_csv_path),
    }


def _densify_reference_day(day_obj: Dict[str, Any]) -> Dict[str, Any]:
    timestamps_sec = np.asarray(day_obj["timestamps_sec"], dtype=np.int64).reshape(-1)
    values = np.asarray(day_obj["values"], dtype=float).reshape(-1, 1)
    date_str = str(day_obj["date_str"])

    day_start_sec = int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=DEFAULT_KPI_TIMEZONE).timestamp())
    dense_timestamps_sec = np.arange(
        day_start_sec,
        day_start_sec + DEFAULT_KPI_DAY_POINTS * DEFAULT_KPI_INTERVAL_SEC,
        DEFAULT_KPI_INTERVAL_SEC,
        dtype=np.int64,
    )

    dense_values = np.full((DEFAULT_KPI_DAY_POINTS, 1), np.nan, dtype=float)
    observed_mask = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)
    dense_lookup = {int(ts): idx for idx, ts in enumerate(dense_timestamps_sec.tolist())}

    for ts_sec, value in zip(timestamps_sec.tolist(), values[:, 0].tolist()):
        dense_idx = dense_lookup.get(int(ts_sec))
        if dense_idx is None:
            continue
        dense_values[dense_idx, 0] = float(value)
        observed_mask[dense_idx] = 1

    return {
        **day_obj,
        "timestamps_ms_dense": (dense_timestamps_sec * 1000).astype(np.int64),
        "values_dense": dense_values,
        "observed_mask_dense": observed_mask,
    }


def _slice_reference_window(
    *,
    values_dense: np.ndarray,
    observed_mask_dense: np.ndarray,
    window_idx: int,
    window_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    start = int(window_idx) * int(window_points)
    end = start + int(window_points)
    if start < 0 or end > values_dense.shape[0]:
        raise ValueError(f"window_idx={window_idx} is outside the dense reference day range")
    return (
        np.asarray(values_dense[start:end], dtype=float).reshape(-1, 1),
        np.asarray(observed_mask_dense[start:end], dtype=np.int32).reshape(-1),
    )


def _try_extract_preprocessed_window(result: Any) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if not isinstance(result, dict):
        return None, "preprocessing result is not a dict"
    X = result.get("X")
    if X is None:
        return None, "preprocessing result missing key 'X'"
    try:
        X_arr = np.asarray(X, dtype=float)
    except Exception as exc:
        return None, f"failed to cast preprocessing X to ndarray: {exc}"
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.ndim != 2 or X_arr.shape[1] != 1:
        return None, f"preprocessing X has invalid shape: {X_arr.shape}"
    return X_arr, None


def _run_reference_pre_resample_projection(
    *,
    source_timestamps_ms: List[int],
    source_values: np.ndarray,
    target_timestamps_ms: List[int],
    expected_shape: Tuple[int, int],
    max_gap_sec: float,
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    try:
        result = _LOCAL_PRE_RESAMPLE(
            timestamps_ms=source_timestamps_ms,
            values=np.asarray(source_values, dtype=float).tolist(),
            target_interval_sec=float(DEFAULT_KPI_INTERVAL_SEC),
            max_gap_sec=float(max_gap_sec),
            target_timestamps_ms=target_timestamps_ms,
        )
    except Exception as exc:
        return None, {}, f"reference pre_resample failed: {exc}"
    new_X, preprocess_error = _try_extract_preprocessed_window(result)
    if preprocess_error is not None:
        return None, result, preprocess_error
    if new_X is None:
        return None, result, "reference pre_resample returned no X"
    if tuple(new_X.shape) != tuple(expected_shape):
        return None, result, f"reference pre_resample shape mismatch: {new_X.shape} vs {expected_shape}"
    return new_X, result, None


def _preprocess_reference_window(
    *,
    reference_day: Dict[str, Any],
    window_idx: int,
    window_points: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    raw_values_window, raw_observed_window = _slice_reference_window(
        values_dense=reference_day["values_dense"],
        observed_mask_dense=reference_day["observed_mask_dense"],
        window_idx=int(window_idx),
        window_points=int(window_points),
    )
    target_timestamps_ms = reference_day["timestamps_ms_dense"][
        int(window_idx) * int(window_points) : (int(window_idx) + 1) * int(window_points)
    ]

    processed_window = np.asarray(raw_values_window, dtype=float).copy()
    preprocess_meta: Dict[str, Any] = {
        "resample_applied": False,
        "resample_error": None,
    }

    projected_matrix, projected_result, projected_error = _run_reference_pre_resample_projection(
        source_timestamps_ms=[int(x) for x in np.asarray(reference_day["timestamps_ms_dense"], dtype=np.int64).tolist()],
        source_values=np.asarray(reference_day["values_dense"], dtype=float),
        target_timestamps_ms=[int(x) for x in np.asarray(target_timestamps_ms, dtype=np.int64).tolist()],
        expected_shape=tuple(raw_values_window.shape),
        max_gap_sec=float(DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC),
    )
    if projected_error is None and projected_matrix is not None:
        processed_window = projected_matrix
        preprocess_meta["resample_applied"] = True
        preprocess_meta["resample_meta"] = projected_result.get("meta", {}) if isinstance(projected_result, dict) else {}
    else:
        preprocess_meta["resample_error"] = projected_error

    return processed_window, np.asarray(raw_observed_window, dtype=np.int32).reshape(-1), preprocess_meta


def _assess_reference_window_quality(
    *,
    reference_csv_path: Path,
    reference_window_idx: int,
    observed_mask_window: np.ndarray,
    observed_ratio_threshold: float,
    severe_gap_min_points: int,
) -> Dict[str, Any]:
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    observed_points = int(np.sum(observed == 1))
    missing_points = int(np.sum(observed == 0))
    observed_ratio = float(observed_points / max(1, observed.shape[0]))
    longest_missing_run = _longest_true_run(observed == 0)
    is_severe_gap = bool(longest_missing_run >= int(severe_gap_min_points))
    usable_for_reference = bool((observed_ratio >= float(observed_ratio_threshold)) and (not is_severe_gap))

    return {
        "reference_csv_path": str(reference_csv_path),
        "reference_window_idx": int(reference_window_idx),
        "observed_points": observed_points,
        "missing_points": missing_points,
        "observed_ratio": observed_ratio,
        "is_severe_gap": is_severe_gap,
        "usable_for_reference": usable_for_reference,
    }


def _compute_reference_window_stats(reference_values_window: np.ndarray, reference_observed_mask: np.ndarray) -> Dict[str, float]:
    values = np.asarray(reference_values_window, dtype=float).reshape(-1)
    observed = np.asarray(reference_observed_mask, dtype=np.int32).reshape(-1) == 1
    finite = values[observed & np.isfinite(values)]
    if finite.size == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    q1, q3 = np.percentile(finite, [25, 75])
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "iqr": float(q3 - q1),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _span_shape_similarity(current_seg: np.ndarray, reference_seg: np.ndarray) -> Optional[float]:
    if current_seg.size < 3 or reference_seg.size < 3:
        return None
    c = current_seg - np.mean(current_seg)
    r = reference_seg - np.mean(reference_seg)
    denom = float(np.linalg.norm(c) * np.linalg.norm(r))
    if denom <= 1e-12:
        return None
    return float(np.clip(np.dot(c, r) / denom, -1.0, 1.0))


def _finite_overlap(current_seg: np.ndarray, reference_seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    current_arr = np.asarray(current_seg, dtype=float).reshape(-1)
    reference_arr = np.asarray(reference_seg, dtype=float).reshape(-1)
    finite_mask = np.isfinite(current_arr) & np.isfinite(reference_arr)
    return current_arr[finite_mask], reference_arr[finite_mask]


def _compare_span_to_reference(
    *,
    span: List[int],
    span_source: str,
    current_values_window: np.ndarray,
    current_observed_mask: np.ndarray,
    reference_values_window: np.ndarray,
    reference_observed_mask: np.ndarray,
) -> Dict[str, Any]:
    left, right = int(span[0]), int(span[1])
    current_values = np.asarray(current_values_window, dtype=float).reshape(-1)
    current_observed = np.asarray(current_observed_mask, dtype=np.int32).reshape(-1) == 1
    reference_values = np.asarray(reference_values_window, dtype=float).reshape(-1)
    reference_observed = np.asarray(reference_observed_mask, dtype=np.int32).reshape(-1) == 1

    span_mask = np.zeros_like(current_observed, dtype=bool)
    span_mask[left : right + 1] = True
    observed_overlap_mask = span_mask & current_observed & reference_observed & np.isfinite(current_values) & np.isfinite(reference_values)

    current_seg = current_values[left : right + 1]
    reference_seg = reference_values[left : right + 1]
    current_finite, reference_finite = _finite_overlap(current_seg, reference_seg)

    current_mean = float(np.mean(current_finite)) if current_finite.size > 0 else None
    reference_mean = float(np.mean(reference_finite)) if reference_finite.size > 0 else None
    mean_gap = (
        float(current_mean - reference_mean)
        if current_mean is not None and reference_mean is not None
        else None
    )
    current_peak_abs = float(np.max(np.abs(current_finite))) if current_finite.size > 0 else None
    reference_peak_abs = float(np.max(np.abs(reference_finite))) if reference_finite.size > 0 else None
    peak_gap = (
        float(current_peak_abs - reference_peak_abs)
        if current_peak_abs is not None and reference_peak_abs is not None
        else None
    )
    shape_similarity = _span_shape_similarity(current_finite, reference_finite)

    notes_parts = [
        f"source={span_source}",
        f"observed_overlap_points={int(np.sum(observed_overlap_mask))}",
    ]
    if mean_gap is not None:
        notes_parts.append(f"mean_gap={mean_gap:.4f}")
    if peak_gap is not None:
        notes_parts.append(f"peak_gap={peak_gap:.4f}")
    if shape_similarity is not None:
        notes_parts.append(f"shape_similarity={shape_similarity:.4f}")

    return {
        "span": [int(left), int(right)],
        "span_source": str(span_source),
        "overlap_observed_points": int(np.sum(observed_overlap_mask)),
        "current_mean": current_mean,
        "reference_mean": reference_mean,
        "mean_gap": mean_gap,
        "current_peak_abs": current_peak_abs,
        "reference_peak_abs": reference_peak_abs,
        "peak_gap": peak_gap,
        "current_shape_similarity": shape_similarity,
        "notes": "; ".join(notes_parts),
    }


def _collect_span_comparisons(
    *,
    final_spans: List[List[int]],
    raw_verdict_spans: List[List[int]],
    suppressed_evidence_spans: List[List[int]],
    current_values_window: np.ndarray,
    current_observed_mask: np.ndarray,
    reference_values_window: np.ndarray,
    reference_observed_mask: np.ndarray,
) -> List[Dict[str, Any]]:
    comparisons: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int, int]] = set()

    for source_name, spans in [
        ("final_spans", final_spans),
        ("raw_verdict_spans", raw_verdict_spans),
        ("suppressed_evidence_spans", suppressed_evidence_spans),
    ]:
        for span in spans:
            key = (source_name, int(span[0]), int(span[1]))
            if key in seen:
                continue
            seen.add(key)
            comparisons.append(
                _compare_span_to_reference(
                    span=span,
                    span_source=source_name,
                    current_values_window=current_values_window,
                    current_observed_mask=current_observed_mask,
                    reference_values_window=reference_values_window,
                    reference_observed_mask=reference_observed_mask,
                )
            )
    return comparisons


def review_seasonal_reference(
    *,
    kpi_id: str,
    current_csv_path: str,
    window_idx: int,
    current_values: Any,
    observed_mask: List[int],
    final_spans: Optional[List[List[int]]] = None,
    raw_verdict_spans: Optional[List[List[int]]] = None,
    suppressed_evidence_spans: Optional[List[List[int]]] = None,
    span_decisions: Optional[List[Dict[str, Any]]] = None,
    observed_ratio_threshold: float = DEFAULT_REFERENCE_OBSERVED_RATIO_THRESHOLD,
    severe_gap_min_points: int = DEFAULT_WINDOW_POINTS // 2,
) -> Dict[str, Any]:
    current_values_arr = np.asarray(current_values, dtype=float)
    if current_values_arr.ndim == 1:
        current_values_arr = current_values_arr.reshape(-1, 1)
    if current_values_arr.ndim != 2 or current_values_arr.shape[1] != 1:
        raise ValueError(f"current_values must be a [T,1] matrix, got shape={current_values_arr.shape}")
    if current_values_arr.shape[0] != int(DEFAULT_WINDOW_POINTS):
        raise ValueError(
            f"current_values must contain exactly {DEFAULT_WINDOW_POINTS} points, got {current_values_arr.shape[0]}"
        )

    observed_mask_arr = np.asarray(observed_mask, dtype=np.int32).reshape(-1)
    if observed_mask_arr.shape[0] != int(DEFAULT_WINDOW_POINTS):
        raise ValueError(
            f"observed_mask must contain exactly {DEFAULT_WINDOW_POINTS} points, got {observed_mask_arr.shape[0]}"
        )

    normalized_final_spans = _normalize_closed_spans(final_spans or [], window_points=DEFAULT_WINDOW_POINTS)
    normalized_raw_spans = _normalize_closed_spans(raw_verdict_spans or [], window_points=DEFAULT_WINDOW_POINTS)
    normalized_suppressed_spans = _normalize_closed_spans(
        suppressed_evidence_spans or [],
        window_points=DEFAULT_WINDOW_POINTS,
    )

    reference_csv_path = get_reference_csv_for_kpi(kpi_id)
    if reference_csv_path is None:
        raise ValueError(f"no reference csv configured for kpi_id={kpi_id}")
    if not reference_csv_path.exists():
        raise FileNotFoundError(f"configured reference csv does not exist: {reference_csv_path}")

    reference_day = _densify_reference_day(_load_reference_day_csv(reference_csv_path))
    reference_values_window, reference_observed_window, reference_preprocess_meta = _preprocess_reference_window(
        reference_day=reference_day,
        window_idx=int(window_idx),
        window_points=int(DEFAULT_WINDOW_POINTS),
    )

    reference_quality = _assess_reference_window_quality(
        reference_csv_path=reference_csv_path,
        reference_window_idx=int(window_idx),
        observed_mask_window=reference_observed_window,
        observed_ratio_threshold=float(observed_ratio_threshold),
        severe_gap_min_points=int(severe_gap_min_points),
    )
    reference_stats = _compute_reference_window_stats(reference_values_window, reference_observed_window)
    comparisons = _collect_span_comparisons(
        final_spans=normalized_final_spans,
        raw_verdict_spans=normalized_raw_spans,
        suppressed_evidence_spans=normalized_suppressed_spans,
        current_values_window=current_values_arr,
        current_observed_mask=observed_mask_arr,
        reference_values_window=reference_values_window,
        reference_observed_mask=reference_observed_window,
    )

    summary_parts = [
        f"Reference window loaded for KPI {kpi_id} at window_idx={int(window_idx)}.",
        (
            f"Reference quality: observed_ratio={reference_quality['observed_ratio']:.4f}, "
            f"usable_for_reference={bool(reference_quality['usable_for_reference'])}."
        ),
        (
            f"Compared {len(comparisons)} span(s) against the same-window baseline view. "
            "Use this result as contextual reference rather than an automatic decision."
        ),
    ]

    return {
        "review_type": "seasonal_reference_review",
        "reference_window_quality": reference_quality,
        "reference_window_stats": reference_stats,
        "reference_values": _matrix_to_payload(reference_values_window),
        "reference_observed_mask": np.asarray(reference_observed_window, dtype=np.int32).astype(int).tolist(),
        "span_reference_comparisons": comparisons,
        "review_summary": " ".join(summary_parts),
        "details": {
            "kpi_id": str(kpi_id),
            "current_csv_path": str(current_csv_path),
            "window_idx": int(window_idx),
            "reference_preprocess_meta": reference_preprocess_meta,
            "final_span_count": int(len(normalized_final_spans)),
            "raw_verdict_span_count": int(len(normalized_raw_spans)),
            "suppressed_evidence_span_count": int(len(normalized_suppressed_spans)),
            "span_decision_count": int(len(span_decisions or [])),
        },
    }
